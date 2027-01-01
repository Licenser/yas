//! Where a model's weights go before a load: which card runs the layers and holds what every token needs, and which others
//! run experts beside it. Every choice is priced as a whole request, by what each card was measured to take, and the
//! soonest is taken; the cards have no order.
//!
//! What it leaves out: how experts move while an answer goes on, drafts, and what the cards keep of a conversation beyond
//! what [`Card::room`] leaves out.

#[cfg(test)]
mod tests;

use crate::model::Model;
use crate::units::{Bytes, ExpertId, Rate, Seconds};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// What running experts of a layer takes: `start` for any, and `each_byte` for those that all of them have.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Price {
    pub start: Seconds,
    pub each_byte: Seconds,
}

impl Price {
    fn takes(&self, bytes: Bytes) -> Seconds {
        #[expect(clippy::cast_precision_loss, reason = "far fewer than 2^52 bytes")]
        let bytes = bytes.0 as f64;
        Seconds(self.start.0 + self.each_byte.0 * bytes)
    }
}

/// A card that weights can go to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Card {
    /// What it holds of weights while answers go on, and what the longest pass takes of that where it runs the layers.
    pub room: Bytes,
    pub pass: Bytes,
    /// What the weights that every token needs take there in a step and in a pass of a prompt.
    pub step: Seconds,
    pub read: Seconds,
    /// What a token's experts of a layer take there.
    pub experts: Price,
    /// What a layer waits besides for experts there where another card runs the layers.
    pub trip: Seconds,
    /// What a layer that it runs waits besides for the CPU's.
    pub to_host: Seconds,
    /// How fast copies go there while the other cards take some too.
    pub copies: Rate,
}

/// The memory beside the cards, whose experts the CPU runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Host {
    pub experts: Price,
}

/// Where the weights go, by the cards' places in the list that was given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Homes {
    pub layers_on: usize,
    /// Those that run experts beside it, the one that takes the hottest first.
    pub beside: Vec<usize>,
}

/// What a request takes with the weights in some places.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Takes {
    /// For each token of an answer.
    pub step: Seconds,
    /// For each pass of a prompt.
    pub read: Seconds,
}

/// The passes of a prompt and the tokens of an answer in the request that choices are compared by.
const PASSES: f64 = 1.0;
const STEPS: f64 = 256.0;

impl Takes {
    /// The whole request.
    pub fn request(&self) -> Seconds {
        Seconds(PASSES * self.read.0 + STEPS * self.step.0)
    }
}

/// How many tokens' picks are drawn to price a step.
const DRAWN: usize = 64;

/// The most cards of which every set is priced; of more, each is used.
const MOST_SETS: usize = 6;

/// Every choice of places for the weights of a model among `cards` and what it takes, the soonest first. `dense` are the
/// bytes that the card with the layers holds besides experts; one without the room for them runs none.
pub fn homes(model: &Model, dense: Bytes, cards: &[Card], host: &Host) -> Vec<(Homes, Takes)> {
    let picks = Drawn::of(model);
    let mut all = Vec::new();
    for (layers_on, card) in cards.iter().enumerate() {
        if card.room.0 < dense.0 + card.pass.0 {
            continue;
        }
        let mut others: Vec<usize> = (0..cards.len()).filter(|&c| c != layers_on).collect();
        let pick = |c: &usize| cards[*c].trip + cards[*c].experts.takes(picks.typical);
        others.sort_by(|a, b| pick(a).0.total_cmp(&pick(b).0));
        let sets = if others.len() < MOST_SETS {
            0..1_usize << others.len()
        } else {
            (1 << others.len()) - 1..1 << others.len()
        };
        for set in sets {
            let its = others.iter().enumerate().filter(|(n, _)| set >> n & 1 == 1);
            let homes = Homes {
                layers_on,
                beside: its.map(|(_, &c)| c).collect(),
            };
            let takes = picks.takes(&homes, dense, cards, host);
            all.push((homes, takes));
        }
    }
    // Of equals, the one with fewer cards.
    all.sort_by(|(a, one), (b, other)| {
        let time = one.request().0.total_cmp(&other.request().0);
        time.then(a.beside.len().cmp(&b.beside.len()))
    });
    all
}

/// The experts that tokens pick, drawn by their chances: the same for every choice.
struct Drawn {
    /// Every expert, the hottest first, and its bytes.
    hottest: Vec<(ExpertId, Bytes)>,
    /// For each token and each layer that runs, the places in `hottest` of its picks.
    picks: Vec<Vec<usize>>,
    /// The bytes of an expert, on average.
    typical: Bytes,
}

impl Drawn {
    fn of(model: &Model) -> Self {
        let mut every: Vec<ExpertId> = model.every().collect();
        let heat = |expert: ExpertId| {
            #[expect(clippy::cast_precision_loss, reason = "a few runs")]
            let runs = model.runs(expert.layer) as f64;
            model.heat(expert) * runs
        };
        every.sort_by(|&a, &b| heat(b).total_cmp(&heat(a)).then(a.cmp(&b)));
        let mut place = vec![0; model.count()];
        for (at, expert) in every.iter().enumerate() {
            place[expert.flat(model.experts)] = at;
        }
        let rng = &mut StdRng::seed_from_u64(0);
        let mut picks = Vec::new();
        for layer in model.layers.each() {
            let owner = model.owner(layer);
            let (own, chances) = (model.own(owner), model.chances(owner));
            for _ in 0..DRAWN {
                // The largest of these keys are a draw without return by the chances.
                let key = |chance: f64, rng: &mut StdRng| rng.random::<f64>().ln() / chance;
                let mut keys: Vec<(f64, usize)> = (model.experts_of(owner).zip(chances))
                    .filter(|(_, chance)| chance.0 > 0.0)
                    .map(|(expert, chance)| (key(chance.0, rng), place[expert.flat(model.experts)]))
                    .collect();
                keys.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                keys.truncate(own.picks.0 as usize);
                picks.push(keys.into_iter().map(|(_, at)| at).collect());
            }
        }
        let hottest: Vec<_> = every
            .into_iter()
            .map(|one| (one, model.bytes(one)))
            .collect();
        let bytes: u64 = hottest.iter().map(|(_, bytes)| bytes.0).sum();
        let typical = Bytes(bytes.checked_div(hottest.len() as u64).unwrap_or(0));
        Self {
            hottest,
            picks,
            typical,
        }
    }

    /// What a request takes with the weights where `homes` says, the hottest experts on the first card that has room.
    fn takes(&self, homes: &Homes, dense: Bytes, cards: &[Card], host: &Host) -> Takes {
        let used: Vec<usize> = [homes.layers_on]
            .iter()
            .chain(&homes.beside)
            .copied()
            .collect();
        let mut rooms: Vec<u64> = used.iter().map(|&c| cards[c].room.0).collect();
        rooms[0] -= dense.0;
        let mut missing = 0;
        let mut place = |&(_, bytes): &(ExpertId, Bytes)| {
            let at = rooms.iter().position(|&room| room >= bytes.0);
            match at {
                Some(at) => rooms[at] -= bytes.0,
                None => missing += bytes.0,
            }
            at.unwrap_or(used.len())
        };
        let places: Vec<usize> = self.hottest.iter().map(&mut place).collect();
        let mut waits = 0.0;
        for picks in &self.picks {
            let mut bytes = vec![0; used.len() + 1];
            for &at in picks {
                bytes[places[at]] += self.hottest[at].1.0;
            }
            // The places of a layer run at once, and it waits for the last of them.
            let times = bytes.iter().enumerate().filter(|(_, bytes)| **bytes > 0);
            let times = times.map(|(at, &bytes)| {
                let bytes = Bytes(bytes);
                match used.get(at) {
                    Some(&c) if at == 0 => cards[c].experts.takes(bytes),
                    Some(&c) => cards[c].trip + cards[c].experts.takes(bytes),
                    None => cards[homes.layers_on].to_host + host.experts.takes(bytes),
                }
            });
            waits += times.fold(0.0_f64, |most, time| most.max(time.0));
        }
        #[expect(clippy::cast_precision_loss, reason = "a small count")]
        let drawn = DRAWN as f64;
        let copies: f64 = used.iter().map(|&c| cards[c].copies.0).sum();
        #[expect(clippy::cast_precision_loss, reason = "far fewer than 2^52 bytes")]
        let copied = if copies > 0.0 {
            missing as f64 / copies
        } else {
            0.0
        };
        let layers = &cards[homes.layers_on];
        Takes {
            step: Seconds(layers.step.0 + waits / drawn),
            read: Seconds(layers.read.0 + copied),
        }
    }
}
