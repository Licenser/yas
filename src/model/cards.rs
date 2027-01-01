//! What a token's work takes on each card that could do it, measured before a load: where the weights go is a matter of
//! times, not of a card's name, its memory or its place in a list.

#[cfg(test)]
mod tests;

use super::load::multiplies_passes;
use crate::alone::prices::{Price, Product, READ};
use crate::config::{Kept, New};
use crate::experts::profile::Profile;
use crate::gpu::links::{self, Link};
use crate::gpu::{Bytes, Gpu, GpuError, Ordinal};
use crate::model_files::{ModelFiles, NumberFormat, TensorRef};
use crate::stats::BytesPerSecond;
use crate::tensors::of_experts;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::time::Duration;
use yas_plan::homes::{self, Homes, Takes};
use yas_plan::model::Model;
use yas_plan::units::{self, Chance, Experts, Layers, Picks, Rate, Seconds};

/// The matrices of one type that tokens multiply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Alike {
    kind: NumberFormat,
    count: usize,
    bytes: Bytes,
}

/// What a token has cards multiply for a model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TokenWork {
    /// The weights that every token needs, by their types.
    dense: Vec<Alike>,
    /// The experts' products, those of the most common type and sizes.
    picked: Option<Product>,
}

/// The part of the weights, as one in so many, below which a type is not timed by itself.
const FEW: usize = 20;

impl TokenWork {
    /// That of the model in `files`, whose tensors that `drafts` names only draft.
    pub(super) fn of(files: &ModelFiles, drafts: impl Fn(&str) -> bool) -> Self {
        let runs =
            |(name, tensor): &(&str, TensorRef)| multiplies_passes(name, *tensor) && !drafts(name);
        Self::by_types(files.tensors().filter(runs))
    }

    fn by_types<'a>(tensors: impl Iterator<Item = (&'a str, TensorRef<'a>)>) -> Self {
        let (mut dense, mut picked) = (Vec::<Alike>::new(), Vec::<(Product, usize)>::new());
        for (name, tensor) in tensors {
            let (kind, bytes) = (tensor.kind, tensor.size());
            if !of_experts(name) {
                match dense.iter_mut().find(|alike| alike.kind == kind) {
                    Some(alike) => {
                        alike.count += 1;
                        alike.bytes.0 += bytes;
                    }
                    None => dense.push(Alike {
                        kind,
                        count: 1,
                        bytes: Bytes(bytes),
                    }),
                }
            } else if let Some(product) = experts_product(name, tensor) {
                match picked.iter_mut().find(|(one, _)| *one == product) {
                    Some((_, count)) => *count += 1,
                    None => picked.push((product, 1)),
                }
            }
        }
        // The types of few weights take about what the most common one does.
        dense.sort_by_key(|alike| Reverse(alike.bytes));
        let all: usize = dense.iter().map(|alike| alike.bytes.0).sum();
        let few = dense
            .iter()
            .skip(1)
            .position(|alike| alike.bytes.0 * FEW < all);
        for alike in few.map_or_else(Vec::new, |few| dense.split_off(1 + few)) {
            dense[0].count += alike.count;
            dense[0].bytes.0 += alike.bytes.0;
        }
        let most = picked.into_iter().max_by_key(|&(_, count)| count);
        Self {
            dense,
            picked: most.map(|(product, _)| product),
        }
    }

    /// The products whose prices tell what it takes.
    fn products(&self) -> impl Iterator<Item = Product> {
        let dense = self.dense.iter();
        let dense =
            dense.flat_map(|alike| [Product::Dense(alike.kind), Product::DenseRead(alike.kind)]);
        dense.chain(self.picked)
    }
}

/// The products of a token with the experts whose last matrices are the tensor `name`, none for their other ones.
fn experts_product(name: &str, tensor: TensorRef) -> Option<Product> {
    let side = |at: usize| usize::try_from(*tensor.shape.dims().get(at)?).ok();
    name.contains("ffn_down").then_some(())?;
    Some(Product::Picked {
        kind: tensor.kind,
        hidden: side(0)?,
        dim: side(1)?,
    })
}

/// What a card takes for a token's work.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct CardTimes {
    pub gpu: Ordinal,
    /// The products with the weights that every token needs: of a token, and of each token of a prompt.
    pub dense: Duration,
    pub dense_read: Duration,
    /// Those of a token with the experts of a layer that it picks there.
    pub picked: Option<Price>,
    /// What a layer that another card runs waits besides for experts there, and one that it runs for the CPU's.
    pub trip: Duration,
    pub to_host: Duration,
    pub link: Link,
}

/// What each of `cards` takes for `work`, by what `kept` has of its products and else timed now and kept there; how fast
/// the links are is measured anew, as it is a matter of the slot.
///
/// # Errors
///
/// [`GpuError::Driver`] when a GPU cannot do the work.
pub(super) fn measured(
    cards: &[Gpu],
    work: &TokenWork,
    mut kept: Option<&mut Kept>,
) -> Result<Measured, GpuError> {
    let links = links::links(cards)?;
    let mut all = Vec::with_capacity(cards.len());
    for (gpu, link) in cards.iter().zip(links) {
        let of = gpu.identity()?;
        let known = |product: &Product| kept.as_deref()?.price_of(&of, product);
        let mut prices: Vec<(Product, Price)> = Vec::new();
        let mut new = Vec::new();
        for product in work.products() {
            if let Some(price) = known(&product) {
                prices.push((product, price));
                continue;
            }
            match product.timed_on(gpu) {
                Ok(price) => new.push((product, price)),
                // Such matrices run elsewhere than on this GPU, or are tables.
                Err(GpuError::Shape(why)) => {
                    tracing::debug!("GPU {} times no {product}: {why}", gpu.ordinal());
                }
                Err(err) => return Err(err),
            }
        }
        prices.extend(new.iter().copied());
        if let Some(kept) = kept.as_deref_mut().filter(|_| !new.is_empty())
            && let Err(err) = kept.keep(
                &of,
                New {
                    prices: new,
                    ..New::default()
                },
            )
        {
            let path = kept.path().display();
            tracing::warn!(
                "{path}: GPU {} will be timed anew, as this cannot keep its times: {err}",
                gpu.ordinal()
            );
        }
        let known = work
            .picked
            .filter(|picked| prices.iter().any(|(one, _)| one == picked));
        let row = known
            .map_or(Ok(None), |picked| picked.trip_to(gpu))?
            .unwrap_or_default();
        // A row goes by way of memory: from the card with the layers, and to this one where another has them.
        // TODO: take what the model's layers took on a card once they ran there: besides experts a token of Qwen4-35B takes 5.1 ms on an A40 and 9.4 on a 2080 Ti, where the products alone say 6.7 for both.
        // TODO: price steps of as many tokens as drafts make: a layer of Qwen4-35B on an A40 waits 38 us more for a 2080 Ti at five tokens, none at one.
        let [trip, to_host] = [2 * row, row];
        all.push(CardTimes::of(
            gpu.ordinal(),
            work,
            &prices,
            link,
            [trip, to_host],
        ));
    }
    let on_host = work.picked.and_then(Product::on_host);
    Ok(Measured {
        cards: all,
        on_host: on_host.map(Product::timed_on_host),
    })
}

impl CardTimes {
    /// Those of `work` on `gpu` by the `prices` of its products.
    fn of(
        gpu: Ordinal,
        work: &TokenWork,
        prices: &[(Product, Price)],
        link: Link,
        [trip, to_host]: [Duration; 2],
    ) -> Self {
        let price = |product| {
            prices
                .iter()
                .find(|(one, _)| *one == product)
                .map(|&(_, price)| price)
        };
        let all = |of: fn(NumberFormat) -> Product, tokens: usize| {
            let takes = |alike: &Alike| {
                let bytes = Bytes(alike.bytes.0 * tokens);
                Some(price(of(alike.kind))?.takes(alike.count, bytes))
            };
            work.dense.iter().filter_map(takes).sum::<Duration>()
        };
        Self {
            gpu,
            dense: all(Product::Dense, 1),
            dense_read: all(Product::DenseRead, READ as usize) / READ,
            picked: work.picked.and_then(price),
            trip,
            to_host,
            link,
        }
    }

    /// Logs them.
    fn tell(&self) {
        let Self {
            gpu,
            dense,
            dense_read,
            picked,
            trip,
            to_host,
            link,
        } = self;
        let gb = |speed: BytesPerSecond| speed.0 / 1e9;
        let picked = picked.map_or_else(String::new, |price| {
            format!(
                ", experts {:.0} us a layer and {:.0} us a GiB",
                price.start, price.each_gib
            )
        });
        tracing::info!(
            "GPU {gpu}: dense weights take {:.2} ms for a token and {:.3} ms for each of a prompt{picked}; copies go at {:.1} GB/s there, {:.1} with all GPUs' at once, and {:.1} back; a layer waits {:.0} us for experts there and {:.0} us from there for the CPU's",
            dense.as_secs_f64() * 1e3,
            dense_read.as_secs_f64() * 1e3,
            gb(link.to_card),
            gb(link.to_card_among),
            gb(link.from_card),
            trip.as_secs_f64() * 1e6,
            to_host.as_secs_f64() * 1e6,
        );
    }
}

/// What was measured before a load: each card, and what the CPU takes for experts in memory.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Measured {
    pub cards: Vec<CardTimes>,
    pub on_host: Option<Price>,
}

impl Measured {
    /// Logs it.
    pub(super) fn tell(&self) {
        self.cards.iter().for_each(CardTimes::tell);
        if let Some(Price { start, each_gib }) = self.on_host {
            tracing::info!("the CPU: experts {start:.0} us a layer and {each_gib:.0} us a GiB");
        }
    }
}

/// The experts of a model before they are loaded.
pub(super) struct Routing<'a> {
    pub files: &'a ModelFiles,
    /// The layers with experts, how many experts each has and how many of them a token picks.
    pub layers: usize,
    pub experts: usize,
    pub picks: usize,
    /// How often each was picked before, where that is known.
    pub profile: Option<&'a Profile>,
}

/// A small count as GLADOS takes it.
fn counted(count: usize) -> u32 {
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// How experts' chances lean where no profile tells: the `n`-th of a layer as likely as `1 / n^LEAN`.
const LEAN: f64 = 1.0;

impl Routing<'_> {
    /// Them as GLADOS sees a model, whose tensors that `drafts` names only draft.
    fn model(&self, drafts: impl Fn(&str) -> bool) -> Model {
        let mut sizes = BTreeMap::<usize, usize>::new();
        for (name, tensor) in self.files.tensors() {
            let layer = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'));
            let layer = layer.and_then(|(layer, _)| layer.parse().ok());
            if let Some(layer) = layer.filter(|_| of_experts(name) && !drafts(name)) {
                *sizes.entry(layer).or_default() += tensor.size();
            }
        }
        let mut bytes: Vec<units::Bytes> = (sizes.into_values())
            .map(|all| units::Bytes((all / self.experts) as u64))
            .collect();
        let last = bytes.last().copied().unwrap_or(units::Bytes(0));
        bytes.resize(self.layers, last);
        let leaning = (1..=counted(self.experts)).map(|n| f64::from(n).powf(-LEAN));
        let rows: Vec<&[u32]> = self
            .profile
            .map_or_else(Vec::new, |profile| profile.rows().collect());
        let chances = (0..self.layers).flat_map(|layer| {
            let row = rows
                .get(layer)
                .filter(|row| row.iter().any(|&picks| picks > 0));
            let own: Vec<f64> = match row {
                Some(row) => row
                    .iter()
                    .take(self.experts)
                    .map(|&picks| f64::from(picks))
                    .collect(),
                None => leaning.clone().collect(),
            };
            own.into_iter().map(Chance)
        });
        Model {
            name: String::new(),
            layers: Layers(counted(self.layers)),
            experts: Experts(counted(self.experts)),
            expert_bytes: bytes,
            own_bytes: Vec::new(),
            picks: Picks(counted(self.picks)),
            chances: chances.collect(),
            types: Vec::new(),
            own: Vec::new(),
        }
    }
}

/// The tokens of the prompt of a request that choices are compared by.
const PROMPT: u32 = 1024;

/// What a card has free, and what the longest pass and its conversation take of the one that runs the layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Room {
    pub free: Bytes,
    pub pass: Bytes,
}

impl Measured {
    /// Where the weights of a model with the experts `routing` go among the cards, which have `rooms`, and what a request
    /// takes then: every choice, the soonest first.
    pub(super) fn homes(
        &self,
        work: &TokenWork,
        routing: &Routing,
        drafts: impl Fn(&str) -> bool,
        rooms: &[Room],
    ) -> Vec<(Homes, Takes)> {
        let dense: usize = work.dense.iter().map(|alike| alike.bytes.0).sum();
        let several = self.cards.len() > 1;
        let cards = self
            .cards
            .iter()
            .zip(rooms)
            .map(|(card, room)| homes::Card {
                room: units::Bytes(room.free.0 as u64),
                pass: units::Bytes(room.pass.0 as u64),
                step: Seconds(card.dense.as_secs_f64()),
                read: Seconds(card.dense_read.as_secs_f64() * f64::from(PROMPT)),
                experts: priced(card.picked),
                trip: Seconds(card.trip.as_secs_f64()),
                to_host: Seconds(card.to_host.as_secs_f64()),
                copies: Rate(
                    if several {
                        card.link.to_card_among
                    } else {
                        card.link.to_card
                    }
                    .0,
                ),
            });
        let cards: Vec<_> = cards.collect();
        let host = homes::Host {
            experts: priced(self.on_host),
        };
        homes::homes(
            &routing.model(drafts),
            units::Bytes(dense as u64),
            &cards,
            &host,
        )
    }
}

/// `price` as GLADOS counts, nothing where it is not known.
fn priced(price: Option<Price>) -> homes::Price {
    let Price { start, each_gib } = price.unwrap_or_default();
    homes::Price {
        start: Seconds(start / 1e6),
        each_byte: Seconds(each_gib / 1e6 / f64::from(1 << 30)),
    }
}
