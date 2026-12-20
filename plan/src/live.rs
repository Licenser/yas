//! A machine and a model as a running yas tells of them: the rooms, speeds and times it measured of
//! late, and how often its answers picked each expert. Whatever it did not tell is named, not guessed.

#[cfg(test)]
mod tests;

use crate::machine::{Alike, Capacity, Device, Lane, Machine, Pool};
use crate::model::Model;
use crate::units::{
    Bytes, Chance, Experts, LaneId, Layers, Measured, Picks, PoolId, Rate, Rates, Seconds, Slots,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// A machine and a model to run on it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Setup {
    pub machine: Machine,
    pub model: Model,
}

/// What keeps a setup from being made of what yas told.
#[derive(Debug, Error)]
pub enum LiveError {
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A value yas has yet to measure, as by answers that do what it is of.
    #[error("yas has not measured {0} yet")]
    Unmeasured(String),
    #[error("layer {row} is told of {got} experts' picks and holds {want} experts")]
    Experts { row: usize, got: usize, want: usize },
    #[error(
        "layer {row} has {got} experts and {got_picks} picks a token, the first {want} and {want_picks}"
    )]
    Uneven {
        row: usize,
        got: u32,
        got_picks: u32,
        want: u32,
        want_picks: u32,
    },
}

/// A setup, and what to know of the values it is of.
#[derive(Clone, Debug, PartialEq)]
pub struct Live {
    pub setup: Setup,
    /// The value timed the longest ago, and how long.
    pub oldest: (String, Seconds),
}

/// What `/api/stats` says, as far as a setup needs it.
#[derive(Deserialize)]
struct Stats {
    lanes: Option<Told>,
    sampling: Option<Took>,
}

#[derive(Clone, Copy, Deserialize)]
struct Took {
    milliseconds: f64,
    age_seconds: f64,
}

#[derive(Deserialize)]
struct PassTime {
    tokens: u32,
    #[serde(flatten)]
    took: Took,
}

#[derive(Clone, Copy, Deserialize)]
struct Speed {
    bytes_per_second: f64,
    age_seconds: f64,
}

#[derive(Deserialize)]
struct Told {
    cards: Vec<Card>,
    host: Host,
    #[serde(default)]
    begins: Vec<PassTime>,
    layers: Vec<LayerTime>,
    #[serde(default)]
    heads: Vec<PassTime>,
    experts: Vec<LayerExperts>,
}

#[derive(Deserialize)]
struct Card {
    ordinal: u32,
    /// Its slots for experts by their size, those in the memory lent to it too.
    places: Vec<Alike>,
    copies_at_once: u32,
    times_over: u32,
    from_host: Vec<Sized>,
    to_host: Vec<Sized>,
    steps: Vec<Sized>,
    /// The layers whose experts it picks by a table, and what bringing one up to date takes.
    tables: u32,
    table_update: Option<Took>,
}

#[derive(Deserialize)]
struct Host {
    places: Vec<Alike>,
    reads_at_once: u32,
    times_over: u32,
    from_disk: Vec<AtOnce>,
    steps: Vec<Sized>,
}

#[derive(Deserialize)]
struct Sized {
    bytes: u64,
    #[serde(flatten)]
    speed: Speed,
}

#[derive(Deserialize)]
struct AtOnce {
    experts: u64,
    #[serde(flatten)]
    speed: Speed,
}

#[derive(Deserialize)]
struct LayerTime {
    row: usize,
    tokens: u32,
    #[serde(flatten)]
    took: Took,
}

#[derive(Deserialize)]
struct LayerExperts {
    row: usize,
    experts: u32,
    bytes: u64,
    picks: u32,
}

/// What `/api/experts` says of them: each layer's in each place, with their shares of its picks.
#[derive(Deserialize)]
struct Picked {
    layers: Vec<Vec<Row>>,
}

#[derive(Deserialize)]
struct Row {
    experts: Vec<usize>,
    shares_ppm: Vec<f64>,
}

/// The values taken so far, of which the oldest is kept.
struct Ages(Option<(String, f64)>);

impl Ages {
    fn note(&mut self, name: &str, age: f64) {
        if self.0.as_ref().is_none_or(|(_, oldest)| age > *oldest) {
            self.0 = Some((name.to_owned(), age));
        }
    }

    /// The time `took`, which is of `name`.
    fn time(&mut self, name: &str, took: Option<Took>) -> Result<Seconds, LiveError> {
        let took = took.ok_or_else(|| LiveError::Unmeasured(name.to_owned()))?;
        self.note(name, took.age_seconds);
        Ok(Seconds::ms(took.milliseconds))
    }

    /// The rates of `speeds`, each from so much on, which are of `name`.
    fn rates(
        &mut self,
        name: &str,
        speeds: impl Iterator<Item = (u64, Speed)>,
    ) -> Result<Rates, LiveError> {
        let measured = speeds.map(|(from, speed)| {
            self.note(name, speed.age_seconds);
            let rate = Rate(speed.bytes_per_second);
            Measured { from, rate }
        });
        let measured: Vec<Measured> = measured.collect();
        if measured.is_empty() {
            return Err(LiveError::Unmeasured(name.to_owned()));
        }
        Ok(Rates(measured))
    }
}

fn sized(speeds: &[Sized]) -> impl Iterator<Item = (u64, Speed)> {
    speeds.iter().map(|sized| (sized.bytes, sized.speed))
}

/// The setup of what yas told: `stats` as `/api/stats` gives it and `experts` as
/// `/api/experts?heat=steps` does.
///
/// Its pools are the disk, the host's memory and each card's, as far as they hold experts now. A copy
/// to or from a card goes at the speed of copies of the model's mean expert.
pub fn setup(stats: &str, experts: &str) -> Result<Live, LiveError> {
    let Stats { lanes, sampling } = serde_json::from_str(stats)?;
    let told = lanes.ok_or_else(|| LiveError::Unmeasured("anything".to_owned()))?;
    let picked: Picked = serde_json::from_str(experts)?;
    let mut ages = Ages(None);
    let model = model(&told.experts, &picked)?;
    let pool = |name: &str, places: &[Alike]| Pool {
        name: name.to_owned(),
        capacity: Capacity::Places(places.to_vec()),
    };
    let (disk, host) = (PoolId(0), PoolId(1));
    let mut pools = vec![
        Pool {
            name: "disk".to_owned(),
            capacity: Capacity::Everything,
        },
        pool("host", &told.host.places),
    ];
    let reads = told.host.from_disk.iter();
    let reads = reads.map(|read| (read.experts, read.speed));
    let reads = ages.rates("reads of experts from disk while answering", reads)?;
    let mut lanes = vec![Lane {
        name: "read".to_owned(),
        from: disk,
        to: host,
        rates: reads,
        slots: Slots(told.host.reads_at_once),
        over: None,
    }];
    let mut devices = vec![Device {
        name: "cpu".to_owned(),
        pool: host,
        rates: ages.rates("experts run by the host in steps", sized(&told.host.steps))?,
        times: told.host.times_over,
        row: None,
    }];
    let mean = model.expert_bytes.iter().map(|bytes| bytes.0).sum::<u64>();
    let mean = mean / model.expert_bytes.len() as u64;
    for card in &told.cards {
        let n = card.ordinal;
        let its = PoolId(pools.len() as u16);
        pools.push(pool(&format!("card{n}"), &card.places));
        let up = LaneId(lanes.len() as u16);
        let ways = [
            ("up", "to", host, its, &card.from_host, None),
            ("down", "from", its, host, &card.to_host, Some(up)),
        ];
        for (name, way, from, to, speeds, over) in ways {
            let rates = ages.rates(&format!("copies {way} GPU {n}"), sized(speeds))?;
            lanes.push(Lane {
                name: format!("{name}{n}"),
                from,
                to,
                rates: Rates::flat(rates.at(mean)),
                slots: Slots(card.copies_at_once),
                over,
            });
        }
        let update = || {
            let name = format!("updates of a layer's table on GPU {n}");
            ages.time(&name, card.table_update)
        };
        let row = (card.tables > 0).then(update).transpose()?;
        devices.push(Device {
            name: format!("card{n}"),
            pool: its,
            rates: ages.rates(
                &format!("experts run by GPU {n} in steps"),
                sized(&card.steps),
            )?,
            times: card.times_over,
            row,
        });
    }
    let layer_fixed = told.experts.iter().map(|layer| {
        let name = format!("what layer {} takes besides its experts", layer.row);
        let time = (told.layers.iter()).find(|time| (time.row, time.tokens) == (layer.row, 1));
        ages.time(&name, time.map(|time| time.took))
    });
    let layer_fixed = layer_fixed.collect::<Result<_, LiveError>>()?;
    let alone = |times: &[PassTime]| {
        times
            .iter()
            .find(|time| time.tokens == 1)
            .map(|time| time.took)
    };
    let begin = ages.time(
        "what a token takes before its first layer",
        alone(&told.begins),
    )?;
    let head = ages.time(
        "what a token takes after its last layer",
        alone(&told.heads),
    )?;
    let sampling = ages.time("what sampling a token takes", sampling)?;
    let machine = Machine {
        name: "yas".to_owned(),
        pools,
        lanes,
        devices,
        begin,
        layer_fixed,
        head,
        sampling,
    };
    let (name, age) = ages.0.expect("a speed at least");
    Ok(Live {
        setup: Setup { machine, model },
        oldest: (name, Seconds(age)),
    })
}

/// The model of `layers`, whose experts are as likely as their shares of the picks told.
fn model(layers: &[LayerExperts], picked: &Picked) -> Result<Model, LiveError> {
    let Some(first) = layers.first() else {
        return Err(LiveError::Unmeasured("any layer's experts".to_owned()));
    };
    let mut chances = Vec::new();
    for layer in layers {
        let row = layer.row;
        if (layer.experts, layer.picks) != (first.experts, first.picks) {
            return Err(LiveError::Uneven {
                row,
                got: layer.experts,
                got_picks: layer.picks,
                want: first.experts,
                want_picks: first.picks,
            });
        }
        let want = layer.experts as usize;
        let mut shares = vec![None; want];
        let places = picked.layers.get(row).map_or(&[][..], Vec::as_slice);
        for (id, share) in (places.iter()).flat_map(|row| row.experts.iter().zip(&row.shares_ppm)) {
            if let Some(told) = shares.get_mut(*id) {
                *told = Some(Chance(*share));
            }
        }
        let told: Vec<Chance> = shares.into_iter().flatten().collect();
        if told.len() != want {
            let got = told.len();
            return Err(LiveError::Experts { row, got, want });
        }
        if told.iter().all(|chance| chance.0 == 0.0) {
            let name = format!("which experts of layer {row} answers pick");
            return Err(LiveError::Unmeasured(name));
        }
        chances.extend(told);
    }
    Ok(Model {
        name: "yas".to_owned(),
        layers: Layers(layers.len() as u32),
        experts: Experts(first.experts),
        expert_bytes: layers.iter().map(|layer| Bytes(layer.bytes)).collect(),
        picks: Picks(first.picks),
        chances,
    })
}
