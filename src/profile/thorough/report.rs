//! The report: what a card does, what the times say of yas's kernels for its architecture alone against those that it
//! shares with the cards before, where it has some, and what yas would do better there.

#[cfg(test)]
mod tests;

use super::ThoroughError;
use super::kernel_tests::{Outcome, Tested};
use super::measured::{Build, BuildTimes, Card, Decoded, Profiled, Speed, Timed, lines, one};
use super::parts::{Folder, LeftOut, Part, left_out};
use crate::gpu::Way;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

/// The largest difference that results of products in the same formats may have, as a part of the largest result.
const ALIKE: f64 = 1e-3;

/// The most rows of a table of the slowest or the soonest.
const MOST_ROWS: usize = 40;

/// What each build with other sizes changes, by its number.
const SIZES: [(u8, &str); 3] = [
    (
        1,
        "two tiles on their way in place of three, the loads of Q5_K in the other order, half the index keys a block, \
         twice the tokens a batch of tiles, wider steps of spread rows, STQ without a prefetch to the L2, FP8 experts \
         of few tokens in the tiles of the others",
    ),
    (
        2,
        "f32 tiles of levels as on Ampere, bulk copies by 128 threads, half the tokens of index scores, half the \
         tokens a batch of tiles, narrower steps of spread rows, STQ's dependents started after its columns",
    ),
    (
        3,
        "half the blocks of STQ's rows, twice the bytes of a bulk copy",
    ),
];

/// What no run of this program measures, on any card and on a Blackwell card.
const NEVER: [&str; 7] = [
    "tiles of other than 128 rows, and spread rows with several blocks to a multiprocessor of other counts than yas's",
    "DeepSeek's attention with other tiles, and its index with other batches",
    "the patches of pictures",
    "STQ at rates between those timed (24, 32, 40, 48, 56 and 64 words a tile)",
    "EXL3 at bits between those timed (2, 3, 4, 5, 6 and 8 a weight)",
    "Qwen4's stream reads, routing and DeepSeek's own attention by themselves: only a model's profile times them",
    "several cards together, and experts that lie in RAM, unless a model that was profiled needs them",
];
const NEVER_ON_BLACKWELL: [&str; 2] = [
    "MXFP8 experts with three tiles on their way: these need more shared memory than a block has",
    "the kernels' builds for compute capability 9 to 11",
];

type Told = Result<String, ThoroughError>;

/// The report on all that is in `folder`, of the `parts` that were to be measured.
pub fn of(folder: &Folder, parts: &[Part]) -> Told {
    let card: Card = one(folder, "card.json")?.unwrap_or_default();
    let tests: Option<Vec<Tested>> = one(folder, "tests.json")?;
    let operations: Vec<Timed> = lines(folder, "operations.jsonl")?;
    let mut models = Vec::new();
    while let Some(runs) = Runs::of(folder, models.len() + 1)? {
        models.push(runs);
    }
    let name = card.gpu.get("name").and_then(Value::as_str);
    let mut text = format!("# yas on {}\n\n", name.unwrap_or("a card"));
    text += &findings(&card, &models, tests.as_deref(), &operations);
    text += &about_card(&card);
    for (n, runs) in (1..).zip(&models) {
        text += &runs.told(n);
        text += &settings(folder, n)?;
    }
    text += &tests_told(tests.as_deref());
    text += &operations_told(&operations);
    text += &sizes_told(&operations);
    text += &ways_told(&operations);
    text += &basics_told(&lines(folder, "basics.jsonl")?);
    text += &open(folder, &card, parts)?;
    Ok(text)
}

/// A table with these `heads`, the columns after the first `names` of which hold numbers.
fn table(heads: &[&str], names: usize, rows: &[Vec<String>]) -> String {
    let line = |cells: &[String]| format!("| {} |\n", cells.join(" | "));
    let heads: Vec<String> = heads.iter().map(ToString::to_string).collect();
    let rule = (0..heads.len()).map(|at| if at < names { ":--" } else { "--:" }.to_owned());
    let mut text = line(&heads) + &line(&rule.collect::<Vec<_>>());
    text.extend(rows.iter().map(|row| line(row)));
    text + "\n"
}

/// The middle one of `values`, or the mean of the two in the middle; none without any.
fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    let high = *sorted.get(middle)?;
    Some(if sorted.len().is_multiple_of(2) {
        f64::midpoint(sorted[middle - 1], high)
    } else {
        high
    })
}

/// The least and the most of `values`.
fn bounds(values: &[f64]) -> Option<[f64; 2]> {
    let least = values.iter().copied().reduce(f64::min)?;
    Some([least, values.iter().copied().reduce(f64::max)?])
}

/// Whether every one of `values` is above every one of `others`.
fn above(values: &[f64], others: &[f64]) -> bool {
    (bounds(values).zip(bounds(others))).is_some_and(|([least, _], [_, most])| least > most)
}

/// `value` with three digits or all before the point.
fn short(value: f64) -> String {
    let digits: usize = match value.abs() {
        x if x >= 100.0 => 0,
        x if x >= 10.0 => 1,
        x if x >= 1.0 => 2,
        x if x >= 0.1 => 3,
        _ => 4,
    };
    format!("{value:.digits$}")
}

fn or_none(value: Option<f64>) -> String {
    value.map_or_else(String::new, short)
}

/// How much `value` is above `reference`, as a share of it.
fn change(value: Option<f64>, reference: Option<f64>) -> String {
    let share = value
        .zip(reference)
        .map(|(value, reference)| value / reference - 1.0);
    share.map_or_else(String::new, |share| format!("{:+.1}%", share * 100.0))
}

/// The options that turn off the kernels written for an architecture alone, each with the name of a run with it.
const OPT_OUTS: [(&str, &str); 2] = [("--no-ada", "no-ada"), ("--no-blackwell", "no-blackwell")];

/// The runs of a model, by their names in the folder.
struct Runs {
    /// The one by the kernels that the card shares with those before it, and the option that it ran with.
    shared: Option<Profiled>,
    opt_out: &'static str,
    own: Option<Profiled>,
    in_fp8: Option<Profiled>,
    again: Option<Profiled>,
}

/// Takes a speed from a run, each time it was measured.
type Taken = Box<dyn Fn(&Profiled) -> Vec<f64>>;

/// A speed of a model: what it is, and how to take it from a run, in tokens a second.
struct Measure {
    name: String,
    of: Taken,
}

impl Profiled {
    /// Each speed that it tells: prefill by the length of the prompt, then decode by the question and the drafts.
    fn measures(&self) -> Vec<Measure> {
        let lengths = self
            .reading
            .iter()
            .filter(|reads| !reads.drafts)
            .map(|reads| reads.tokens);
        let prefill = lengths.map(|tokens| Measure {
            name: format!("prefill of {tokens} tokens"),
            of: Box::new(move |of| of.prefill(tokens)),
        });
        let mut all: Vec<Measure> = prefill.collect();
        for answer in &self.decoding {
            for run in &answer.runs {
                let (question, drafts) = (answer.question.clone(), run.drafts);
                let with = if drafts { "with" } else { "without" };
                all.push(Measure {
                    name: format!("decode of {question}, {with} drafts"),
                    of: Box::new(move |of| of.decode(&question, drafts)),
                });
            }
        }
        all
    }

    /// The tokens a second of each read of `tokens` tokens without drafts.
    fn prefill(&self, tokens: u32) -> Vec<f64> {
        let reads = self
            .reading
            .iter()
            .filter(|reads| reads.tokens == tokens && !reads.drafts);
        let times = reads.flat_map(|reads| &reads.milliseconds);
        times.map(|ms| f64::from(tokens) * 1e3 / ms).collect()
    }

    /// The tokens a second of each replay of the answer to `question`.
    fn decode(&self, question: &str, drafts: bool) -> Vec<f64> {
        let answers = self
            .decoding
            .iter()
            .filter(|answer| answer.question == question);
        let runs = answers
            .flat_map(|answer| &answer.runs)
            .filter(|run| run.drafts == drafts);
        let steps = runs
            .flat_map(|run| &run.replays)
            .map(|replay| &replay.step_milliseconds);
        steps
            .map(|steps| count(steps.len()) * 1e3 / steps.iter().sum::<f64>())
            .collect()
    }

    /// How many choices of launches had a way that yas has for Ada or Blackwell cards alone, and how many take it, by the
    /// choice and the way.
    fn newer_ways(&self) -> BTreeMap<(&str, Way), [usize; 2]> {
        let mut all = BTreeMap::new();
        for raced in self.gpus.iter().flat_map(|gpu| &gpu.choices) {
            for way in raced.ways.iter().map(|ran| ran.way) {
                if way.is_of_newer_cards() {
                    let [had, take] = all.entry((&*raced.choice, way)).or_insert([0; 2]);
                    *had += 1;
                    *take += usize::from(raced.takes == way);
                }
            }
        }
        all
    }

    /// The milliseconds a token that each kernel takes of the steps without drafts.
    fn kernels(&self) -> BTreeMap<&str, f64> {
        let steps = self
            .kernels
            .iter()
            .filter(|passes| passes.part == "steps" && !passes.drafts);
        let mut all = BTreeMap::new();
        let mut tokens = 0;
        for passes in steps {
            tokens += passes.tokens;
            for worked in passes.gpus.iter().flat_map(|gpu| &gpu.work) {
                *all.entry(worked.name.as_str()).or_insert(0.0) += worked.milliseconds;
            }
        }
        for milliseconds in all.values_mut() {
            *milliseconds /= f64::from(tokens.max(1));
        }
        all
    }
}

#[expect(clippy::cast_precision_loss)]
fn count(n: usize) -> f64 {
    n as f64
}

/// `way` as the profile writes it.
fn named(way: Way) -> String {
    let named = serde_json::to_value(way).unwrap_or_default();
    format!("`{}`", named.as_str().unwrap_or_default())
}

/// The sums of the first and of the second numbers of `pairs`.
fn sums<'p>(pairs: impl IntoIterator<Item = &'p [usize; 2]>) -> [usize; 2] {
    (pairs.into_iter()).fold([0; 2], |[first, second], pair| {
        [first + pair[0], second + pair[1]]
    })
}

impl Runs {
    /// Those of model `n`, none where it has none yet.
    fn of(folder: &Folder, n: usize) -> Result<Option<Self>, ThoroughError> {
        let run = |name: &str| one(folder, format!("model-{n}/{name}.json"));
        let (mut shared, mut opt_out) = (None, "");
        for (option, name) in OPT_OUTS {
            if let Some(found) = run(name)? {
                (shared, opt_out) = (Some(found), option);
            }
        }
        let runs = Self {
            shared,
            opt_out,
            own: run("own")?,
            in_fp8: run("own-in-fp8")?,
            again: run("own-again")?,
        };
        let any = [&runs.shared, &runs.own, &runs.in_fp8, &runs.again];
        Ok(any.iter().any(|run| run.is_some()).then_some(runs))
    }

    /// `measure` of both runs of yas's own kernels.
    fn own(&self, measure: &Measure) -> Vec<f64> {
        let runs = [&self.own, &self.again].into_iter().flatten();
        runs.flat_map(|run| (measure.of)(run)).collect()
    }

    /// Each speed by the shared kernels, and by yas's own.
    fn speeds(&self) -> Vec<(Measure, Vec<f64>, Vec<f64>)> {
        let any = [&self.shared, &self.own, &self.again, &self.in_fp8];
        let measures = any
            .into_iter()
            .flatten()
            .next()
            .map_or_else(Vec::new, Profiled::measures);
        let of = |measure: Measure| {
            let shared = self
                .shared
                .as_ref()
                .map_or_else(Vec::new, |run| (measure.of)(run));
            let own = self.own(&measure);
            (measure, shared, own)
        };
        measures.into_iter().map(of).collect()
    }

    /// Where the answers by yas's own kernels leave those by the shared ones, for each question that both answered.
    fn answers(&self) -> Vec<(String, usize, Option<usize>)> {
        let (Some(shared), Some(own)) = (&self.shared, self.own.as_ref().or(self.again.as_ref()))
        else {
            return Vec::new();
        };
        let of = |answer: &Decoded| {
            let other = own
                .decoding
                .iter()
                .find(|other| other.question == answer.question)?;
            let mut pairs = answer.answer.iter().zip(&other.answer);
            let apart = pairs.position(|(a, b)| a != b);
            Some((answer.question.clone(), answer.answer.len(), apart))
        };
        shared.decoding.iter().filter_map(of).collect()
    }

    /// The section on model `n`.
    fn told(&self, n: usize) -> String {
        let mut text = format!("## Model {n}\n\n");
        let any = [&self.shared, &self.own, &self.in_fp8, &self.again];
        if let Some(weights) = any.into_iter().flatten().find_map(|run| run.model.as_ref()) {
            let mut parts: Vec<_> = weights.tensors.iter().collect();
            parts.sort_by(|a, b| b.bytes.total_cmp(&a.bytes));
            let told = parts
                .iter()
                .map(|of| format!("{} in {} ({:.1} GB)", of.part, of.kind, of.bytes / 1e9));
            let told: Vec<_> = told.collect();
            let _ = writeln!(
                text,
                "Architecture `{}`: {}.\n",
                weights.architecture,
                told.join(", ")
            );
        }
        text += "Tokens a second, more is better. ";
        if self.shared.is_some() {
            let _ = write!(text, "The shared kernels are those of `{}`. ", self.opt_out);
        }
        text +=
            "yas's own ran twice; their least and most show how far runs of the same stray.\n\n";
        let (compared, in_fp8) = (self.shared.is_some(), self.in_fp8.is_some());
        let columns = [
            (true, ""),
            (compared, "shared"),
            (true, "own"),
            (compared, "own against shared"),
            (true, "own, least to most"),
            (in_fp8, "own with `--with-scissors=fp8`"),
            (compared && in_fp8, "that against shared"),
        ];
        let told = |cells: [String; 7]| {
            let cells = columns.iter().zip(cells).filter(|((told, _), _)| *told);
            cells.map(|(_, cell)| cell).collect::<Vec<_>>()
        };
        let rows = self.speeds().into_iter().map(|(measure, shared, own)| {
            let in_fp8 = self
                .in_fp8
                .as_ref()
                .map_or_else(Vec::new, |run| (measure.of)(run));
            let [reference, own_median] = [&shared, &own].map(|values| median(values));
            let range = bounds(&own).map_or_else(String::new, |[least, most]| {
                format!("{} to {}", short(least), short(most))
            });
            let in_fp8 = median(&in_fp8);
            told([
                measure.name,
                or_none(reference),
                or_none(own_median),
                change(own_median, reference),
                range,
                or_none(in_fp8),
                change(in_fp8, reference),
            ])
        });
        let heads = columns.iter().filter(|(told, _)| *told);
        let heads: Vec<&str> = heads.map(|(_, head)| *head).collect();
        text += &table(&heads, 1, &rows.collect::<Vec<_>>());
        for (question, tokens, apart) in self.answers() {
            let _ = match apart {
                None => writeln!(
                    text,
                    "- The answer in {question} is the same by both kernels, all {tokens} tokens of it."
                ),
                Some(at) => writeln!(
                    text,
                    "- The answer in {question} differs from token {} of {tokens} on.",
                    at + 1
                ),
            };
        }
        for (run, with) in [
            (&self.own, ""),
            (&self.in_fp8, " with `--with-scissors=fp8`"),
        ] {
            let ways = run.as_ref().map_or_default(Profiled::newer_ways);
            if ways.is_empty() {
                continue;
            }
            let [had, take] = sums(ways.values());
            let each: Vec<_> = (ways.iter())
                .map(|((choice, way), [had, take])| {
                    format!("{take} of {had} of `{choice}` {}", named(*way))
                })
                .collect();
            let _ = writeln!(
                text,
                "- Launches{with} take a way that yas has for newer cards alone in {take} of the {had} choices that have \
                 one: {}.",
                each.join(", ")
            );
        }
        text.push('\n');
        text + &self.kernels()
    }

    /// The kernels that take the most of a decoded token.
    fn kernels(&self) -> String {
        let Some(own) = &self.own else {
            return String::new();
        };
        let compared = self.shared.is_some();
        let shared = (self.shared.as_ref()).map_or_else(BTreeMap::new, Profiled::kernels);
        let own = own.kernels();
        let names: BTreeSet<&str> = shared.keys().chain(own.keys()).copied().collect();
        let mut rows: Vec<_> = names
            .into_iter()
            .map(|name| (name, shared.get(name), own.get(name)))
            .collect();
        let most = |row: &(&str, Option<&f64>, Option<&f64>)| {
            row.1
                .copied()
                .unwrap_or(0.0)
                .max(row.2.copied().unwrap_or(0.0))
        };
        rows.sort_by(|a, b| most(b).total_cmp(&most(a)));
        let rows = rows.iter().take(MOST_ROWS / 2).map(|(name, shared, own)| {
            let shared = compared.then(|| or_none(shared.copied()));
            let cells = [
                Some(format!("`{name}`")),
                shared,
                Some(or_none(own.copied())),
            ];
            cells.into_iter().flatten().collect::<Vec<_>>()
        });
        let heads = [Some("kernel"), compared.then_some("shared"), Some("own")];
        let heads: Vec<&str> = heads.into_iter().flatten().collect();
        "Milliseconds of each kernel for a decoded token without drafts, less is better. Kernels are held up to be \
         timed, so they take longer together than a step does.\n\n"
            .to_owned()
            + &table(&heads, 1, &rows.collect::<Vec<_>>())
    }
}

/// What the settings of yas's code are worth at other values with model `n`.
fn settings(folder: &Folder, n: usize) -> Told {
    let mut runs = Vec::new();
    let mut names: Vec<_> = match folder.path(format!("settings-{n}")).read_dir() {
        Ok(files) => files
            .map(|file| Ok(file?.file_name()))
            .collect::<std::io::Result<_>>()?,
        Err(_) => return Ok(String::new()),
    };
    names.sort();
    for name in names {
        let name = name.to_string_lossy().into_owned();
        let Some(setting) = name
            .strip_suffix(".json")
            .and_then(|name| name.split_once('-'))
        else {
            continue;
        };
        if let Some(run) = one::<Profiled>(folder, format!("settings-{n}/{name}"))? {
            runs.push((setting.1.to_owned(), run));
        }
    }
    Ok(settings_told(&runs))
}

/// The table of `runs`, each at a setting or `own`.
fn settings_told(runs: &[(String, Profiled)]) -> String {
    let (own, held): (Vec<_>, Vec<_>) = runs.iter().partition(|(name, _)| name == "own");
    let Some((_, first)) = own.first() else {
        return String::new();
    };
    let measures = first.measures();
    let baselines: Vec<Vec<f64>> = (measures.iter())
        .map(|measure| own.iter().flat_map(|(_, run)| (measure.of)(run)).collect())
        .collect();
    let mut rows = Vec::new();
    for (name, run) in held {
        for (measure, own) in measures.iter().zip(&baselines) {
            let values = (measure.of)(run);
            let verdict = if above(&values, own) {
                "faster"
            } else if above(own, &values) {
                "slower"
            } else {
                continue;
            };
            let (value, reference) = (median(&values), median(own));
            let gain = value
                .zip(reference)
                .map_or(0.0, |(value, reference)| value / reference - 1.0);
            let row = vec![
                format!("`{name}`"),
                measure.name.clone(),
                verdict.to_owned(),
                or_none(reference),
                or_none(value),
                change(value, reference),
            ];
            rows.push((gain, row));
        }
    }
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let all = rows.len();
    let faster = rows.iter().filter(|(gain, _)| *gain > 0.0).count();
    let rows: Vec<_> = rows
        .into_iter()
        .take(MOST_ROWS.max(faster))
        .map(|(_, row)| row)
        .collect();
    format!(
        "### Settings at other values\n\nTokens a second, more is better. {} values were tried, one at a time, with {} \
         runs of yas's own values among them. Only speeds outside the range of all those runs are listed: {all}, of \
         which {faster} are faster and lead the table{}.\n\n",
        runs.len() - own.len(),
        own.len(),
        if rows.len() < all {
            ", and the slowest are left out"
        } else {
            ""
        },
    ) + &table(
        &[
            "setting",
            "speed",
            "",
            "yas's own value",
            "this value",
            "against yas's own",
        ],
        3,
        &rows,
    )
}

/// How far apart equal builds are: the milliseconds of each operation that yas's own build ran twice, the shortest
/// first, and the share by which its two times differ.
struct Strays(Vec<(f64, f64)>);

impl Strays {
    /// How many operations of about the same length tell how far one strays: short ones stray more than long ones.
    const ALIKE: usize = 60;

    fn of(operations: &[Timed]) -> Self {
        let both = operations.iter().filter_map(|timed| {
            let [own, again] = [Build::Own, Build::OwnAgain].map(|build| timed.by(build));
            let (own, again) = (median(&own?.milliseconds)?, median(&again?.milliseconds)?);
            Some((own, (again / own - 1.0).abs()))
        });
        let mut all: Vec<_> = both.collect();
        all.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self(all)
    }

    /// The share that 19 of 20 operations of about `milliseconds` differ by at most, none where no build ran twice.
    fn at(&self, milliseconds: f64) -> f64 {
        let at = self.0.partition_point(|(of, _)| *of < milliseconds);
        let last = self.0.len().saturating_sub(Self::ALIKE);
        let first = at.saturating_sub(Self::ALIKE / 2).min(last);
        let mut near: Vec<f64> = (self.0[first..].iter())
            .take(Self::ALIKE)
            .map(|(_, share)| *share)
            .collect();
        near.sort_by(f64::total_cmp);
        let within = (near.len() * 19).div_ceil(20);
        within.checked_sub(1).map_or(0.0, |at| near[at])
    }

    /// Whether `times` are below `others` by more than equal builds differ.
    fn sooner(&self, times: &[f64], others: &[f64]) -> bool {
        let Some((time, other)) = median(times).zip(median(others)) else {
            return false;
        };
        above(others, times) && (time / other - 1.0).abs() > self.at(other)
    }

    /// What it says of the shortest and the longest operations.
    fn told(&self) -> String {
        let (Some((shortest, _)), Some((longest, _))) = (self.0.first(), self.0.last()) else {
            return String::new();
        };
        let [short, long] = [*shortest, *longest].map(|ms| self.at(ms) * 100.0);
        format!(
            "yas's own build ran twice in each turn: in 19 of 20 operations the two differ by at most {short:.1}% among \
             the shortest ones and {long:.1}% among the longest. "
        )
    }
}

/// What tells the operations of a table apart.
const BY_WEIGHTS: [&str; 2] = ["operation", "weights"];

/// How operations by one build, or in one way, compare with the same by another.
#[derive(Default)]
struct Against {
    cases: usize,
    sooner: usize,
    later: usize,
    changes: Vec<f64>,
}

impl Against {
    /// Counts a case that took `ours` against `theirs`.
    fn add(&mut self, ours: &[f64], theirs: &[f64], strays: &Strays) {
        let Some((one, other)) = median(ours).zip(median(theirs)) else {
            return;
        };
        self.cases += 1;
        self.sooner += usize::from(strays.sooner(ours, theirs));
        self.later += usize::from(strays.sooner(theirs, ours));
        self.changes.push(one / other - 1.0);
    }
}

/// `build` against `reference` in each kind of operation and type of weights, in the order they were timed.
fn against(
    operations: &[Timed],
    build: Build,
    reference: Build,
    strays: &Strays,
) -> Vec<((String, String), Against)> {
    let mut all: Vec<((String, String), Against)> = Vec::new();
    for timed in operations {
        let (Some(ours), Some(theirs)) = (timed.by(build), timed.by(reference)) else {
            continue;
        };
        let kind = timed.kind();
        let at = all
            .iter()
            .position(|(of, _)| *of == kind)
            .unwrap_or_else(|| {
                all.push((kind, Against::default()));
                all.len() - 1
            });
        (all[at].1).add(&ours.milliseconds, &theirs.milliseconds, strays);
    }
    all
}

fn percent(share: Option<f64>) -> String {
    share.map_or_else(String::new, |share| format!("{:+.1}%", share * 100.0))
}

/// The table of `against` for a report, whose first two columns have the heads `of`.
fn against_told(of: [&str; 2], against: &[((String, String), Against)]) -> String {
    let rows = against.iter().map(|((first, second), of)| {
        let [least, most] = bounds(&of.changes).map_or([None; 2], |bounds| bounds.map(Some));
        vec![
            first.clone(),
            second.clone(),
            of.cases.to_string(),
            of.sooner.to_string(),
            of.later.to_string(),
            percent(median(&of.changes)),
            percent(least),
            percent(most),
        ]
    });
    table(
        &[
            of[0],
            of[1],
            "cases",
            "sooner",
            "later",
            "median change of the time",
            "best",
            "worst",
        ],
        2,
        &rows.collect::<Vec<_>>(),
    )
}

fn operations_told(operations: &[Timed]) -> String {
    if operations.is_empty() {
        return String::new();
    }
    let all = crate::alone::Operation::all().len();
    let mut text = format!(
        "## The kernels by themselves\n\n{} of {all} operations were timed on random weights, each at one shape and \
         count of tokens, by all builds of the kernels that the card has in turn, 6 times. Every operation's times are \
         in `operations.csv`, and each single one with the ways it was run in in `operations.jsonl`.\n\n",
        operations.len()
    );
    let strays = Strays::of(operations);
    let own = against(operations, Build::Own, Build::Shared, &strays);
    if !own.is_empty() {
        text += &strays.told();
        text += "A case is *sooner* or *later* where all 6 times are below or above all of the reference's, by more than \
                 the equal builds differ in operations that take about as long. Less time is better.\n\n\
                 ### Own kernels against the shared ones\n\n";
        text += &against_told(BY_WEIGHTS, &own);
    }
    let in_fp8 = against(operations, Build::OwnInFp8, Build::Shared, &strays);
    if !in_fp8.is_empty() {
        text += "### The same with `--with-scissors=fp8`, which rounds weights and tokens, against the shared kernels\n\n";
        text += &against_told(BY_WEIGHTS, &in_fp8);
    }
    let wrong = wrong(operations);
    if !wrong.is_empty() {
        text += "### Operations that failed or gave other results\n\n";
        text += &table(
            &["operation", "weights", "sizes", "kernels", "what happened"],
            5,
            &wrong,
        );
    }
    text
}

/// The operations whose times count for nothing.
fn wrong(operations: &[Timed]) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    for timed in operations {
        let mut told = |build: String, what: String| {
            let (operation, weights) = timed.kind();
            rows.push(vec![
                operation,
                weights,
                timed.sizes(),
                build,
                what.replace(['\n', '|'], " "),
            ]);
        };
        if let Some(why) = &timed.broke {
            told(
                "one of all".to_owned(),
                format!("it ended the program: {why}"),
            );
        }
        for of in &timed.builds {
            let build = format!("{:?}", of.build);
            if let Some(why) = &of.failed {
                told(build, why.clone());
            } else if let Some(took) = &of.took
                && of.build != Build::OwnInFp8
                && took.differs.is_none_or(|differs| differs > ALIKE)
            {
                let by = took.differs.map_or_else(
                    || "beyond any number".to_owned(),
                    |differs| format!("by {differs:.1e} of the largest result"),
                );
                told(build, format!("results differ {by}"));
            }
        }
    }
    rows
}

fn sizes_told(operations: &[Timed]) -> String {
    let resized = |of: &BuildTimes| matches!(of.build, Build::Resized(_));
    if !(operations.iter()).any(|timed| timed.builds.iter().any(resized)) {
        return String::new();
    }
    let mut text = "## Kernels built with other sizes\n\nAgainst yas's own sizes with `--with-scissors=fp8`, as these \
                    builds ran with it too. Only the operations are listed that a build ran sooner in more cases than \
                    later.\n\n"
        .to_owned();
    let strays = Strays::of(operations);
    for (n, changes) in SIZES {
        let mut better = against(operations, Build::Resized(n), Build::OwnInFp8, &strays);
        better.retain(|(_, of)| of.sooner > of.later);
        let _ = writeln!(text, "### Build {n}: {changes}\n");
        text += &if better.is_empty() {
            "None.\n\n".to_owned()
        } else {
            against_told(BY_WEIGHTS, &better)
        };
    }
    text
}

/// Which way each choice of launches took once all were timed.
fn ways_told(operations: &[Timed]) -> String {
    let mut taken: BTreeMap<(String, String), BTreeMap<String, usize>> = BTreeMap::new();
    for timed in operations {
        for choice in timed.by(Build::Own).map_or(&[][..], |took| &took.ways) {
            let text = |of: &Map<String, Value>, name: &str| {
                let value = of.get(name).cloned().unwrap_or_default();
                value
                    .as_str()
                    .map_or_else(|| value.to_string(), ToOwned::to_owned)
            };
            let (_, weights) = timed.kind();
            let of = taken.entry((text(choice, "choice"), weights)).or_default();
            *of.entry(text(choice, "takes")).or_default() += 1;
        }
    }
    if taken.is_empty() {
        return String::new();
    }
    let rows = taken.iter().map(|((choice, weights), ways)| {
        let ways: Vec<_> = ways
            .iter()
            .map(|(way, times)| format!("`{way}` {times}"))
            .collect();
        vec![format!("`{choice}`"), weights.clone(), ways.join(", ")]
    });
    "## The ways that yas picked\n\nIn how many shapes and counts of tokens each way was the soonest, by yas's own \
     kernels.\n\n"
        .to_owned()
        + &table(&["choice", "weights", "ways"], 3, &rows.collect::<Vec<_>>())
        + &other_ways_told(operations)
}

/// Each way that `build` did not pick against the one that it did, by the choice and the way.
fn other_ways(
    operations: &[Timed],
    build: Build,
    strays: &Strays,
) -> BTreeMap<(String, String), Against> {
    let mut all: BTreeMap<_, Against> = BTreeMap::new();
    for took in operations.iter().filter_map(|timed| timed.by(build)) {
        let (taken, others): (Vec<_>, Vec<_>) =
            took.each_way.iter().partition(|in_way| in_way.taken);
        for other in others {
            let Some(taken) = taken.iter().find(|taken| taken.of == other.of) else {
                continue;
            };
            let choice = (other.of.get("choice")).and_then(Value::as_str);
            let names = [choice.unwrap_or_default(), &other.way].map(|name| format!("`{name}`"));
            let against = all.entry(names.into()).or_default();
            against.add(&other.milliseconds, &taken.milliseconds, strays);
        }
    }
    all
}

/// The tables of [`other_ways`].
fn other_ways_told(operations: &[Timed]) -> String {
    let (strays, mut text) = (Strays::of(operations), String::new());
    for (build, name) in [(Build::Own, "own"), (Build::Shared, "shared")] {
        let all: Vec<_> = other_ways(operations, build, &strays).into_iter().collect();
        if !all.is_empty() {
            let _ = writeln!(
                text,
                "### The other ways against those picked, by the {name} kernels\n\nThe operation's time with one choice \
                 of its launches held in another way, against its time as yas runs it. In a case that is *sooner* yas \
                 may have picked wrongly.\n"
            );
            text += &against_told(["choice", "way"], &all);
        }
    }
    text
}

fn basics_told(speeds: &[Speed]) -> String {
    if speeds.is_empty() {
        return String::new();
    }
    let rows = speeds.iter().map(|speed| {
        let range = bounds(&speed.each).map_or_else(String::new, |[least, most]| {
            format!("{} to {}", short(least), short(most))
        });
        vec![
            speed.of.clone(),
            speed.by.clone(),
            speed.with.map_or_else(String::new, |with| with.to_string()),
            speed.unit.clone(),
            or_none(median(&speed.each)),
            range,
        ]
    });
    "## The card's basic speeds\n\nMeasured by kernels that do nothing else. *With* is the bytes, or the blocks of a \
     cluster, that a speed was measured with.\n\n"
        .to_owned()
        + &table(&["speed", "by", "with", "unit", "median", "least to most"], 4, &rows.collect::<Vec<_>>())
}

fn tests_told(tests: Option<&[Tested]>) -> String {
    let Some(tests) = tests else {
        return String::new();
    };
    let of = |outcome| tests.iter().filter(move |test| test.outcome == outcome);
    let mut text = format!(
        "## Tests of single kernels\n\n{} passed, {} failed, {} ended the test program or hung, {} are not in it.\n\n",
        of(Outcome::Passed).count(),
        of(Outcome::Failed).count(),
        of(Outcome::Broke).count(),
        of(Outcome::Missing).count(),
    );
    for test in of(Outcome::Failed).chain(of(Outcome::Broke)) {
        let _ = writeln!(text, "`{}`:\n\n```\n{}\n```\n", test.name, test.printed);
    }
    text
}

fn about_card(card: &Card) -> String {
    let mut rows = vec![vec!["yas".to_owned(), card.yas.clone()]];
    for facts in [&card.gpu, &card.connected, &card.machine] {
        let plain = facts
            .iter()
            .filter(|(_, value)| !value.is_array() && !value.is_object() && !value.is_null());
        rows.extend(plain.map(|(name, value)| {
            let value = value
                .as_str()
                .map_or_else(|| value.to_string(), ToOwned::to_owned);
            vec![name.replace('_', " "), value]
        }));
    }
    "## The card and the machine\n\n".to_owned() + &table(&["", ""], 2, &rows)
}

/// What the numbers say in short, each with what it was compared with.
fn findings(
    card: &Card,
    models: &[Runs],
    tests: Option<&[Tested]>,
    operations: &[Timed],
) -> String {
    let mut all = Vec::new();
    for (n, runs) in (1..).zip(models) {
        for what in ["prefill", "decode"] {
            let speeds = runs
                .speeds()
                .into_iter()
                .filter(|(measure, ..)| measure.name.starts_with(what));
            let speeds: Vec<_> = speeds
                .filter(|(_, shared, own)| !shared.is_empty() && !own.is_empty())
                .collect();
            if speeds.is_empty() {
                continue;
            }
            let faster = speeds
                .iter()
                .filter(|(_, shared, own)| above(own, shared))
                .count();
            let slower = speeds
                .iter()
                .filter(|(_, shared, own)| above(shared, own))
                .count();
            let changes: Vec<f64> = (speeds.iter())
                .filter_map(|(_, shared, own)| Some(median(own)? / median(shared)? - 1.0))
                .collect();
            let [least, most] = bounds(&changes).unwrap_or_default();
            all.push(format!(
                "Model {n}, {what}: yas's own kernels were faster than the shared ones in {faster} of {} cases and \
                 slower in {slower}; the speeds changed by {} to {}.",
                speeds.len(),
                percent(Some(least)),
                percent(Some(most)),
            ));
        }
        let newer = runs.own.as_ref().map(Profiled::newer_ways);
        let [had, take] = newer.map_or([0; 2], |ways| sums(ways.values()));
        if had > 0 {
            all.push(format!(
                "Model {n}: launches take a way that yas has for newer cards alone in {take} of the {had} choices that \
                 have one; the model's speeds say nothing of the others."
            ));
        }
        let answers = runs.answers();
        if !answers.is_empty() {
            let same = answers.iter().filter(|(.., apart)| apart.is_none()).count();
            all.push(format!(
                "Model {n}: {same} of {} answers are the same token for token by both kernels.",
                answers.len()
            ));
        }
    }
    if let Some(tests) = tests {
        let passed = tests
            .iter()
            .filter(|test| test.outcome == Outcome::Passed)
            .count();
        let ran = tests
            .iter()
            .filter(|test| test.outcome != Outcome::Missing)
            .count();
        all.push(format!("{passed} of {ran} tests of single kernels passed."));
    }
    let strays = Strays::of(operations);
    let cases = |build, reference| {
        let all = against(operations, build, reference, &strays);
        let all = all.iter().map(|(_, of)| [of.sooner, of.cases, of.later]);
        all.fold([0; 3], |sums, of| [0, 1, 2].map(|at| sums[at] + of[at]))
    };
    let [sooner, of, later] = cases(Build::Own, Build::Shared);
    if of > 0 {
        let mut told = format!(
            "By themselves, yas's own kernels were sooner than the shared ones in {sooner} of {of} operations and \
             later in {later}, by more than equal builds differ."
        );
        let [sooner, of, later] = cases(Build::OwnAgain, Build::Own);
        if of > 0 {
            let _ = write!(
                told,
                " Chance alone gives {sooner} sooner and {later} later of {of}: that many had yas's own build timed \
                 against itself."
            );
        }
        all.push(told);
    }
    let wrong = wrong(operations).len();
    if wrong > 0 {
        all.push(format!(
            "{wrong} operations failed or gave other results; their times count for nothing."
        ));
    }
    let architecture = card.architecture();
    if ["Turing", "Ampere"].contains(&architecture) {
        all.push(format!(
            "yas has no kernels for {architecture} cards alone, so there are none to compare."
        ));
    }
    if all.is_empty() {
        return "Nothing that compares kernels is measured yet.\n\n".to_owned();
    }
    let lines = all.iter().map(|finding| format!("- {finding}\n"));
    lines.collect::<String>() + "\n"
}

/// What is not measured: parts that failed or are still to come, and what no run measures.
fn open(folder: &Folder, card: &Card, parts: &[Part]) -> Told {
    let mut text = "## Not measured\n\n".to_owned();
    let models: BTreeSet<usize> = parts.iter().filter_map(|part| part.work.model()).collect();
    let gave_up = models.into_iter();
    let gave_up: Vec<usize> = gave_up
        .filter(|&model| folder.gave_up(model, parts))
        .collect();
    for model in &gave_up {
        let n = model + 1;
        let _ = writeln!(
            text,
            "- model {n}: it could not be loaded, so its other parts were left out"
        );
    }
    for part in parts {
        let left_out = (part.work.model()).is_some_and(|model| gave_up.contains(&model));
        if let Some(why) = folder.failure(part)? {
            let _ = writeln!(text, "- {} failed: {}", part.about, why.replace('\n', " "));
        } else if !left_out && !folder.path(&part.file).exists() {
            let _ = writeln!(text, "- {}: not run yet", part.about);
        }
    }
    if !parts.iter().any(|part| part.work.model().is_some()) {
        text += "- a whole model, and with it every setting of yas's code: none was given\n";
    }
    let on_blackwell = (NEVER_ON_BLACKWELL.iter()).filter(|_| card.architecture() == "Blackwell");
    text.extend((NEVER.iter().chain(on_blackwell)).map(|what| format!("- {what}\n")));
    if let Some(LeftOut { about, commands }) = left_out(parts, card) {
        let _ = write!(text, "\n{about}\n\n```sh\n{commands}```\n");
    }
    Ok(text)
}

/// The median milliseconds of every operation by every build, for a spreadsheet.
pub fn csv(folder: &Folder) -> Told {
    let builds = [
        (Build::Shared, "shared"),
        (Build::Own, "own"),
        (Build::OwnAgain, "own_again"),
        (Build::OwnInFp8, "own_in_fp8"),
        (Build::Resized(1), "sizes_1"),
        (Build::Resized(2), "sizes_2"),
        (Build::Resized(3), "sizes_3"),
    ];
    let names = builds.map(|(_, name)| format!("{name}_ms")).join(",");
    let mut text = format!("operation,weights,sizes,{names}\n");
    for timed in lines::<Timed>(folder, "operations.jsonl")? {
        let (operation, weights) = timed.kind();
        let _ = write!(text, "{operation},{weights},\"{}\"", timed.sizes());
        for (build, _) in builds {
            let ms = timed.by(build).and_then(|took| median(&took.milliseconds));
            let _ = write!(
                text,
                ",{}",
                ms.map_or_else(String::new, |ms| format!("{ms:.6}"))
            );
        }
        text.push('\n');
    }
    Ok(text)
}
