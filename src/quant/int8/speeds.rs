//! Prints how fast each form of the integer products is on this CPU, to judge a new one by.

use super::forms::{Form, Grouped, forms};
use super::{BLOCK, Q8Token};
use crate::instructions::Runnable;
use crate::quant::WeightType;
use crate::threads::crew;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::hint::black_box;
use std::time::{Duration, Instant};

const KINDS: [WeightType; 26] = [
    WeightType::IQ1_S,
    WeightType::IQ1_M,
    WeightType::IQ2_XXS,
    WeightType::IQ2_XS,
    WeightType::IQ2_S,
    WeightType::IQ3_XXS,
    WeightType::IQ3_S,
    WeightType::Q2_K,
    WeightType::Q3_K,
    WeightType::Q4_K,
    WeightType::Q5_K,
    WeightType::Q6_K,
    WeightType::Q8_0,
    WeightType::IQ4_XS,
    WeightType::IQ4_NL,
    WeightType::MXFP4,
    WeightType::NVFP4,
    WeightType::Q4_0,
    WeightType::Q4_1,
    WeightType::Q5_0,
    WeightType::Q5_1,
    WeightType::Q2_0,
    WeightType::S6_K,
    WeightType::S3_K,
    WeightType::S2_E8P,
    WeightType::T4_K,
];

const TOKENS: [usize; 5] = [1, 2, 4, 8, 16];

/// Values in a row, and the rows that a thread takes at once.
const COLS: usize = 16 * BLOCK;
const ROWS: usize = 32;

/// Bytes of the rows that stand for weights in RAM.
const LARGE: usize = 256 << 20;

/// Rows of a type, as many times [`ROWS`] as there are tasks for the threads.
struct Weights {
    row_bytes: usize,
    bytes: Vec<u8>,
    tasks: usize,
}

impl Weights {
    fn of(kind: WeightType, tasks: impl Fn(usize) -> usize) -> Self {
        let layout = kind.format().layout();
        let row_bytes = COLS / layout.block * layout.bytes;
        let tasks = tasks(ROWS * row_bytes);
        let mut rng = StdRng::seed_from_u64(0);
        let some: Vec<u8> = (0..ROWS * row_bytes).map(|_| rng.random()).collect();
        Self {
            row_bytes,
            bytes: some.repeat(tasks),
            tasks,
        }
    }

    /// Multiplies every row `passes` times with `tokens`, over all threads where there are several tasks.
    fn multiply(&self, form: Grouped, tokens: &[Q8Token], passes: usize) -> Duration {
        let task = |task: usize| {
            let rows = &self.bytes[task * ROWS * self.row_bytes..][..ROWS * self.row_bytes];
            let mut out = [0.0; TOKENS[TOKENS.len() - 1]];
            for _ in 0..passes {
                for row in rows.chunks_exact(self.row_bytes) {
                    form.multiply(row, tokens, black_box(&mut out[..tokens.len()]));
                }
            }
        };
        let started = Instant::now();
        if self.tasks == 1 {
            task(0);
        } else {
            crew().for_each((0..self.tasks).collect(), task);
        }
        started.elapsed()
    }

    /// Products of a weight with a token's value that each of `forms` does in a nanosecond, in turn and at best.
    fn speeds(&self, forms: &[Form], tokens: &[Q8Token]) -> Vec<f64> {
        const LEAST: Duration = Duration::from_millis(5);
        let mut passes = 1;
        // Rows in RAM are read once, as a second pass would find them in a cache.
        while self.bytes.len() < LARGE && self.multiply(forms[0].grouped, tokens, passes) < LEAST {
            passes *= 2;
        }
        let mut best = vec![Duration::MAX; forms.len()];
        for _ in 0..3 {
            for (best, form) in best.iter_mut().zip(forms) {
                *best = (*best).min(self.multiply(form.grouped, tokens, passes));
            }
        }
        let done = self.tasks * ROWS * COLS * passes * tokens.len();
        #[expect(clippy::cast_precision_loss, reason = "for a reader")]
        let speed = |took: Duration| done as f64 / took.as_secs_f64() / 1e9;
        best.into_iter().map(speed).collect()
    }
}

/// The forms that this CPU runs for rows of `kind` with `count` tokens.
fn all_forms(kind: WeightType, count: usize) -> Vec<Form> {
    let sets = Runnable::all().iter();
    sets.flat_map(|on| forms(*on, kind, count)).collect()
}

/// Products of weights with values of tokens, in billions a second, for each form that this CPU runs.
#[test]
#[ignore = "prints speeds, which count only on a machine that does nothing else"]
fn speeds() {
    let mut columns: Vec<String> = Vec::new();
    let most = TOKENS[TOKENS.len() - 1];
    for form in KINDS.into_iter().flat_map(|kind| all_forms(kind, most)) {
        let name = form.to_string();
        if !columns.contains(&name) {
            columns.push(name);
        }
    }
    let threads = crew().threads();
    let places: [(String, &dyn Fn(usize) -> usize); 3] = [
        ("one thread, weights in its cache".into(), &|_| 1),
        (
            format!("{threads} threads, weights in their caches"),
            &|_| threads,
        ),
        (format!("{threads} threads, weights in RAM"), &|bytes| {
            LARGE.div_ceil(bytes)
        }),
    ];
    for (place, tasks) in places {
        println!("\nBillions of products a second, {place}");
        println!("type    tokens  {}", columns.join("  "));
        for kind in KINDS {
            let weights = Weights::of(kind, tasks);
            for count in TOKENS {
                let forms = all_forms(kind, count);
                let mut rng = StdRng::seed_from_u64(1);
                let mut token = || {
                    let values: Vec<f32> = (0..COLS).map(|_| rng.random_range(-1.0..1.0)).collect();
                    Q8Token::of(kind, &values)
                };
                let tokens: Vec<_> = (0..count).map(|_| token()).collect();
                let speeds = weights.speeds(&forms, &tokens);
                let cells = columns.iter().map(|name| {
                    let at = forms.iter().position(|form| form.to_string() == *name);
                    let told = at.map_or("-".into(), |at| format!("{:.1}", speeds[at]));
                    format!("{told:>width$}", width = name.len())
                });
                let cells: Vec<_> = cells.collect();
                println!("{:<7} {count:>6}  {}", kind.to_string(), cells.join("  "));
            }
        }
    }
}
