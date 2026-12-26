//! Standard error as the server's console: the log, and below it the bars of a model's load.

use crate::gpu::Bytes;
use crate::progress::{Snapshot, Tally};
use indicatif::{MultiProgress, ProgressBar, ProgressFinish, ProgressStyle};
use std::io::{self, Write};
use std::iter;
use tracing_subscriber::fmt::MakeWriter;

/// The look of the top line, which names the load's step.
const STEP: &str = "{spinner} {msg} {elapsed}";
/// The look of a download's bar.
const DOWNLOAD: &str =
    "{msg}\n  {wide_bar} {decimal_bytes:>10} / {decimal_total_bytes} {decimal_bytes_per_sec} {eta}";
/// The look of a side's bar.
const SIDE: &str = "  {prefix:<6} {wide_bar} {bytes:>10} / {total_bytes}";

/// Standard error, which keeps the bars drawn on it below the lines written to it.
#[derive(Clone, Debug)]
pub struct Console(MultiProgress);

impl Console {
    /// Standard error, with bars drawn while it is a terminal.
    #[must_use]
    pub fn stderr() -> Self {
        Self(MultiProgress::new())
    }

    /// The bar of a download, which is taken down when dropped.
    #[must_use]
    pub fn download(&self) -> ProgressBar {
        let bar = ProgressBar::new(0).with_style(style(DOWNLOAD));
        self.0.add(bar.with_finish(ProgressFinish::AndClear))
    }

    /// Writes `lines` in a frame, whichever levels the log shows.
    pub fn frame<T: AsRef<str>>(&self, lines: &[T]) {
        // A write that fails finds standard error closed, with no one left to tell.
        let _ = { self }.write_all(framed(lines).as_bytes());
    }

    /// The bars of a model's load, which are taken down when dropped.
    #[must_use]
    pub fn load(&self) -> LoadBars {
        let step = ProgressBar::new_spinner().with_style(style(STEP));
        LoadBars {
            step: self.0.add(step.with_finish(ProgressFinish::AndClear)),
            memory: Side::new("memory"),
            gpus: Side::new("VRAM"),
            console: self.0.clone(),
        }
    }
}

impl Write for &Console {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        // A line goes out whole, with the bars drawn again below it.
        self.0.suspend(|| io::stderr().write_all(buf))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        io::stderr().flush()
    }
}

impl<'a> MakeWriter<'a> for Console {
    type Writer = &'a Console;

    fn make_writer(&'a self) -> Self::Writer {
        self
    }
}

/// A model's load as drawn: the step it is at, and the bytes placed in memory and on the GPUs.
#[derive(Debug)]
pub struct LoadBars {
    console: MultiProgress,
    step: ProgressBar,
    memory: Side,
    gpus: Side,
}

impl LoadBars {
    /// Draws the load as `snapshot` has it.
    pub fn show(&mut self, snapshot: &Snapshot) {
        self.step.set_message(snapshot.phase.words());
        self.step.tick();
        let (console, step) = (&self.console, &self.step);
        // Memory's bar sits right below the top line, whichever side's total shows first.
        self.memory
            .show(snapshot.memory, |bar| console.insert_after(step, bar));
        self.gpus.show(snapshot.on_gpus(), |bar| console.add(bar));
    }
}

/// Memory or the GPUs, with a bar once the load has bytes to place there.
#[derive(Debug)]
struct Side {
    name: &'static str,
    bar: Option<ProgressBar>,
}

impl Side {
    fn new(name: &'static str) -> Self {
        Self { name, bar: None }
    }

    /// Shows `tally` on the bar, which `add` puts on the console when it first has a total.
    fn show(&mut self, tally: Tally, add: impl FnOnce(ProgressBar) -> ProgressBar) {
        if tally.total.0 == 0 {
            return;
        }
        let bar = self.bar.get_or_insert_with(|| {
            let bar = ProgressBar::new(0)
                .with_style(style(SIDE))
                .with_prefix(self.name);
            add(bar.with_finish(ProgressFinish::AndClear))
        });
        bar.set_length(count(tally.total));
        bar.set_position(count(tally.done));
    }
}

/// `lines` in a frame as wide as the longest.
fn framed<T: AsRef<str>>(lines: &[T]) -> String {
    let widths = lines.iter().map(|line| line.as_ref().chars().count());
    let width = widths.max().unwrap_or(0);
    let edge = "─".repeat(width + 4);
    let rows = lines
        .iter()
        .map(|line| format!("│  {:width$}  │\n", line.as_ref()));
    iter::once(format!("┌{edge}┐\n"))
        .chain(rows)
        .chain([format!("└{edge}┘\n")])
        .collect()
}

/// The style a template draws.
fn style(template: &str) -> ProgressStyle {
    let style = ProgressStyle::with_template(template).expect("the console's templates are valid");
    style.progress_chars("█▌░")
}

/// `bytes` as a bar counts them.
fn count(bytes: Bytes) -> u64 {
    bytes.0 as u64
}

#[cfg(test)]
mod tests;
