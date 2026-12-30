//! Answers recorded from a model that ran: what each token picked and what was drafted after it, for the
//! simulator to play back instead of drawing its own.

#[cfg(test)]
mod tests;

use crate::model::{LayerType, Model};
use crate::units::{Belief, Cycle, ExpertId, ExpertIndex, Layer, Seconds, Tokens};
use thiserror::Error;

/// The tokens of some answers and the steps that ran them.
#[derive(Clone, Debug, PartialEq)]
pub struct Recording {
    /// The layers of each token.
    layers: usize,
    tokens: Vec<Token>,
    steps: Vec<Step>,
}

/// A token of an answer.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Token {
    /// The step whose pass read it, and which of the pass's tokens it was.
    step: usize,
    row: usize,
    thinking: bool,
}

/// A step: what was drafted after a token, and the pass of it and the drafts read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Step {
    /// The drafts made, in order.
    pub drafts: Vec<Draft>,
    /// The runs of the drafter's layers, in order.
    pub runs: Vec<Run>,
    /// What it took, where it might have drafted.
    pub took: Option<Took>,
    /// The picks of each token's layers, token by token.
    picks: Vec<Vec<ExpertIndex>>,
}

/// A draft made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draft {
    /// The chance the drafter gave it.
    pub belief: Belief,
    /// Whether it and all before it are how the answer went on.
    pub hit: bool,
}

/// A run of a drafter's layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub layer: Layer,
    pub tokens: Tokens,
    /// The experts picked, and by how many of its tokens.
    pub picks: Vec<(ExpertIndex, Tokens)>,
}

/// The time of a step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Took {
    /// From its first token to the logits of all it read.
    pub all: Seconds,
    /// What making the drafts after the first took of it.
    pub further: Seconds,
}

/// What makes a recording unusable.
#[derive(Debug, Error, PartialEq)]
pub enum RecordingError {
    #[error("no answer's tokens are in it")]
    Empty,
    #[error("line {0} tells nothing known, or tells it out of place")]
    Line(usize),
    #[error("{0} is no expert of the model")]
    Unknown(ExpertId),
    #[error("no pass read token {}", .0.0)]
    Unread(Cycle),
    #[error("token {} picks {got} experts in layer {}, which is not what the model picks", .token.0, .layer.0)]
    Picks {
        token: Cycle,
        layer: Layer,
        got: usize,
    },
    #[error("the drafter picks {got} experts for {} tokens in layer {}, fewer than in other runs", .tokens.0, .layer.0)]
    Drafter {
        layer: Layer,
        tokens: Tokens,
        got: u32,
    },
}

/// What a line of a recording tells.
enum Line {
    /// An answer starts or is done.
    Answer,
    /// The answer goes on with a token.
    Token {
        id: u32,
        thinking: bool,
    },
    /// Drafting starts.
    Draft,
    /// Drafting is done.
    Drafted,
    /// A token was drafted, with a chance in millionths.
    Guess {
        id: u32,
        millionths: u32,
    },
    /// A pass of so many tokens starts.
    Pass(u32),
    /// The picks of a run of a layer over so many tokens follow.
    Layer(Layer, Tokens),
    /// So many tokens of the run picked an expert, of the first 64 those whose bits are set.
    Pick {
        expert: ExpertId,
        tokens: Tokens,
        first: u64,
    },
    Took(Took),
}

impl Line {
    fn of(line: &str) -> Option<Self> {
        let words: Vec<&str> = line.split_whitespace().collect();
        let number = |word: &str| word.parse::<u32>().ok();
        let nanos = |word: &str| Some(Seconds(word.parse::<u64>().ok()? as f64 / 1e9));
        Some(match words[..] {
            ["answer", prompt] => number(prompt).map(|_| Self::Answer)?,
            ["done"] => Self::Answer,
            ["token", id, thinking] => Self::Token {
                id: number(id)?,
                thinking: number(thinking)? == 1,
            },
            ["draft"] => Self::Draft,
            ["drafted"] => Self::Drafted,
            ["guess", id, millionths] => Self::Guess {
                id: number(id)?,
                millionths: number(millionths)?,
            },
            ["pass", tokens, position] => number(position).and(number(tokens)).map(Self::Pass)?,
            ["layer", layer, tokens] => Self::Layer(Layer(number(layer)?), Tokens(number(tokens)?)),
            ["step", all, further] => Self::Took(Took {
                all: nanos(all)?,
                further: nanos(further)?,
            }),
            [layer, expert, tokens, first] => Self::Pick {
                expert: ExpertId::new(number(layer)?, number(expert)?),
                tokens: Tokens(number(tokens)?),
                first: first.parse().ok()?,
            },
            _ => return None,
        })
    }
}

/// Whose picks are told.
#[derive(Clone, Copy, PartialEq)]
enum Telling {
    /// A prompt's, or nobody's.
    Aside,
    Drafter,
    Step,
}

/// A recording as far as its lines are read.
struct Reader {
    recording: Recording,
    telling: Telling,
    /// The answers so far.
    answers: usize,
    /// Each token's id and answer.
    ids: Vec<(u32, usize)>,
    /// The token that begins each step.
    begins: Vec<usize>,
    /// The ids of each step's drafts.
    drafted: Vec<Vec<u32>>,
    /// Whether the latest token may still begin a step.
    open: bool,
}

impl Reader {
    /// Has the latest token begin a step.
    fn begin(&mut self) {
        let (token, step) = (self.ids.len() - 1, self.recording.steps.len());
        self.recording.steps.push(Step::default());
        self.drafted.push(Vec::new());
        self.begins.push(token);
        let token = &mut self.recording.tokens[token];
        (token.step, token.row) = (step, 0);
        self.open = false;
    }

    /// Takes in `line`, or gives nothing where it is out of place.
    fn read(&mut self, line: &Line) -> Option<()> {
        let layers = self.recording.layers;
        match *line {
            Line::Answer => {
                self.answers += 1;
                (self.telling, self.open) = (Telling::Aside, false);
            }
            Line::Token { id, thinking } => {
                // It is a draft read by the step before, unless a step begins with it.
                let (step, row) = (self.recording.tokens.last())
                    .map_or((0, 0), |before| (before.step, before.row + 1));
                self.recording.tokens.push(Token {
                    step,
                    row,
                    thinking,
                });
                self.ids.push((id, self.answers));
                (self.telling, self.open) = (Telling::Aside, true);
            }
            Line::Draft => {
                self.open.then(|| self.begin())?;
                self.telling = Telling::Drafter;
            }
            Line::Drafted => self.telling = Telling::Aside,
            Line::Guess { id, millionths } => {
                self.drafted.last_mut()?.push(id);
                self.recording.steps.last_mut()?.drafts.push(Draft {
                    belief: Belief(f64::from(millionths) / 1e6),
                    hit: false,
                });
            }
            Line::Pass(tokens) => {
                if self.open {
                    self.begin();
                }
                let last = self.recording.steps.last_mut();
                let begun = self.begins.last().map(|token| token + 1) == Some(self.ids.len());
                match last.filter(|step| begun && step.picks.is_empty()) {
                    Some(step) => {
                        step.picks.resize(tokens as usize * layers, Vec::new());
                        self.telling = Telling::Step;
                    }
                    None => self.telling = Telling::Aside,
                }
            }
            Line::Layer(layer, tokens) => {
                if self.telling == Telling::Drafter {
                    self.recording.steps.last_mut()?.runs.push(Run {
                        layer,
                        tokens,
                        picks: Vec::new(),
                    });
                }
            }
            Line::Pick {
                expert,
                tokens,
                first,
            } => match self.telling {
                Telling::Aside => {}
                Telling::Drafter => {
                    let run = self.recording.steps.last_mut()?.runs.last_mut()?;
                    run.picks.push((expert.index, tokens));
                }
                Telling::Step => {
                    // TODO: tell the runs of a layer that a cycle repeats apart, whose picks all name the first.
                    let picks = &mut self.recording.steps.last_mut()?.picks;
                    let of_layer = picks[expert.layer.0 as usize..].iter_mut().step_by(layers);
                    for (_, picks) in (0..u64::BITS)
                        .zip(of_layer)
                        .filter(|(token, _)| first >> token & 1 == 1)
                    {
                        picks.push(expert.index);
                    }
                }
            },
            Line::Took(took) => self.recording.steps.last_mut()?.took = Some(took),
        }
        Some(())
    }

    /// The recording, whose drafts hit as far as the answer went on with them.
    fn finish(mut self) -> Recording {
        for ((step, token), drafted) in
            (self.recording.steps.iter_mut().zip(&self.begins)).zip(&self.drafted)
        {
            let answer = self.ids[*token].1;
            let after = self.ids[token + 1..].iter();
            let after = after.take_while(|(_, of)| *of == answer);
            let hits = after
                .zip(drafted)
                .take_while(|((id, _), draft)| id == *draft);
            for draft in step.drafts.iter_mut().take(hits.count()) {
                draft.hit = true;
            }
        }
        self.recording
    }
}

impl Recording {
    /// Reads what `tools/trace/picks.bt` wrote of answers by `model`, from the first answer on. The
    /// passes that read prompts are left out.
    pub fn parse(text: &str, model: &Model) -> Result<Self, RecordingError> {
        let mut reader = Reader {
            recording: Self {
                layers: model.layers.0 as usize,
                tokens: Vec::new(),
                steps: Vec::new(),
            },
            telling: Telling::Aside,
            answers: 0,
            ids: Vec::new(),
            begins: Vec::new(),
            drafted: Vec::new(),
            open: false,
        };
        let lines = (1..).zip(text.lines());
        let lines = lines.filter(|(_, line)| !line.is_empty());
        for (number, line) in lines.skip_while(|(_, line)| !line.starts_with("answer ")) {
            let line = Line::of(line).ok_or(RecordingError::Line(number))?;
            if let Line::Pick { expert, .. } = line
                && !model.has(expert)
            {
                return Err(RecordingError::Unknown(expert));
            }
            reader.read(&line).ok_or(RecordingError::Line(number))?;
        }
        let recording = reader.finish();
        recording.check(model)?;
        Ok(recording)
    }

    /// Whether it tells the picks of `layer`: a layer whose experts all lie on its card may tell none.
    pub fn tells(&self, layer: Layer) -> bool {
        let mut picks = (self.steps.iter()).flat_map(|step| self.picks_of(step, layer));
        picks.any(|picks| !picks.is_empty())
    }

    /// Fails unless every token was read, picked as many experts as `model` does in each layer that tells
    /// them, and every token of a drafter's layer as many as the others of that layer.
    fn check(&self, model: &Model) -> Result<(), RecordingError> {
        if self.tokens.is_empty() {
            return Err(RecordingError::Empty);
        }
        let layers = model.layers.each();
        let once =
            |layer: &Layer| model.layer_type(*layer) != LayerType::Looped && self.tells(*layer);
        let told: Vec<Layer> = layers.filter(once).collect();
        for (cycle, token) in (0..).map(Cycle).zip(&self.tokens) {
            let read = self.steps.get(token.step);
            if read.is_none_or(|step| token.row >= step.read(self.layers)) {
                return Err(RecordingError::Unread(cycle));
            }
            for &layer in &told {
                let got = self.picks(cycle, layer).len();
                if got != model.own(layer).picks.0 as usize {
                    let token = cycle;
                    return Err(RecordingError::Picks { token, layer, got });
                }
            }
        }
        let mut most = vec![0; self.layers];
        let runs = || self.steps.iter().flat_map(|step| &step.runs);
        let got = |run: &Run| run.picks.iter().map(|(_, tokens)| tokens.0).sum::<u32>();
        for run in runs() {
            let most = &mut most[run.layer.0 as usize];
            *most = got(run).div_ceil(run.tokens.0.max(1)).max(*most);
        }
        for run in runs() {
            let got = got(run);
            if got != most[run.layer.0 as usize] * run.tokens.0 {
                let (layer, tokens) = (run.layer, run.tokens);
                return Err(RecordingError::Drafter { layer, tokens, got });
            }
        }
        Ok(())
    }

    /// How many tokens it has.
    pub fn tokens(&self) -> Tokens {
        Tokens(self.tokens.len() as u32)
    }

    /// The experts that the token of `cycle` picked in `layer`; none in a drafter's.
    pub fn picks(&self, cycle: Cycle, layer: Layer) -> &[ExpertIndex] {
        let Token { step, row, .. } = self.tokens[cycle.0 as usize];
        &self.steps[step].picks[row * self.layers + layer.0 as usize]
    }

    /// Whether the token of `cycle` is of an answer's reasoning.
    pub fn thinking(&self, cycle: Cycle) -> bool {
        self.tokens[cycle.0 as usize].thinking
    }

    /// The step that begins with the token of `cycle`, if one does.
    pub fn step(&self, cycle: Cycle) -> Option<&Step> {
        let Token { step, row, .. } = self.tokens[cycle.0 as usize];
        (row == 0).then(|| &self.steps[step])
    }

    /// How many drafts the pass of `step` read.
    pub fn read(&self, step: &Step) -> usize {
        step.read(self.layers) - 1
    }

    /// The experts that each token of `step`'s pass picked in `layer`, drafts that missed too.
    pub fn picks_of<'a>(
        &self,
        step: &'a Step,
        layer: Layer,
    ) -> impl Iterator<Item = &'a [ExpertIndex]> {
        let of_layer = step.picks[layer.0 as usize..].iter();
        of_layer.step_by(self.layers).map(Vec::as_slice)
    }
}

impl Step {
    /// The runs of the drafter's layers that making its first `drafts` drafts took: a layer that ran more than
    /// once ran once a draft.
    pub fn runs_for(&self, drafts: usize) -> impl Iterator<Item = &Run> {
        let ran = |at: usize| {
            let before = self.runs[..at].iter();
            before
                .filter(|run| run.layer == self.runs[at].layer)
                .count()
        };
        (0..self.runs.len())
            .filter(move |&at| ran(at) < drafts)
            .map(|at| &self.runs[at])
    }

    /// How many tokens its pass read, each of `layers` layers.
    fn read(&self, layers: usize) -> usize {
        self.picks.len() / layers
    }
}
