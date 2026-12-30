//! What the engine counts and measures of its answers, and where its experts are, for the stats
//! page.

#[cfg(test)]
pub(crate) mod fixture;
pub mod glados;
pub(crate) mod scale;
#[cfg(test)]
mod tests;

use crate::drafting::DraftTook;
use crate::experts::places::Places;
use crate::experts::places::contents::OnCard;
use crate::experts::{Contents, ExpertId, Lanes, PickedIn, PlaceId, Planning};
use crate::generate::{Answered, Span};
use crate::gpu::{Bytes, Gpu, GpuError, Ordinal};
use crate::openai::FinishReason;
use crate::progress::ReadSpeed;
use crate::tokens::TokenCount;
use scale::Step;
use serde::{Deserialize, Serialize, Serializer};
use std::collections::VecDeque;
use std::fs;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How many of the latest answers the board keeps one by one.
const RECENT: usize = 120;

/// A number of answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct AnswerCount(pub u64);

/// A number of tokens over many answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct TokenTotal(pub u64);

/// A speed in tokens a second.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct TokensPerSecond(pub f64);

/// A speed in bytes a second.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct BytesPerSecond(pub f64);

impl BytesPerSecond {
    /// The speed of work that takes `seconds` a byte, where it takes any time.
    #[must_use]
    pub fn of(seconds: f64) -> Option<Self> {
        (seconds > 0.0).then(|| Self(seconds.recip()))
    }
}

/// How fast work went of late, and when it was last timed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Speed {
    pub bytes_per_second: BytesPerSecond,
    /// Told as the seconds gone by since.
    #[serde(rename = "age_seconds", serialize_with = "age")]
    pub timed: Instant,
}

impl Speed {
    /// That of work that takes `seconds` a byte, last `timed` then, where it takes any time.
    #[must_use]
    pub fn of(seconds: f64, timed: Instant) -> Option<Self> {
        let bytes_per_second = BytesPerSecond::of(seconds)?;
        Some(Self {
            bytes_per_second,
            timed,
        })
    }
}

/// Writes the seconds gone by since `timed`.
pub(crate) fn age<S: Serializer>(timed: &Instant, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_f64(timed.elapsed().as_secs_f64())
}

/// A time in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct Milliseconds(pub f64);

impl From<Duration> for Milliseconds {
    fn from(time: Duration) -> Self {
        Self(time.as_secs_f64() * 1e3)
    }
}

/// What work took of late, and when it was last timed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Took {
    pub milliseconds: Milliseconds,
    /// Told as the seconds gone by since.
    #[serde(rename = "age_seconds", serialize_with = "age")]
    pub timed: Instant,
}

/// The time a token takes, in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(transparent)]
pub struct MsPerToken(pub f64);

/// A length of time in whole seconds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Seconds(pub u64);

/// A time on the wall clock, in milliseconds since 1970: the form a browser's clock takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct UnixMillis(pub u64);

impl UnixMillis {
    /// The wall clock's time now.
    fn now() -> Self {
        let since = SystemTime::now().duration_since(UNIX_EPOCH);
        let millis = since.unwrap_or_default().as_millis();
        Self(u64::try_from(millis).unwrap_or(u64::MAX))
    }
}

/// Tokens the model fed over a stretch of time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stretch {
    pub tokens: TokenCount,
    pub time: Duration,
}

/// What the board takes of an answer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    /// The prompt's tokens.
    pub prompt: TokenCount,
    /// How many of them the model held before the answer.
    pub kept: TokenCount,
    /// The read of the others.
    pub read: Option<Stretch>,
    /// The tokens the model went on from after the prompt.
    pub decode: Option<Stretch>,
    /// Why the answer ended and the tokens it sampled; none for an answer cut short.
    pub finish: Option<(FinishReason, TokenCount)>,
    /// The drafts the model read ahead of the sampler, and those of them the sampler picked.
    pub drafted: TokenCount,
    pub drafts_kept: TokenCount,
    /// What sampling a token took, from its logits until the model went on, where there were a few.
    pub sampling: Option<Duration>,
    /// What making drafts took of late, where the model made a few.
    pub drafting: Option<DraftTook>,
}

impl From<&Answered> for Measured {
    fn from(answered: &Answered) -> Self {
        let stretch = |span: &Span| Stretch {
            tokens: span.tokens,
            time: span.time(),
        };
        Self {
            prompt: answered.prompt,
            kept: answered.pace.kept,
            read: answered.pace.prefill.as_ref().map(stretch),
            decode: answered.pace.decode.as_ref().map(stretch),
            finish: answered.finish,
            drafted: answered.drafted,
            drafts_kept: answered.drafts_kept,
            sampling: (answered.pace.sampling.typical()).map(Duration::from_secs_f64),
            drafting: answered.drafting,
        }
    }
}

/// How fast prompts were read and answers decoded; a stretch without tokens or time has none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct Speeds {
    #[serde(rename = "prompt_tokens_per_second")]
    prompt: Option<TokensPerSecond>,
    #[serde(rename = "decode_ms_per_token")]
    pace: Option<MsPerToken>,
    #[serde(rename = "decode_tokens_per_second")]
    decode: Option<TokensPerSecond>,
}

impl Speeds {
    /// The speeds of `read` tokens read in `reading` and `decoded` tokens decoded in `decoding`.
    fn of(read: u64, reading: Duration, decoded: u64, decoding: Duration) -> Self {
        let token = seconds_per_token(decoded, decoding);
        Self {
            prompt: seconds_per_token(read, reading).map(|token| TokensPerSecond(token.recip())),
            pace: token.map(|token| MsPerToken(token * 1e3)),
            decode: token.map(|token| TokensPerSecond(token.recip())),
        }
    }
}

/// The seconds a token took when `tokens` took `time`; none without tokens or time.
#[expect(
    clippy::cast_precision_loss,
    reason = "token totals stay far below 2^53"
)]
fn seconds_per_token(tokens: u64, time: Duration) -> Option<f64> {
    (tokens > 0 && !time.is_zero()).then_some(time.as_secs_f64() / tokens as f64)
}

/// One of the latest answers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Sample {
    /// When the answer ended.
    #[serde(rename = "ended_unix_ms")]
    ended: UnixMillis,
    prompt: TokenCount,
    kept: TokenCount,
    read: TokenCount,
    /// The tokens the answer sampled, or of one cut short those the model went on from.
    answer: TokenCount,
    decoded: TokenCount,
    /// The drafts the model read ahead of the sampler, and those of them the sampler picked.
    drafted: TokenCount,
    drafts_kept: TokenCount,
    #[serde(flatten)]
    speeds: Speeds,
    /// Why the answer ended; none for one cut short.
    finish: Option<FinishReason>,
}

/// The jobs the engine's queue met, and what became of those it took.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Answers {
    /// The jobs the queue took.
    asked: AnswerCount,
    /// The answers that came to their finish.
    finished: AnswerCount,
    /// The answers cut short.
    cut: AnswerCount,
    /// The jobs the full queue turned away.
    turned_away: AnswerCount,
    /// The jobs taken whose answers have yet to end.
    in_flight: AnswerCount,
}

/// The tokens of all answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Tokens {
    prompt: TokenTotal,
    /// The prompts' tokens the model held before their answers.
    kept: TokenTotal,
    /// The prompts' tokens the model read.
    read: TokenTotal,
    /// The tokens the answers sampled.
    answer: TokenTotal,
    /// The tokens the model went on from.
    decoded: TokenTotal,
    /// The drafts the model read ahead of the sampler, and those of them the sampler picked.
    drafted: TokenTotal,
    drafts_kept: TokenTotal,
}

/// A GPU's memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GpuMemory {
    /// The number CUDA gives the GPU.
    pub ordinal: Ordinal,
    pub name: String,
    #[serde(rename = "used_bytes")]
    pub used: Bytes,
    #[serde(rename = "total_bytes")]
    pub total: Bytes,
}

impl GpuMemory {
    /// The memory of `gpu` as it stands.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when CUDA cannot tell.
    pub fn of(gpu: &Gpu) -> Result<Self, GpuError> {
        let memory = gpu.memory()?;
        Ok(Self {
            ordinal: gpu.ordinal(),
            name: gpu.name()?,
            used: Bytes(memory.total.0.saturating_sub(memory.free.0)),
            total: memory.total,
        })
    }
}

/// A number of conversations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ConversationCount(pub usize);

/// What the conversations kept between answers hold of memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Conversations {
    /// Those that rest on the GPU, and the GPU memory they hold.
    pub on_gpu: ConversationCount,
    #[serde(rename = "gpu_bytes")]
    pub gpu: Bytes,
    /// Those saved to host memory, and the host memory they and the copies of those on the GPU take.
    pub saved: ConversationCount,
    #[serde(rename = "host_bytes")]
    pub host: Bytes,
    /// The most host memory they may take as things stand.
    #[serde(rename = "host_room_bytes")]
    pub room: Bytes,
}

/// The host's memory: what the process holds of all there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct HostMemory {
    #[serde(rename = "resident_bytes")]
    resident: Bytes,
    #[serde(rename = "total_bytes")]
    total: Bytes,
}

/// The host's memory, where the system tells it.
fn host() -> Option<HostMemory> {
    let resident = field(&fs::read_to_string("/proc/self/status").ok()?, "VmRSS")?;
    let total = field(&fs::read_to_string("/proc/meminfo").ok()?, "MemTotal")?;
    Some(HostMemory { resident, total })
}

/// The amount in the line `name` of `text`, which `/proc` writes as `name:` and a count of kB.
pub(crate) fn field(text: &str, name: &str) -> Option<Bytes> {
    let mut lines = text.lines();
    let amount = lines.find_map(|line| line.strip_prefix(name)?.strip_prefix(':'))?;
    let kib: usize = amount.trim().strip_suffix("kB")?.trim_end().parse().ok()?;
    kib.checked_mul(1 << 10).map(Bytes)
}

/// A number of experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct ExpertCount(pub usize);

/// A share in parts of a million.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(transparent)]
pub struct PartsPerMillion(pub u32);

impl PartsPerMillion {
    /// The nearest to `share`, which goes from 0 to 1.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a share from 0 to 1 gives a part from 0 to a million"
    )]
    fn of(share: f64) -> Self {
        Self((share.clamp(0.0, 1.0) * 1e6).round() as u32)
    }
}

/// How often the engine has told the board of its experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct Telling(pub u64);

/// What an expert's heat is taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Heat {
    /// The profile that places the experts.
    Profile,
    /// The picks since the model was loaded.
    Session,
    /// The picks of steps since then, a token and its drafts at a time, as decoding takes.
    Steps,
    /// The picks of longer passes since then, as reading prompts takes.
    Passes,
}

/// Where the model's experts are and how hot each is, as the engine tells it.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// The CUDA ordinals of the cards, the places in front of the host's memory and disk.
    cards: Vec<Ordinal>,
    /// The fastest place that holds each of a layer's experts.
    places: Vec<Vec<PlaceId>>,
    /// What each place holds, the disk as the last.
    contents: Vec<Contents>,
    /// Whether each of a layer's experts lies there in memory lent to a card.
    lent: Vec<Vec<bool>>,
    /// Each layer's experts' shares of its picks by the profile that places them, with one.
    profile: Option<Vec<Vec<f64>>>,
    /// Each layer's experts' shares of its picks since the model was loaded.
    session: Vec<Vec<f64>>,
    /// The same of its picks in steps alone, and in longer passes alone.
    steps: Vec<Vec<f64>>,
    passes: Vec<Vec<f64>>,
}

/// What a place experts lie in is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Kind {
    /// A GPU.
    Card,
    /// The host's memory, whose experts its CPU runs.
    Memory,
    /// The model's files, whose experts are read in when a token picks them.
    Disk,
}

/// A place, and the experts of all layers that no faster one holds.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Section {
    kind: Kind,
    name: String,
    experts: ExpertCount,
    /// The experts there that a faster place holds too.
    copies: ExpertCount,
    /// The bytes of its experts and copies.
    bytes: Bytes,
    /// The share of a layer's picks that its experts take, over the layers with picks.
    #[serde(rename = "share_ppm")]
    share: PartsPerMillion,
    /// Of a card, what lies in its slots and in memory lent to it.
    #[serde(flatten)]
    card: Option<OnCard>,
}

/// A layer's experts in one place, hottest first.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Row {
    experts: Vec<ExpertId>,
    /// Each expert's share of the layer's picks.
    #[serde(rename = "shares_ppm")]
    shares: Vec<PartsPerMillion>,
    /// Each expert's step of the scale.
    steps: Vec<Step>,
    /// Their share together.
    #[serde(rename = "share_ppm")]
    share: PartsPerMillion,
    /// Those of them in memory lent to a card.
    lent: Vec<ExpertId>,
}

/// The model's experts by layer and by the fastest place that holds them, as the page draws them.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Experts {
    /// The telling they are of.
    version: Telling,
    /// What their heat is taken from.
    heat: Heat,
    /// What it can be taken from.
    heats: Vec<Heat>,
    /// What each step of the heat's scale stands for, the coldest first.
    scale: [&'static str; scale::NAMES.len()],
    /// The places, in their order.
    places: Vec<Section>,
    /// Each layer's experts in each place.
    layers: Vec<Vec<Row>>,
}

impl Placement {
    /// The placement of the experts of `all` networks, which lie in `places`.
    #[must_use]
    pub fn of(all: &Places, places: Vec<Vec<PlaceId>>) -> Self {
        Self {
            cards: all.cards(),
            places,
            contents: all.contents(),
            lent: all.lent(),
            profile: all.shares(),
            session: all.picked(),
            steps: all.picked_in(PickedIn::Steps),
            passes: all.picked_in(PickedIn::Passes),
        }
    }

    /// Its experts as told at `version`, each layer's in each place hottest first by `heat`: by the
    /// profile unless the session, its steps or its passes are asked for or no profile places them.
    fn experts(&self, version: Telling, heat: Option<Heat>) -> Experts {
        let (heat, shares) = match (heat, &self.profile) {
            (Some(Heat::Steps), _) => (Heat::Steps, &self.steps),
            (Some(Heat::Passes), _) => (Heat::Passes, &self.passes),
            (Some(Heat::Session), _) | (_, None) => (Heat::Session, &self.session),
            (_, Some(profile)) => (Heat::Profile, profile),
        };
        let places = self.cards.len() + 2;
        let mut counts = vec![0; places];
        let mut sums = vec![0.0; places];
        // The layers with picks, whose experts' shares sum to one.
        let mut picked = 0.0;
        let mut layer =
            |((lie, lent), shares): ((&Vec<PlaceId>, &Vec<bool>), &Vec<f64>)| -> Vec<Row> {
                let mut held: Vec<Vec<(ExpertId, f64)>> = vec![Vec::new(); places];
                for (id, (place, share)) in lie.iter().zip(shares).enumerate() {
                    held[place.0].push((ExpertId(id), *share));
                }
                if shares.iter().any(|share| *share > 0.0) {
                    picked += 1.0;
                }
                let row = |(place, mut held): (usize, Vec<(ExpertId, f64)>)| {
                    held.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    let share: f64 = held.iter().map(|(_, share)| share).sum();
                    counts[place] += held.len();
                    sums[place] += share;
                    Row {
                        experts: held.iter().map(|(id, _)| *id).collect(),
                        shares: (held.iter())
                            .map(|(_, share)| PartsPerMillion::of(*share))
                            .collect(),
                        steps: (held.iter())
                            .map(|(_, share)| Step::of(*share, shares.len()))
                            .collect(),
                        share: PartsPerMillion::of(share),
                        lent: (held.iter())
                            .filter_map(|(id, _)| lent[id.0].then_some(*id))
                            .collect(),
                    }
                };
                held.into_iter().enumerate().map(row).collect()
            };
        let lies = self.places.iter().zip(&self.lent);
        let layers = lies.zip(shares).map(&mut layer).collect();
        let cards = (self.cards.iter()).map(|gpu| (Kind::Card, format!("GPU {gpu}")));
        let named = cards.chain([
            (Kind::Memory, "Host".to_owned()),
            (Kind::Disk, "Disk".to_owned()),
        ]);
        let told =
            |((((kind, name), held), experts), sum): (((_, &Contents), usize), f64)| Section {
                kind,
                name,
                experts: ExpertCount(experts),
                copies: held.copies,
                bytes: held.bytes,
                share: PartsPerMillion::of(if picked > 0.0 { sum / picked } else { 0.0 }),
                card: held.card,
            };
        Experts {
            version,
            heat,
            heats: (self.profile.iter().map(|_| Heat::Profile))
                .chain([Heat::Session, Heat::Steps, Heat::Passes])
                .collect(),
            scale: scale::NAMES,
            places: (named.zip(&self.contents).zip(counts).zip(sums))
                .map(told)
                .collect(),
            layers,
        }
    }

    /// Experts, copies and bytes in each place, for a caller that does not want every layer.
    fn spread(&self) -> Spread {
        let cards = self.cards.len();
        let mut experts = vec![0; cards + 2];
        for place in self.places.iter().flatten() {
            experts[place.0] += 1;
        }
        let tier = |at: usize| Tier {
            experts: ExpertCount(experts[at]),
            copies: self.contents[at].copies,
            bytes: self.contents[at].bytes,
        };
        let gpu = |(at, ordinal): (usize, &Ordinal)| GpuTier {
            ordinal: *ordinal,
            tier: tier(at),
        };
        Spread {
            gpus: self.cards.iter().enumerate().map(gpu).collect(),
            memory: tier(cards),
            disk: tier(cards + 1),
        }
    }
}

/// How many experts a place holds that no faster one does, its copies of others, and the bytes of both.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct Tier {
    experts: ExpertCount,
    copies: ExpertCount,
    bytes: Bytes,
}

/// A GPU's experts, named by the number CUDA gives it.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct GpuTier {
    ordinal: Ordinal,
    #[serde(flatten)]
    tier: Tier,
}

/// Where the model's experts lie: on the GPUs, in host memory, or still in the model files.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct Spread {
    gpus: Vec<GpuTier>,
    memory: Tier,
    disk: Tier,
}

/// What the board holds at one moment, as the page reads it.
#[derive(Debug, PartialEq, Serialize)]
pub struct Stats {
    /// How long ago the board started.
    #[serde(rename = "uptime_seconds")]
    uptime: Seconds,
    answers: Answers,
    tokens: Tokens,
    /// The speeds over all answers.
    #[serde(flatten)]
    speeds: Speeds,
    /// The latest answers, oldest first.
    recent: Vec<Sample>,
    /// What sampling a token took of late.
    sampling: Option<Took>,
    /// What making drafts took of late.
    drafting: Option<DraftTook>,
    gpus: Vec<GpuMemory>,
    host: Option<HostMemory>,
    /// The memory the kept conversations held when the GPUs' was told.
    conversations: Conversations,
    /// How fast the load read the model's files with each number of reads at once it tried.
    disk_reads: Vec<ReadSpeed>,
    /// How fast experts went between places and ran in each, as of the last telling.
    lanes: Option<Lanes>,
    /// The plan that the steps of the last answer went by, if they did.
    plan: Option<Planning>,
    /// The telling of the experts the board holds, which the page asks for when it is a new one.
    #[serde(rename = "experts_version")]
    told: Telling,
    /// The expert split last told, or none before the first telling.
    placement: Option<Spread>,
}

/// Something the engine tells the board while somebody looks at it.
struct Told<T> {
    /// What it told last.
    last: T,
    /// Whether somebody has looked since. The load counts as a look, so that the first to look,
    /// maybe while an answer runs, finds it told.
    looked: bool,
    /// Whether an answer has changed it since.
    changed: bool,
}

impl<T: Default> Default for Told<T> {
    fn default() -> Self {
        Self {
            last: T::default(),
            looked: true,
            changed: true,
        }
    }
}

impl<T> Told<T> {
    /// Takes `now` as what the engine tells.
    fn tell(&mut self, now: T) {
        *self = Self {
            last: now,
            looked: false,
            changed: false,
        };
    }

    /// What was told last, at which somebody looks.
    fn look(&mut self) -> &T {
        self.looked = true;
        &self.last
    }

    /// Whether somebody looks at something that has changed.
    fn wanted(&self) -> bool {
        self.looked && self.changed
    }
}

/// What the board wants to be told of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    /// The GPUs' memory.
    Memory,
    /// Where the experts are.
    Experts,
    /// How fast experts go between places and run in each.
    Lanes,
    /// The plan that steps go by.
    Plan,
}

/// What a board counts.
#[derive(Default)]
struct State {
    answers: Answers,
    tokens: Tokens,
    /// How long the read tokens took.
    reading: Duration,
    /// How long the decoded tokens took.
    decoding: Duration,
    /// The latest answers, oldest first.
    recent: VecDeque<Sample>,
    sampling: Option<Took>,
    drafting: Option<DraftTook>,
    gpus: Told<Vec<GpuMemory>>,
    conversations: Conversations,
    disk_reads: Vec<ReadSpeed>,
    /// The experts, and how often the engine has told of them.
    placement: Told<Option<Arc<Placement>>>,
    told: Telling,
    lanes: Told<Option<Lanes>>,
    plan: Told<Option<Planning>>,
}

/// What the engine has counted and measured since it started, shared with the API.
pub struct Board {
    started: Instant,
    state: Mutex<State>,
}

impl Default for Board {
    fn default() -> Self {
        Self::new()
    }
}

impl Board {
    /// A board that starts now.
    #[must_use]
    pub fn new() -> Self {
        Self {
            started: Instant::now(),
            state: Mutex::default(),
        }
    }

    /// The board's state, also after a thread panicked while it held it.
    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts a job the queue took.
    pub fn asked(&self) {
        self.state().answers.asked.0 += 1;
    }

    /// Counts a job the full queue turned away.
    pub fn turned_away(&self) {
        self.state().answers.turned_away.0 += 1;
    }

    /// Counts `answer`, which ends now, and keeps it among the latest.
    pub fn record(&self, answer: Measured) {
        let read = answer.read.unwrap_or_default();
        let decode = answer.decode.unwrap_or_default();
        let count = |tokens: TokenCount| u64::from(tokens.0);
        let own = answer.finish.map_or(decode.tokens, |(_, sampled)| sampled);
        let (reads, decodes) = (count(read.tokens), count(decode.tokens));
        let sample = Sample {
            ended: UnixMillis::now(),
            prompt: answer.prompt,
            kept: answer.kept,
            read: read.tokens,
            answer: own,
            decoded: decode.tokens,
            drafted: answer.drafted,
            drafts_kept: answer.drafts_kept,
            speeds: Speeds::of(reads, read.time, decodes, decode.time),
            finish: answer.finish.map(|(reason, _)| reason),
        };
        let mut state = self.state();
        match answer.finish {
            Some(_) => state.answers.finished.0 += 1,
            None => state.answers.cut.0 += 1,
        }
        state.tokens.prompt.0 += count(answer.prompt);
        state.tokens.kept.0 += count(answer.kept);
        state.tokens.read.0 += reads;
        state.tokens.answer.0 += count(own);
        state.tokens.decoded.0 += decodes;
        state.tokens.drafted.0 += count(answer.drafted);
        state.tokens.drafts_kept.0 += count(answer.drafts_kept);
        state.reading += read.time;
        state.decoding += decode.time;
        if state.recent.len() == RECENT {
            state.recent.pop_front();
        }
        state.recent.push_back(sample);
        if let Some(took) = answer.sampling {
            state.sampling = Some(Took {
                milliseconds: took.into(),
                timed: Instant::now(),
            });
        }
        // A conversation gone on with without drafts tells its older times again.
        let before = state.drafting.map(|told| told.first.timed);
        let later = answer
            .drafting
            .filter(|told| Some(told.first.timed) > before);
        state.drafting = later.or(state.drafting);
        state.gpus.changed = true;
        state.placement.changed = true;
        state.lanes.changed = true;
        state.plan.changed = true;
    }

    /// What somebody looks at that an answer has changed since the board was told of it.
    pub(crate) fn wanted(&self) -> Option<Wanted> {
        let state = self.state();
        let memory = state.gpus.wanted().then_some(Wanted::Memory);
        let experts = || state.placement.wanted().then_some(Wanted::Experts);
        let lanes = || state.lanes.wanted().then_some(Wanted::Lanes);
        let plan = || state.plan.wanted().then_some(Wanted::Plan);
        memory.or_else(experts).or_else(lanes).or_else(plan)
    }

    /// Whether somebody has looked at the experts since the board was told of them.
    pub(crate) fn watches_experts(&self) -> bool {
        self.state().placement.looked
    }

    /// Tells the board the GPUs' memory as it stands.
    pub fn gpus(&self, memory: Vec<GpuMemory>) {
        self.state().gpus.tell(memory);
    }

    /// Tells the board how fast the load read the model's files with each number of reads at once.
    pub fn disk_reads(&self, reads: Vec<ReadSpeed>) {
        self.state().disk_reads = reads;
    }

    /// Tells the board the memory the kept conversations hold, beside that of the GPUs.
    pub fn conversations(&self, held: Conversations) {
        self.state().conversations = held;
    }

    /// Tells the board how fast experts went between places and ran in each, as it stands.
    pub fn lanes(&self, lanes: Lanes) {
        self.state().lanes.tell(Some(lanes));
    }

    /// Tells the board the plan that the steps of the last answer went by, if they did.
    pub fn plan(&self, plan: Option<Planning>) {
        self.state().plan.tell(plan);
    }

    /// Tells the board where the experts are and how hot, as it stands.
    pub fn placement(&self, placement: Placement) {
        let mut state = self.state();
        state.placement.tell(Some(Arc::new(placement)));
        state.told.0 += 1;
    }

    /// The experts as told last, each layer's in each place hottest first by `heat`, as
    /// [`Placement::experts`] takes it; somebody looks at them from now on.
    #[must_use]
    pub fn experts(&self, heat: Option<Heat>) -> Experts {
        let (told, placement) = {
            let mut state = self.state();
            (state.told, state.placement.look().clone())
        };
        // Sorted with the state let go of, which the engine waits for at an answer's end.
        match placement {
            Some(placement) => placement.experts(told, heat),
            None => Experts {
                version: told,
                heat: Heat::Session,
                heats: Vec::new(),
                scale: scale::NAMES,
                places: Vec::new(),
                layers: Vec::new(),
            },
        }
    }

    /// Has the experts told again once an answer has changed them, as somebody looks at their totals.
    pub fn look_at_experts(&self) {
        self.state().placement.look();
    }

    /// What the board holds now; somebody looks at all of it but the experts from now on.
    #[must_use]
    pub fn stats(&self) -> Stats {
        // Read before the state is held, which the engine waits for at an answer's end.
        let host = host();
        let mut state = self.state();
        let gpus = state.gpus.look().clone();
        let lanes = state.lanes.look().clone();
        let plan = state.plan.look().clone();
        let placement = state.placement.last.clone();
        let (answers, tokens) = (state.answers, state.tokens);
        let ended = answers.finished.0 + answers.cut.0;
        let held = Stats {
            uptime: Seconds(self.started.elapsed().as_secs()),
            answers: Answers {
                in_flight: AnswerCount(answers.asked.0.saturating_sub(ended)),
                ..answers
            },
            tokens,
            speeds: Speeds::of(
                tokens.read.0,
                state.reading,
                tokens.decoded.0,
                state.decoding,
            ),
            recent: state.recent.iter().cloned().collect(),
            sampling: state.sampling,
            drafting: state.drafting,
            gpus,
            host,
            conversations: state.conversations,
            disk_reads: state.disk_reads.clone(),
            lanes,
            plan,
            told: state.told,
            placement: None,
        };
        drop(state);
        // Counted with the state let go of, as the experts are sorted.
        Stats {
            placement: placement.map(|placement| placement.spread()),
            ..held
        }
    }
}
