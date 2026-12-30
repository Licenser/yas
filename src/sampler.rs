//! Picks the next token from a model's logits, weighed by the request's biases and by the tokens
//! in front of it: the likeliest at temperature 0, else a draw from the tempered softmax, cut to
//! the likeliest tokens.

use crate::logits::{Logits, Needs};
use crate::model_files::{Metadata, MetadataError};
use crate::openai::{
    ChatCompletionRequest, FrequencyPenalty, LogitBias, MinP, PresencePenalty, RepetitionPenalty,
    Seed, Temperature, TopK, TopP,
};
use crate::tokens::{TokenCount, TokenId};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use weigh::weigh;

/// How many of the likeliest tokens the nucleus is first looked for in; doubled until it fits.
const FIRST_CANDIDATES: usize = 64;

/// How far below the maximum, in temperatures, a token's logit lies at most to count as heavy:
/// a draw is first answered from the heavy tokens' weights alone.
const CUT: f32 = 20.0;

/// How far below `ln(min_p)`, in temperatures, tokens are still weighed: hundreds of times what
/// `ln` and `exp` round.
const MIN_P_MARGIN: f32 = 0.001;

/// How many logits the scans for the likeliest and the heavy tokens check at once.
const RUN: usize = 16;

/// The most a light token weighs: e^-CUT, raised by a millionth for f32 exp's rounding.
fn light_weight() -> f64 {
    (-f64::from(CUT)).exp() * 1.000_001
}

/// How the tokens of an answer are picked.
#[derive(Clone, Debug, Default)]
pub struct Settings {
    pub temperature: Temperature,
    pub top_p: TopP,
    pub top_k: TopK,
    pub min_p: MinP,
    pub presence_penalty: PresencePenalty,
    pub frequency_penalty: FrequencyPenalty,
    pub repetition_penalty: RepetitionPenalty,
    pub logit_bias: HashMap<TokenId, LogitBias>,
    /// The sequence the draws follow, a fresh one without it.
    pub seed: Option<Seed>,
}

/// How a model's file says its tokens are best picked, where a request does not say.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Recommended {
    temperature: Option<Temperature>,
    top_p: Option<TopP>,
    top_k: Option<TopK>,
    min_p: Option<MinP>,
}

impl Recommended {
    /// What `metadata` states under `general.sampling`; says in the log which of it has no effect.
    #[must_use]
    pub fn from_metadata(metadata: &Metadata) -> Self {
        const PREFIX: &str = "general.sampling.";
        fn stated<V, T: TryFrom<V, Error: fmt::Display>>(
            metadata: &Metadata,
            name: &str,
            read: impl Fn(&str) -> Result<V, MetadataError>,
        ) -> Option<T> {
            let key = format!("{PREFIX}{name}");
            metadata.get(&key)?;
            let value = read(&key).map_err(|err| err.to_string());
            let value = value.and_then(|value| T::try_from(value).map_err(|err| err.to_string()));
            value
                .inspect_err(|err| tracing::warn!("the model's {key} has no effect: {err}"))
                .ok()
        }
        let recommended = Self {
            temperature: stated(metadata, "temp", |key| metadata.f32(key)),
            top_p: stated(metadata, "top_p", |key| metadata.f32(key)),
            top_k: stated(metadata, "top_k", |key| metadata.i64(key)),
            min_p: stated(metadata, "min_p", |key| metadata.f32(key)),
        };
        let unread = metadata.unread(PREFIX);
        if !unread.is_empty() {
            tracing::info!("settings yas does not act on: {}", unread.join(", "));
        }
        recommended
    }

    /// Sets what `request` leaves open.
    pub fn complete(&self, request: &mut ChatCompletionRequest) {
        request.temperature = request.temperature.or(self.temperature);
        request.top_p = request.top_p.or(self.top_p);
        request.top_k = request.top_k.or(self.top_k);
        request.min_p = request.min_p.or(self.min_p);
    }
}

/// What a request asks for, OpenAI's defaults for the rest.
impl From<&ChatCompletionRequest> for Settings {
    fn from(request: &ChatCompletionRequest) -> Self {
        Self {
            temperature: request.temperature.unwrap_or_default(),
            top_p: request.top_p.unwrap_or_default(),
            top_k: request.top_k.unwrap_or_default(),
            min_p: request.min_p.unwrap_or_default(),
            presence_penalty: request.presence_penalty.unwrap_or_default(),
            frequency_penalty: request.frequency_penalty.unwrap_or_default(),
            repetition_penalty: request.repetition_penalty.unwrap_or_default(),
            logit_bias: request.logit_bias.clone().unwrap_or_default(),
            seed: request.seed,
        }
    }
}

/// The tokens a draw is made among, each cut made in what the one before it left.
#[derive(Clone, Copy, Debug)]
struct Cuts {
    /// Keeps this many of the likeliest tokens.
    top_k: usize,
    /// Keeps the likeliest tokens, each while the mass before it is below this share of the whole.
    top_p: f32,
    /// Keeps the tokens that weigh at least this share of the likeliest.
    min_p: f32,
}

/// What a request takes off the logits of tokens its prompt and its answer hold.
struct Penalties {
    presence: f32,
    frequency: f32,
    repetition: f32,
    /// The tokens it weighs, each with how often the answer holds it.
    held: HashMap<TokenId, TokenCount>,
}

impl Penalties {
    /// The penalties of `settings` in the answer to `prompt`, when one is set.
    fn new(settings: &Settings, prompt: &[TokenId]) -> Option<Self> {
        let repeats = settings.repetition_penalty != RepetitionPenalty::default();
        let set = repeats
            || settings.presence_penalty != PresencePenalty::default()
            || settings.frequency_penalty != FrequencyPenalty::default();
        // The repetition penalty alone weighs the prompt's tokens.
        let prompt = prompt.iter().filter(|_| repeats);
        set.then(|| Self {
            presence: settings.presence_penalty.get(),
            frequency: settings.frequency_penalty.get(),
            repetition: settings.repetition_penalty.get(),
            held: prompt.map(|&token| (token, TokenCount(0))).collect(),
        })
    }

    /// Takes the penalties off `logits`.
    fn apply(&self, logits: &mut [f32]) {
        for (token, &TokenCount(uses)) in &self.held {
            let Some(logit) = logits.get_mut(token.0 as usize) else {
                continue;
            };
            *logit = if *logit > 0.0 {
                *logit / self.repetition
            } else {
                *logit * self.repetition
            };
            if uses > 0 {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "answers are far below 2^24 tokens"
                )]
                let uses = uses as f32;
                *logit -= self.presence + uses * self.frequency;
            }
        }
    }

    /// Counts `token` as the answer's next.
    fn count(&mut self, token: TokenId) {
        self.held.entry(token).or_default().0 += 1;
    }
}

/// Tokens that a pick is made among, one at least.
#[derive(Clone, Copy, Debug)]
pub struct Allowed<'a> {
    /// A bit for each token, 32 to a word from its lowest up; tokens past the last word are left out.
    words: &'a [u32],
    /// The lowest of them.
    first: TokenId,
}

impl<'a> Allowed<'a> {
    /// The tokens whose bits are set in `words`, which hold 32 tokens each from the lowest bit up; none
    /// where no bit is.
    #[must_use]
    pub fn new(words: &'a [u32]) -> Option<Self> {
        let (at, word) = (0..).zip(words).find(|&(_, &word)| word != 0)?;
        Some(Self {
            words,
            first: TokenId(at * u32::BITS + word.trailing_zeros()),
        })
    }

    /// Whether `token` is one of them.
    #[must_use]
    pub fn holds(self, token: TokenId) -> bool {
        let word = self.words.get((token.0 / u32::BITS) as usize);
        word.is_some_and(|word| word >> (token.0 % u32::BITS) & 1 == 1)
    }

    /// Sets the logit of every other token to minus infinity.
    fn mask(self, logits: &mut [f32]) {
        let told = (self.words.len() * u32::BITS as usize).min(logits.len());
        let (told, beyond) = logits.split_at_mut(told);
        beyond.fill(f32::NEG_INFINITY);
        for (run, &word) in told.chunks_mut(u32::BITS as usize).zip(self.words) {
            // Most words hold none or all of their tokens.
            match word {
                0 => run.fill(f32::NEG_INFINITY),
                u32::MAX => {}
                word => {
                    for (bit, logit) in run.iter_mut().enumerate() {
                        if word >> bit & 1 == 0 {
                            *logit = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }
    }
}

/// Draws tokens for one generation.
pub struct Sampler {
    /// What is added to the logits of tokens, before the penalties.
    bias: HashMap<TokenId, LogitBias>,
    penalties: Option<Penalties>,
    temperature: f32,
    cuts: Cuts,
    rng: StdRng,
    /// Each token's weight and id, kept between draws to reuse its allocation.
    candidates: Vec<(f32, u32)>,
}

impl Sampler {
    /// A sampler that picks the answer to `prompt` as `settings` say.
    #[must_use]
    pub fn new(settings: Settings, prompt: &[TokenId]) -> Self {
        Self {
            penalties: Penalties::new(&settings, prompt),
            bias: settings.logit_bias,
            temperature: settings.temperature.get(),
            cuts: Cuts {
                top_k: match settings.top_k {
                    TopK(0) => usize::MAX,
                    TopK(k) => k as usize,
                },
                top_p: settings.top_p.get(),
                min_p: settings.min_p.get(),
            },
            rng: settings.seed.map_or_else(rand::make_rng, |seed| {
                StdRng::seed_from_u64(seed.0.cast_unsigned())
            }),
            candidates: Vec::new(),
        }
    }

    /// What [`Sampler::pick`] needs of the logits after each token.
    #[must_use]
    pub fn needs(&self) -> Needs {
        if self.penalties.is_some() || !self.bias.is_empty() {
            Needs::All
        } else if self.temperature <= 0.0 {
            Needs::Greedy
        } else if self.cuts.top_k == usize::MAX {
            Needs::All
        } else {
            Needs::Likeliest(self.cuts.top_k)
        }
    }

    /// The answer's next token, given what the settings need of the logits, or more.
    pub fn pick(&mut self, logits: &mut Logits) -> TokenId {
        match logits {
            Logits::All(logits) => self.sample(logits),
            // `top_k` has cut the vocabulary to these, among which the draw goes on.
            Logits::Likeliest { ids, logits } => ids[self.draw(logits).0 as usize],
        }
    }

    /// The answer's next token, given one logit per token of the vocabulary, which it leaves as the
    /// settings weigh them.
    pub fn sample(&mut self, logits: &mut [f32]) -> TokenId {
        self.weigh(logits);
        let token = self.draw(logits);
        self.count(token);
        token
    }

    /// The answer's next token among those `allowed`, given one logit per token of the vocabulary: what the
    /// settings pick where the model has no other tokens. It leaves the others' logits at minus infinity.
    pub fn pick_among(&mut self, logits: &mut [f32], allowed: Allowed<'_>) -> TokenId {
        self.weigh(logits);
        allowed.mask(logits);
        let drawn = self.draw(logits);
        // Where every allowed token is impossible, the draw names one of any.
        let token = if allowed.holds(drawn) {
            drawn
        } else {
            allowed.first
        };
        self.count(token);
        token
    }

    /// Adds the biases to `logits`, then takes the penalties off.
    fn weigh(&self, logits: &mut [f32]) {
        for (token, bias) in &self.bias {
            if let Some(logit) = logits.get_mut(token.0 as usize) {
                *logit += bias.get();
            }
        }
        if let Some(penalties) = &self.penalties {
            penalties.apply(logits);
        }
    }

    /// Counts `token` as the answer's next.
    fn count(&mut self, token: TokenId) {
        if let Some(penalties) = &mut self.penalties {
            penalties.count(token);
        }
    }

    /// Takes `token` as the answer's next in place of a pick. The number a pick draws is passed
    /// over, so the tokens after it are picked as after a `token` that was drawn.
    pub fn take(&mut self, token: TokenId) {
        if self.temperature > 0.0 {
            let _: f64 = self.rng.random();
        }
        self.count(token);
    }

    /// The token picked by weighed `logits`.
    fn draw(&mut self, logits: &[f32]) -> TokenId {
        if self.temperature <= 0.0 {
            return greedy(logits);
        }
        let u = self.rng.random::<f64>();
        let (temperature, cuts) = (self.temperature, self.cuts);
        if cuts.top_k < logits.len() || cuts.min_p > 0.0 {
            return pick_cut(logits, temperature, cuts, u, &mut self.candidates);
        }
        pick(logits, temperature, cuts.top_p, u, &mut self.candidates)
    }
}

/// The likeliest token, the lowest id among equals; NaN never wins.
#[expect(
    clippy::float_cmp,
    reason = "the maximum is one of the logits, found again by equality"
)]
pub(crate) fn greedy(logits: &[f32]) -> TokenId {
    // The maximum over runs, whose lanes the compiler keeps in vector registers, then its first id.
    let (runs, rest) = logits.as_chunks::<RUN>();
    let mut most = [f32::NEG_INFINITY; RUN];
    for run in runs {
        for (most, &logit) in most.iter_mut().zip(run) {
            *most = if logit > *most { logit } else { *most };
        }
    }
    let max =
        (most.iter().chain(rest)).fold(f32::NEG_INFINITY, |max, &l| if l > max { l } else { max });
    if max == f32::NEG_INFINITY {
        return TokenId(0);
    }
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "no branch per logit, so the check vectorizes"
    )]
    let first = (runs.iter()).position(|run| run.iter().fold(false, |hit, &l| hit | (l == max)));
    let from = first.unwrap_or(runs.len()) * RUN;
    let within = logits[from..].iter().position(|&l| l == max);
    let at = from + within.expect("the maximum lies past the runs before");
    TokenId(u32::try_from(at).expect("token ids fit in u32"))
}

/// The token draw `u`, uniform in [0, 1), lands on within the nucleus: the likeliest tokens,
/// each kept while the mass before it is below `top_p` of the whole.
fn pick(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    u: f64,
    candidates: &mut Vec<(f32, u32)>,
) -> TokenId {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return greedy(logits);
    }
    if let Some(token) = pick_heavy(logits, max, temperature, top_p, u, candidates) {
        return token;
    }
    candidates.clear();
    candidates.extend((0..).zip(logits).map(|(id, &logit)| (logit, id)));
    weigh(candidates, max, temperature);
    let total: f64 = candidates.iter().map(|&(w, _)| f64::from(w)).sum();
    if top_p >= 1.0 {
        return walk(candidates, u * total);
    }

    let (nucleus, kept) = nucleus(candidates, f64::from(top_p) * total);
    walk(&candidates[..nucleus], u * kept)
}

/// `pick`'s token, found from the heavy tokens' weights alone; `None` where the light tokens'
/// weights, `light_weight` at most each, could change it.
fn pick_heavy(
    logits: &[f32],
    max: f32,
    temperature: f32,
    top_p: f32,
    u: f64,
    candidates: &mut Vec<(f32, u32)>,
) -> Option<TokenId> {
    let floor = floor_at(max, temperature, CUT)?;
    candidates.resize(logits.len(), (0.0, 0));
    // A run with a heavy token is written whole and only its heavy tokens kept, without branches.
    let mut heavy = 0;
    for (first, run) in (0..).step_by(RUN).zip(logits.chunks(RUN)) {
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "no branch per logit, so the check vectorizes"
        )]
        let any_heavy = run.iter().fold(false, |any, &logit| any | (logit >= floor));
        if any_heavy {
            for (id, &logit) in (first..).zip(run) {
                candidates[heavy] = (logit, id);
                heavy += usize::from(logit >= floor);
            }
        }
    }
    let candidates = &mut candidates[..heavy];
    weigh(candidates, max, temperature);
    let light = light_weight();
    #[expect(
        clippy::cast_precision_loss,
        reason = "vocabularies are far below 2^53"
    )]
    let (tokens, light_tokens) = (logits.len() as f64, (logits.len() - heavy) as f64);
    // A sum of n non-negative f64 terms in order is within about n * 2^-53 of its exact value,
    // relatively: this covers two such sums in one bound and the bound's own roundings.
    let error = (tokens + 4.0) * 2.0_f64.powi(-50);
    let heavy_mass: f64 = candidates.iter().map(|&(w, _)| f64::from(w)).sum();
    // `pick`'s total lies between these, as do its target and mass, made from it by multiplying.
    let total = (
        heavy_mass * (1.0 - error),
        (heavy_mass + light_tokens * light) * (1.0 + error),
    );
    if top_p >= 1.0 {
        let target = (u * total.0, u * total.1);
        let mut sum = 0.0;
        for (rank, &(weight, id)) in (0..).zip(candidates.iter()) {
            let before = sum;
            sum += f64::from(weight);
            // `id` is the pick once the sum with it must pass the target and the sum before it,
            // with the `id - rank` light tokens before it, cannot have.
            if sum * (1.0 - error) > target.1 {
                let light_before = f64::from(id - rank) * light;
                let unpassed = (before + light_before) * (1.0 + error) <= target.0;
                return unpassed.then_some(TokenId(id));
            }
        }
        return None;
    }
    let mass = (f64::from(top_p) * total.0, f64::from(top_p) * total.1);
    let (nucleus, kept) = nucleus(candidates, mass.1);
    let &(last, _) = candidates[..nucleus].last()?;
    let before: f64 = candidates[..nucleus - 1]
        .iter()
        .map(|&(w, _)| f64::from(w))
        .sum();
    // The nucleus over all tokens is this one when each keep-or-stop decision holds at both
    // ends of the mass and no light token outweighs its last member.
    let ends_here = kept >= mass.1 && (nucleus == 1 || before < mass.0);
    (ends_here && f64::from(last) > light).then(|| walk(&candidates[..nucleus], u * kept))
}

/// The token draw `u`, uniform in [0, 1), lands on among those `cuts` leave.
fn pick_cut(
    logits: &[f32],
    temperature: f32,
    Cuts {
        top_k,
        top_p,
        min_p,
    }: Cuts,
    u: f64,
    candidates: &mut Vec<(f32, u32)>,
) -> TokenId {
    let first = greedy(logits);
    let max = logits[first.0 as usize];
    if !max.is_finite() {
        return first;
    }
    // Where `min_p` cuts every light token, those of a whole vocabulary are left unweighed; and
    // unless `top_p` needs the mass of the heavy ones, so are those `min_p` cuts by far.
    let heavy_only = top_k >= logits.len() && f64::from(min_p) > light_weight();
    let depth = if top_p >= 1.0 {
        MIN_P_MARGIN - min_p.ln()
    } else {
        CUT
    };
    let floor = floor_at(max, temperature, depth).filter(|_| heavy_only);
    let below = floor.map_or(f32::NEG_INFINITY, f32::next_down);
    likeliest(logits, below, top_k, candidates);
    weigh(candidates, max, temperature);
    let mass: f64 = candidates.iter().map(|&(w, _)| f64::from(w)).sum();
    let unweighed = if heavy_only {
        logits.len() - candidates.len()
    } else {
        0
    };
    // `min_p` cuts a tail of the nucleus's order, so it may go first: the shorter cut decides.
    candidates.retain(|&(w, _)| w >= min_p);
    if top_p >= 1.0 {
        let kept: f64 = candidates.iter().map(|&(w, _)| f64::from(w)).sum();
        return walk(candidates, u * kept);
    }
    let top_p = f64::from(top_p);
    let (mut size, mut kept) = nucleus(candidates, top_p * mass);
    if unweighed > 0 {
        #[expect(
            clippy::cast_precision_loss,
            reason = "vocabularies are far below 2^53"
        )]
        let (tokens, unweighed) = (logits.len() as f64, unweighed as f64);
        // `pick_heavy`'s error bound: no sum of every weight, rounded as it is, lies above this.
        let error = (tokens + 4.0) * 2.0_f64.powi(-50);
        let most = (mass + unweighed * light_weight()) * (1.0 + error);
        if nucleus(candidates, top_p * most).0 != size {
            let total: f64 = (logits.iter())
                .map(|&logit| f64::from(weigh::one(logit, max, temperature)))
                .sum();
            (size, kept) = nucleus(candidates, top_p * total);
        }
    }
    walk(&candidates[..size], u * kept)
}

/// Fills `candidates` with the logits and ids of the `most` likeliest tokens, 1 or more, of those
/// whose logit lies above `floor`: the lowest ids among equals, in the order of their ids.
pub(crate) fn likeliest(
    logits: &[f32],
    mut floor: f32,
    most: usize,
    candidates: &mut Vec<(f32, u32)>,
) {
    let keep = |candidates: &mut Vec<(f32, u32)>| {
        candidates.select_nth_unstable_by(most - 1, |a, b| heavier(*a, *b));
        candidates.truncate(most);
    };
    candidates.clear();
    for (first, run) in (0..).step_by(RUN).zip(logits.chunks(RUN)) {
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "no branch per logit, so the check vectorizes"
        )]
        let any_above = run.iter().fold(false, |any, &logit| any | (logit > floor));
        if !any_above {
            continue;
        }
        let above = (first..).zip(run).filter(|&(_, &logit)| logit > floor);
        candidates.extend(above.map(|(id, &logit)| (logit, id)));
        if candidates.len() >= most.saturating_mul(2) {
            keep(candidates);
            // A later token has a higher id, so it must lie above the least of those kept.
            floor = candidates[most - 1].0;
        }
    }
    if candidates.len() > most {
        keep(candidates);
    }
    candidates.sort_unstable_by_key(|&(_, id)| id);
}

/// The lowest logit whose scaled value `(logit - max) / temperature` is at least `-depth`: the
/// scaled value grows with the logit, so the tokens from it up are exactly those at most that deep.
fn floor_at(max: f32, temperature: f32, depth: f32) -> Option<f32> {
    // Floats as integers in the order of `total_cmp`; the map is its own inverse.
    let flip = |bits: i32| bits ^ ((bits >> 31).cast_unsigned() >> 1).cast_signed();
    let float = |key: i32| f32::from_bits(flip(key).cast_unsigned());
    let within = |key: i32| (float(key) - max) / temperature >= -depth;
    let mut light = flip(f32::NEG_INFINITY.to_bits().cast_signed());
    let mut lowest = flip(max.to_bits().cast_signed());
    if !within(lowest) {
        return None;
    }
    loop {
        let gap = lowest.wrapping_sub(light).cast_unsigned();
        if gap <= 1 {
            return Some(float(lowest));
        }
        let middle = light + (gap / 2).cast_signed();
        if within(middle) {
            lowest = middle;
        } else {
            light = middle;
        }
    }
}

/// Sorts the heaviest `candidates` first and counts those kept while the mass before each is
/// below `mass`, with the mass they keep.
fn nucleus(candidates: &mut [(f32, u32)], mass: f64) -> (usize, f64) {
    let mut size = FIRST_CANDIDATES.min(candidates.len());
    loop {
        if size < candidates.len() {
            candidates.select_nth_unstable_by(size - 1, |a, b| heavier(*a, *b));
        }
        candidates[..size].sort_unstable_by(|a, b| heavier(*a, *b));
        let mut kept = 0.0;
        let mut nucleus = 0;
        for &(weight, _) in &candidates[..size] {
            if nucleus > 0 && kept >= mass {
                break;
            }
            kept += f64::from(weight);
            nucleus += 1;
        }
        if nucleus < size || kept >= mass || size == candidates.len() {
            return (nucleus, kept);
        }
        size = (2 * size).min(candidates.len());
    }
}

/// Heaviest first, the lower id first among equals.
pub(crate) fn heavier(a: (f32, u32), b: (f32, u32)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// The first candidate at which the running weight passes `target`; past the end through
/// rounding, the last one with weight.
fn walk(candidates: &[(f32, u32)], target: f64) -> TokenId {
    let mut sum = 0.0;
    for &(weight, id) in candidates {
        sum += f64::from(weight);
        if sum > target {
            return TokenId(id);
        }
    }
    candidates
        .iter()
        .rfind(|&&(weight, _)| weight > 0.0)
        .map_or(TokenId(0), |&(_, id)| TokenId(id))
}

mod weigh;

#[cfg(test)]
mod tests;
