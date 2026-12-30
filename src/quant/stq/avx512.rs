//! The products with 32 windows of a tile in a 512-bit vector, each step done for a run of tiles.

use super::avx2::rows;
use super::exl3::{self, Bits};
use super::product::{ACROSS, Kernel, Tokens, Windows as Taken, inverse, of_run};
use super::{CODEBOOKS, Code, Codebook, Rate, SIDE, TURNED};
use std::arch::x86_64::{
    __m512, __m512i, _mm_loadu_si128, _mm256_storeu_si256, _mm512_add_epi16, _mm512_and_ps,
    _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_castps512_ps256, _mm512_castsi512_ps,
    _mm512_cvtps_epi32, _mm512_cvtsepi32_epi16, _mm512_extractf32x8_ps, _mm512_loadu_ps,
    _mm512_loadu_si512, _mm512_mask_set1_epi32, _mm512_mask_sub_epi16, _mm512_maskz_loadu_epi16,
    _mm512_max_ps, _mm512_movepi16_mask, _mm512_mul_ps, _mm512_mulhi_epu16, _mm512_mullo_epi16,
    _mm512_or_si512, _mm512_permutexvar_epi16, _mm512_permutexvar_epi32, _mm512_set1_epi16,
    _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps, _mm512_setzero_si512, _mm512_slli_epi16,
    _mm512_sllv_epi16, _mm512_srli_epi16, _mm512_srlv_epi16, _mm512_storeu_ps, _mm512_sub_epi16,
    _mm512_subs_epu16,
};

/// Windows in a vector: those of two rows of the upper half of a tile, each with those of the row eight below it.
const LANES: usize = 32;

/// Vectors of windows in a tile in STQ, and pairs of them in one in EXL3.
const VECTORS: usize = 128 / LANES;

/// The window of its row and the row eight below at each even place of 16, the row's before the lower row's. The odd
/// places hold the windows eight further on.
const WINDOWS_OF: [usize; 8] = [0, 1, 4, 5, 2, 3, 6, 7];

/// The pair of windows in EXL3 of its row and the row eight below in each 32 bits of 32 bytes, likewise.
const PAIRS_OF: [usize; 8] = [0, 4, 1, 5, 2, 6, 3, 7];

/// Words in a vector.
const WORDS: usize = 32;

/// A vector for each two rows of a row of tiles and of the row below, by the tiles across a run.
type Vectors<T> = [[T; 2 * VECTORS]; ACROSS];

/// Where the windows of a tile lie in as many vectors: a vector's come from the 64 bytes at `start`.
/// Its vectors come first and from a cache line on, so that none crosses one.
#[repr(C, align(64))]
struct Windows<const IN_TILE: usize> {
    /// The words that hold a window's first bits and its last, and how many bits of the first come before it.
    firsts: [[u16; LANES]; IN_TILE],
    lasts: [[u16; LANES]; IN_TILE],
    before: [[u16; LANES]; IN_TILE],
    starts: [usize; IN_TILE],
}

impl<const IN_TILE: usize> Windows<IN_TILE> {
    const NONE: Self = Self {
        starts: [0; IN_TILE],
        firsts: [[0; LANES]; IN_TILE],
        lasts: [[0; LANES]; IN_TILE],
        before: [[0; LANES]; IN_TILE],
    };

    /// With the windows of vector `vector` of tiles of `words` 16-bit words, which end before the bits `ends`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "places in 32 words of 16 bits"
    )]
    const fn with(mut self, words: usize, vector: usize, ends: &[usize; LANES]) -> Self {
        // The first window's first bits are the tile's last: the first vector has the tile's last four bytes at its
        // end, and counts bits from there.
        let round = if vector == 0 { 8 * 64 } else { 0 };
        let mut first = ends[0];
        let mut lane = 1;
        while lane < LANES {
            if ends[lane] < first {
                first = ends[lane];
            }
            lane += 1;
        }
        let first = first + round - 16;
        let start = if vector == 0 {
            0
        } else if first / 32 * 4 + 64 < 2 * words {
            first / 32 * 4
        } else {
            (2 * words).saturating_sub(64)
        };
        self.starts[vector] = start;
        let mut lane = 0;
        while lane < LANES {
            let bit = ends[lane] + round - 16;
            // The upper half of a 32-bit word comes first.
            let word = (bit / 16) ^ 1;
            let next = (bit / 16 + 1) ^ 1;
            self.firsts[vector][lane] = ((word - start / 2) % WORDS) as u16;
            self.lasts[vector][lane] = ((next - start / 2) % WORDS) as u16;
            self.before[vector][lane] = (bit % 16) as u16;
            lane += 1;
        }
        self
    }

    /// Fills `windows` with those of `tile`, whose words, where it has fewer than 64 bytes, are `held`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn extract(&self, tile: &[u8], held: u32, windows: &mut [__m512i; IN_TILE]) {
        let load = |words: &[u16; LANES]| {
            // SAFETY: the words are the 64 bytes read.
            unsafe { _mm512_loadu_si512(words.as_ptr().cast()) }
        };
        for (vector, windows) in windows.iter_mut().enumerate() {
            // SAFETY: a tile holds 64 bytes from each start on, or all that are `held` from its own.
            let mut from = unsafe {
                _mm512_maskz_loadu_epi16(held, tile.as_ptr().add(self.starts[vector]).cast())
            };
            if vector == 0 {
                let last = *tile.last_chunk().expect("a tile of more than four bytes");
                from = _mm512_mask_set1_epi32(from, 1 << 15, i32::from_le_bytes(last));
            }
            let before = load(&self.before[vector]);
            let after = _mm512_sub_epi16(_mm512_set1_epi16(16), before);
            let first = _mm512_permutexvar_epi16(load(&self.firsts[vector]), from);
            let last = _mm512_permutexvar_epi16(load(&self.lasts[vector]), from);
            *windows = _mm512_or_si512(
                _mm512_sllv_epi16(first, before),
                _mm512_srlv_epi16(last, after),
            );
        }
    }
}

/// The words of a tile of `bytes` bytes among the first 64.
fn held(bytes: usize) -> u32 {
    u32::MAX >> (WORDS - (bytes / 2).min(WORDS))
}

impl Windows<VECTORS> {
    /// The windows of tiles of `words` 16-bit words in STQ.
    const fn of(words: usize) -> Self {
        let mut windows = Self::NONE;
        let mut vector = 0;
        while vector < VECTORS {
            let mut ends = [0; LANES];
            let mut lane = 0;
            while lane < LANES {
                let window = WINDOWS_OF[lane % 16 / 2] + 8 * (lane % 2) + 16 * (lane / 16);
                ends[lane] = (LANES * vector + window + 1) * words / 8;
                lane += 1;
            }
            windows = windows.with(words, vector, &ends);
            vector += 1;
        }
        windows
    }
}

impl Windows<{ 2 * VECTORS }> {
    /// The windows of tiles in EXL3: of each two rows and the rows eight below them, the first four pairs of each row
    /// in one vector and the others in the next, a pair's second window before its first.
    const fn of_pairs(bits: Bits) -> Self {
        let mut windows = Self::NONE;
        let mut vector = 0;
        while vector < 2 * VECTORS {
            let mut ends = [0; LANES];
            let mut lane = 0;
            while lane < LANES {
                let row = 2 * (vector / 2) + lane / 16;
                let pair = 16 * row + 8 * (vector % 2) + PAIRS_OF[lane % 16 / 2];
                let before = if lane % 2 == 0 { 0 } else { bits.apart() };
                ends[lane] = (pair + 1) * bits.count() - before;
                lane += 1;
            }
            windows = windows.with(bits.tile_bytes() / 2, vector, &ends);
            vector += 1;
        }
        windows
    }
}

/// The windows of each rate, from the fewest words on.
static WINDOWS: [Windows<VECTORS>; CODEBOOKS.len()] = {
    let mut windows = [const { Windows::of(Rate::FEWEST as usize) }; CODEBOOKS.len()];
    let mut rate = 1;
    while rate < CODEBOOKS.len() {
        windows[rate] = Windows::of(Rate::FEWEST as usize + 2 * rate);
        rate += 1;
    }
    windows
};

/// The windows of each count of bits in EXL3.
static PAIRS: [Windows<{ 2 * VECTORS }>; Bits::ALL.len()] = {
    let mut windows = [const { Windows::of_pairs(Bits::ALL[0]) }; Bits::ALL.len()];
    let mut at = 1;
    while at < Bits::ALL.len() {
        windows[at] = Windows::of_pairs(Bits::ALL[at]);
        at += 1;
    }
    windows
};

/// Room for the windows of a run, of which tiles in STQ take half.
type Room = [__m512i; 2 * 2 * VECTORS * ACROSS];

/// The kernels for a CPU with AVX-512, and for one with VNNI too.
pub(super) const PLAIN: [(Taken, Kernel); 1] = [(Taken::ThirtyTwo, |code, tiles, tokens, out| {
    // SAFETY: the CPU has AVX-512.
    unsafe { plain::products(code, tiles, tokens, out) }
})];
pub(super) const VNNI: [(Taken, Kernel); 1] =
    [(Taken::ThirtyTwoVnni, |code, tiles, tokens, out| {
        // SAFETY: the CPU has AVX-512 and its VNNI.
        unsafe { vnni::products(code, tiles, tokens, out) }
    })];

/// The products compiled with `$features`, whose `add` adds products of words to a total.
macro_rules! products {
    ($features:literal) => {
        use super::{
            ACROSS, AnyDecoder, Code, Decoder, LevelDecoder, Room, SIDE, Tokens, VECTORS, Vectors,
            halves, place,
        };
        use std::arch::x86_64::{
            __m512i, _mm512_add_ps, _mm512_cvtepi32_ps, _mm512_mul_ps, _mm512_set1_ps,
            _mm512_setzero_ps, _mm512_setzero_si512,
        };

        /// Fills `out` with the products of two rows of tiles with `tokens`.
        #[target_feature(enable = $features)]
        pub(super) fn products(code: Code, tiles: &[u8], tokens: &Tokens, out: &mut [f32]) {
            let decoder = AnyDecoder::of(code);
            let count = tokens.count();
            let zero = _mm512_setzero_si512();
            let mut sums = vec![[_mm512_setzero_ps(); 2 * VECTORS]; count];
            let mut totals = vec![[zero; 2 * VECTORS]; count];
            // Each step is done for a whole run before the next, as a tile's next step would wait for the last.
            let mut windows: Room = [zero; _];
            let mut weights = [[[zero; 2]; 2 * VECTORS]; ACROSS];
            for run in 0..tokens.cols() / (ACROSS * SIDE) {
                totals.fill([zero; 2 * VECTORS]);
                decoder.extract(tiles, run, &mut windows);
                if let [totals] = &mut totals[..] {
                    for (inputs, _) in tokens.runs(run) {
                        match &decoder {
                            AnyDecoder::Stq(decoder) => {
                                multiply_windows(decoder, &windows, inputs, totals);
                            }
                            AnyDecoder::Exl3(decoder) => {
                                multiply_pairs(decoder, &windows, inputs, totals);
                            }
                        }
                    }
                } else {
                    decoder.decode(&windows, &mut weights);
                    for ((inputs, _), totals) in tokens.runs(run).zip(&mut totals) {
                        multiply(&weights, inputs, totals);
                    }
                }
                for (((_, scale), totals), sums) in tokens.runs(run).zip(&totals).zip(&mut sums) {
                    let scale = _mm512_set1_ps(scale * code.unit());
                    for (sum, &total) in sums.iter_mut().zip(totals) {
                        *sum = _mm512_add_ps(*sum, _mm512_mul_ps(_mm512_cvtepi32_ps(total), scale));
                    }
                }
            }
            for (token, sums) in sums.iter().enumerate() {
                place(sums, token, count, out);
            }
        }

        /// Adds the products of the weights of `windows` with a token's `inputs` to `totals`.
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn multiply_windows(
            decoder: &Decoder,
            windows: &Room,
            inputs: &[[i16; SIDE]; ACROSS],
            totals: &mut [__m512i; 2 * VECTORS],
        ) {
            let mut sums = *totals;
            for (windows, inputs) in windows.as_chunks::<{ 2 * VECTORS }>().0.iter().zip(inputs) {
                let inputs = halves(inputs);
                for (sum, &windows) in sums.iter_mut().zip(windows) {
                    *sum = add(*sum, decoder.weights(decoder.products(windows)), inputs);
                }
            }
            *totals = sums;
        }

        /// Adds the products of the levels of `windows` in EXL3 with a token's `inputs` to `totals`.
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn multiply_pairs(
            decoder: &LevelDecoder,
            windows: &Room,
            inputs: &[[i16; SIDE]; ACROSS],
            totals: &mut [__m512i; 2 * VECTORS],
        ) {
            let mut sums = *totals;
            let tiles = windows.as_chunks::<2>().0.as_chunks::<{ 2 * VECTORS }>().0;
            for (windows, inputs) in tiles.iter().zip(inputs) {
                let inputs = halves(inputs);
                for (sum, windows) in sums.iter_mut().zip(windows) {
                    let levels = [decoder.levels(windows[0]), decoder.levels(windows[1])];
                    *sum = add(*sum, levels, inputs);
                }
            }
            *totals = sums;
        }

        /// Adds the products of `weights` with a token's `inputs` to `totals`, which stay in registers over the run.
        #[inline(never)]
        #[target_feature(enable = $features)]
        fn multiply(
            weights: &Vectors<[__m512i; 2]>,
            inputs: &[[i16; SIDE]; ACROSS],
            totals: &mut [__m512i; 2 * VECTORS],
        ) {
            let mut sums = *totals;
            for (weights, inputs) in weights.iter().zip(inputs) {
                let inputs = halves(inputs);
                for (sum, &weights) in sums.iter_mut().zip(weights) {
                    *sum = add(*sum, weights, inputs);
                }
            }
            *totals = sums;
        }
    };
}

/// The products with sums of words in two steps.
mod plain {
    use std::arch::x86_64::{_mm512_add_epi32, _mm512_madd_epi16};

    products!("avx512f,avx512bw,avx512dq,avx512vl");

    /// `total` and the products of the first and the second weights of 32 windows with a token's inputs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn add(total: __m512i, [first, second]: [__m512i; 2], [x, y]: [__m512i; 2]) -> __m512i {
        let both = _mm512_add_epi32(_mm512_madd_epi16(first, x), _mm512_madd_epi16(second, y));
        _mm512_add_epi32(total, both)
    }
}

/// The products with sums of words in one step.
mod vnni {
    use std::arch::x86_64::_mm512_dpwssd_epi32;

    products!("avx512f,avx512bw,avx512dq,avx512vl,avx512vnni");

    /// `total` and the products of the first and the second weights of 32 windows with a token's inputs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vnni")]
    fn add(total: __m512i, [first, second]: [__m512i; 2], [x, y]: [__m512i; 2]) -> __m512i {
        _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(total, first, x), second, y)
    }
}

/// Writes the products of a `token` of `count`, which are the sums of the lanes in `sums`, to their rows of `out`.
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
fn place(sums: &[__m512; 2 * VECTORS], token: usize, count: usize, out: &mut [f32]) {
    for (i, &sum) in sums.iter().enumerate() {
        let row = i / VECTORS * SIDE + i % VECTORS * 2;
        let pairs = [
            _mm512_castps512_ps256(sum),
            _mm512_extractf32x8_ps::<1>(sum),
        ];
        for (row, pair) in (row..).zip(pairs) {
            let [upper, lower] = rows(pair);
            out[row * count + token] = upper;
            out[(row + SIDE / 2) * count + token] = lower;
        }
    }
}

/// What turns the windows of tiles in a code into weights.
#[expect(
    clippy::large_enum_variant,
    reason = "a product holds one, on the stack"
)]
enum AnyDecoder {
    Stq(Decoder),
    Exl3(LevelDecoder),
}

impl AnyDecoder {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn of(code: Code) -> Self {
        match code {
            Code::Stq(rate) => Self::Stq(Decoder::of(rate)),
            Code::Exl3(bits) => Self::Exl3(LevelDecoder::of(bits)),
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`.
    #[target_feature(enable = "avx512f,avx512bw")]
    fn extract(&self, tiles: &[u8], run: usize, windows: &mut Room) {
        match self {
            Self::Stq(decoder) => {
                let bytes = 2 * ACROSS * decoder.rate.tile_bytes();
                decoder.extract(&tiles[run * bytes..][..bytes], windows);
            }
            Self::Exl3(decoder) => decoder.extract(tiles, run, windows),
        }
    }

    /// Fills `weights` with those of `windows` in units.
    #[target_feature(enable = "avx512f,avx512bw")]
    fn decode(&self, windows: &Room, weights: &mut Vectors<[__m512i; 2]>) {
        match self {
            Self::Stq(decoder) => decoder.decode(windows, weights),
            Self::Exl3(decoder) => decoder.decode(windows, weights),
        }
    }
}

/// What turns the windows of tiles in EXL3 into their levels.
struct LevelDecoder {
    bits: Bits,
    /// The factor's lower 16 bits and its upper.
    factor: [__m512i; 2],
}

impl LevelDecoder {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn of(bits: Bits) -> Self {
        let [a, b, c, d] = exl3::FACTOR.to_le_bytes();
        let half = |half| _mm512_set1_epi16(i16::from_le_bytes(half));
        Self {
            bits,
            factor: [half([a, b]), half([c, d])],
        }
    }

    /// Fills `windows` with those of run `run` of two rows of `tiles`, a tile of the lower after that above it.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn extract(&self, tiles: &[u8], run: usize, windows: &mut Room) {
        let bytes = self.bits.tile_bytes();
        let (places, held) = (&PAIRS[self.bits.index()], held(bytes));
        for (tile, windows) in of_run(tiles, run, bytes).zip(windows.as_chunks_mut().0) {
            places.extract(tile, held, windows);
        }
    }

    /// Fills `levels` with those of `windows`.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn decode(&self, windows: &Room, levels: &mut Vectors<[__m512i; 2]>) {
        let levels = levels.as_flattened_mut().iter_mut();
        for (levels, windows) in levels.zip(windows.as_chunks::<2>().0) {
            *levels = [self.levels(windows[0]), self.levels(windows[1])];
        }
    }

    /// The sums of the bytes of the products of `windows` with the factor.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn levels(&self, windows: __m512i) -> __m512i {
        let [low, high] = self.factor;
        let lower = _mm512_mullo_epi16(windows, low);
        let carried = _mm512_mulhi_epu16(windows, low);
        let upper = _mm512_add_epi16(carried, _mm512_mullo_epi16(windows, high));
        let byte = _mm512_set1_epi16(0xFF);
        let even = _mm512_add_epi16(_mm512_and_si512(lower, byte), _mm512_and_si512(upper, byte));
        let odd = _mm512_add_epi16(_mm512_srli_epi16::<8>(lower), _mm512_srli_epi16::<8>(upper));
        _mm512_add_epi16(even, odd)
    }
}

/// What turns the windows of tiles at a rate into weights.
struct Decoder {
    rate: Rate,
    windows: &'static Windows<VECTORS>,
    /// The factor's lower 16 bits and its upper.
    factor: [__m512i; 2],
    /// The bits of the lower and the upper half of each weight, but their signs.
    masks: [[__m512i; 2]; 2],
}

impl Decoder {
    #[target_feature(enable = "avx512f,avx512bw")]
    fn of(rate: Rate) -> Self {
        let Codebook {
            factor,
            turn,
            masks: [first, second],
        } = *rate.codebook();
        let halves = |bits: u32| {
            let [a, b, c, d] = bits.to_le_bytes();
            [[a, b], [c, d]].map(|half| _mm512_set1_epi16(i16::from_le_bytes(half)))
        };
        // The halves of a weight are summed, so half a turn is a swap of its mask's halves.
        let masks = [first, second.rotate_right(turn - 3)];
        Self {
            rate,
            windows: &WINDOWS[rate.index()],
            factor: halves(factor),
            masks: masks.map(|mask| halves(mask & 0x7FFF_7FFF)),
        }
    }

    /// Fills `windows` with those of `tiles`, two rows of a run.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn extract(&self, tiles: &[u8], windows: &mut Room) {
        let bytes = self.rate.tile_bytes();
        let held = held(bytes);
        let tiles = tiles.chunks_exact(bytes);
        for (tile, windows) in tiles.zip(windows.as_chunks_mut().0) {
            self.windows.extract(tile, held, windows);
        }
    }

    /// Fills `weights` with the first of each of `windows` and the second, in units.
    #[inline(never)]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn decode(&self, windows: &Room, weights: &mut Vectors<[__m512i; 2]>) {
        let weights = weights.as_flattened_mut().iter_mut();
        for (weights, &windows) in weights.zip(windows) {
            *weights = self.weights(self.products(windows));
        }
    }

    /// The lower and the upper 16 bits of the products of `windows` with the codebook's factor.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn products(&self, windows: __m512i) -> [__m512i; 2] {
        let [low, high] = self.factor;
        let carried = _mm512_mulhi_epu16(windows, low);
        [
            _mm512_mullo_epi16(windows, low),
            _mm512_add_epi16(carried, _mm512_mullo_epi16(windows, high)),
        ]
    }

    /// The first weight and the second of the windows with the products `lower` and `upper`, in units.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn weights(&self, [lower, upper]: [__m512i; 2]) -> [__m512i; 2] {
        let turned = |x, y| _mm512_or_si512(_mm512_slli_epi16::<3>(x), _mm512_srli_epi16::<13>(y));
        let sum = |[a, b]: [__m512i; 2], [of_a, of_b]: [__m512i; 2]| {
            _mm512_add_epi16(units(a, of_a), units(b, of_b))
        };
        let [first, second] = self.masks;
        [
            sum([lower, upper], first),
            sum([turned(lower, upper), turned(upper, lower)], second),
        ]
    }
}

/// The first half of a token's `inputs` for a tile, and the second, each four times.
#[inline]
#[target_feature(enable = "avx512f")]
fn halves(inputs: &[i16; SIDE]) -> [__m512i; 2] {
    let (halves, _) = inputs.as_chunks::<8>();
    // SAFETY: each half holds the 16 bytes read.
    let half = |half: &[i16; 8]| unsafe { _mm_loadu_si128(half.as_ptr().cast()) };
    [0, 1].map(|at| _mm512_broadcast_i32x4(half(&halves[at])))
}

/// The f16 in `bits`, whose bits but the sign are under `mask`, in units of the least f16.
#[inline]
#[target_feature(enable = "avx512f,avx512bw")]
fn units(bits: __m512i, mask: __m512i) -> __m512i {
    // Exponents are at most 3: magnitudes count units up to 2048, then twos, and fours once those reach 4096.
    let magnitude = _mm512_and_si512(bits, mask);
    let above = |x, bound| _mm512_subs_epu16(x, _mm512_set1_epi16(bound));
    let twos = _mm512_add_epi16(magnitude, above(magnitude, 2048));
    let fours = _mm512_add_epi16(twos, above(twos, 4096));
    let negative = _mm512_movepi16_mask(bits);
    _mm512_mask_sub_epi16(fours, negative, _mm512_setzero_si512(), fours)
}

/// Rounds a `run` of a token for a matrix in `code` into `values` and gives its scale.
#[target_feature(enable = "avx512f,avx512dq")]
pub(super) fn rounded(code: Code, run: &[f32; TURNED], values: &mut [i16; TURNED]) -> f32 {
    // SAFETY: the values are as many as the vector holds.
    let load = |x: &[f32; SIDE]| unsafe { _mm512_loadu_ps(x.as_ptr()) };
    let sizes = _mm512_castsi512_ps(_mm512_set1_epi32(i32::MAX));
    let vectors = run.as_chunks::<SIDE>().0;
    let most = vectors.iter().fold(_mm512_setzero_ps(), |most, x| {
        _mm512_max_ps(_mm512_and_ps(sizes, load(x)), most)
    });
    let mut lanes = [0.0; SIDE];
    // SAFETY: the lanes are as many as the vector holds.
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), most) };
    let largest = lanes.into_iter().fold(0.0, f32::max);
    let inverse = _mm512_set1_ps(inverse(code, largest));
    #[expect(clippy::cast_possible_truncation, reason = "under 16")]
    let places = code.places().map(|place| place as u32);
    // SAFETY: the places are as many as the vector holds.
    let order = unsafe { _mm512_loadu_si512(places.as_ptr().cast()) };
    for (inputs, values) in vectors.iter().zip(values.as_chunks_mut::<SIDE>().0) {
        let rounded = _mm512_cvtps_epi32(_mm512_mul_ps(load(inputs), inverse));
        let lined = _mm512_cvtsepi32_epi16(_mm512_permutexvar_epi32(order, rounded));
        // SAFETY: the values are as many as the vector holds.
        unsafe { _mm256_storeu_si256(values.as_mut_ptr().cast(), lined) };
    }
    largest / code.largest()
}
