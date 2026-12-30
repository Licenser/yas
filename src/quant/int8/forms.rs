//! The forms of the integer products, of which the quickest on this CPU is taken for each count of tokens.

use super::{BLOCK, GROUP, Product, Q8Token, native};
#[cfg(target_arch = "x86_64")]
use super::{avx_vnni, avx2, avx512, sse41};
#[cfg(target_arch = "x86_64")]
use crate::instructions::X86;
use crate::instructions::{InstructionSet, Runnable};
use crate::quant::WeightType;
use crate::quickest;
use crate::quickest::host::HostKernel;
use crate::tokens::TokenCount;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::cell::LazyCell;
use std::fmt;
use std::hint::black_box;
use std::sync::OnceLock;

/// The integer products for rows of a type.
#[derive(Clone, Copy, Debug)]
pub struct Products(WeightType);

/// The tokens whose sums stay in 16 registers beside the weights; the 32 of AVX-512 hold those of 16 tokens.
#[cfg(target_arch = "x86_64")]
const FEW: usize = GROUP / 2;

/// An integer product and how many tokens it takes at once, which share the decoded weights.
#[derive(Clone, Copy, Debug)]
pub struct Grouped {
    product: Product,
    at_once: usize,
}

impl Grouped {
    /// Fills `out` with the products of `row` with each of `tokens`.
    pub fn multiply(self, row: &[u8], tokens: &[Q8Token], out: &mut [f32]) {
        // More than GROUP tokens are split by the product itself.
        if self.at_once >= GROUP || tokens.len() <= self.at_once {
            return (self.product)(row, tokens, out);
        }
        let groups = tokens.chunks(self.at_once);
        for (tokens, out) in groups.zip(out.chunks_mut(self.at_once)) {
            (self.product)(row, tokens, out);
        }
    }
}

/// A form of the integer product for rows of a type.
#[derive(Clone, Copy)]
pub(super) struct Form {
    pub(super) set: InstructionSet,
    pub(super) grouped: Grouped,
}

impl fmt::Display for Form {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} by {}", self.set, self.grouped.at_once)
    }
}

/// The counts of tokens that are timed, each for those between the same powers of two, and the last for all from it on.
const COUNTS: [usize; 5] = [1, 3, 6, 12, 16];

/// The quickest form here, by the type of the rows and the count of tokens.
static QUICKEST: [[OnceLock<Grouped>; COUNTS.len()]; WeightType::ALL.len()] =
    [const { [const { OnceLock::new() }; COUNTS.len()] }; WeightType::ALL.len()];

/// The integer products for rows of `kind`, if they hold levels: in vectors where the CPU has them.
#[must_use]
pub fn product(kind: WeightType) -> Option<Products> {
    native::product(kind).map(|_| Products(kind))
}

impl Products {
    /// The quickest product here for `tokens` tokens. The first call for a count like it times the forms.
    #[must_use]
    pub fn quickest(self, tokens: TokenCount) -> Grouped {
        let power = tokens.0.checked_ilog2().unwrap_or(0) as usize;
        let power = power.min(COUNTS.len() - 1);
        *QUICKEST[self.0 as usize][power].get_or_init(|| quickest(self.0, COUNTS[power]))
    }

    /// Times the forms for the counts of tokens that did not come yet.
    pub(crate) fn time(self) {
        for count in COUNTS {
            let _ = self.quickest(TokenCount::of(count));
        }
    }
}

/// The forms of the product for rows of `kind` that are compiled for a set of this CPU, but for those that take `count`
/// tokens just as another does.
pub(super) fn forms(on: Runnable, kind: WeightType, count: usize) -> impl Iterator<Item = Form> {
    // How many tokens each takes at once, and from how many on that makes a difference.
    #[cfg(target_arch = "x86_64")]
    let few = |product| [(FEW, 1, product), (GROUP, FEW + 1, product)];
    #[cfg(target_arch = "x86_64")]
    let many = |product, sixteens| [(GROUP, 1, product), (2 * GROUP, 2 * GROUP, sixteens)];
    let set = on.set();
    let products = match set {
        InstructionSet::Portable => [(GROUP, 1, native::product(kind)), (GROUP, 1, None)],
        #[cfg(target_arch = "x86_64")]
        InstructionSet::X86(set) => match set {
            X86::Sse41 => few(sse41::product(kind)),
            X86::Avx | X86::AvxF16c | X86::AvxFma => few(None),
            X86::Avx2 => few(avx2::product(kind)),
            // TODO: offer these on CPUs with AVX-512 and VNNI too, whose clock may stay higher with them.
            X86::AvxVnni => few(avx_vnni::product(kind)),
            X86::Avx512 => many(avx512::plain::product(kind), avx512::plain::sixteens(kind)),
            X86::Avx512Vnni => many(avx512::vnni::product(kind), avx512::vnni::sixteens(kind)),
            X86::Avx512Vbmi => many(avx512::vbmi::product(kind), avx512::vbmi::sixteens(kind)),
        },
    };
    products
        .into_iter()
        .filter_map(move |(at_once, from, product)| {
            let product = product.filter(|_| count >= from)?;
            let grouped = Grouped { product, at_once };
            Some(Form { set, grouped })
        })
}

/// The quickest form here for rows of `kind` with `count` tokens, by the times of a few rows.
fn quickest(kind: WeightType, count: usize) -> Grouped {
    // Values in a row, as many as models have inputs, and rows, enough for a watch to tell the forms apart.
    const COLS: usize = 16 * BLOCK;
    const ROWS: usize = 16;
    let sets = Runnable::choices().iter();
    let forms = sets.flat_map(|on| forms(*on, kind, count));
    let forms: Vec<_> = forms.map(|form| (form, form.grouped)).collect();
    let rows_and_tokens = LazyCell::new(|| {
        let mut rng = StdRng::seed_from_u64(0);
        let layout = kind.format().layout();
        let row_bytes = COLS / layout.block * layout.bytes;
        let rows: Vec<u8> = (0..ROWS * row_bytes).map(|_| rng.random()).collect();
        let mut token = || {
            let values: Vec<f32> = (0..COLS).map(|_| rng.random_range(-1.0..1.0)).collect();
            Q8Token::of(kind, &values)
        };
        let tokens: Vec<Q8Token> = (0..count).map(|_| token()).collect();
        (rows, tokens)
    });
    let mut out = vec![0.0; count];
    let kernel = HostKernel::Products {
        weights: kind,
        tokens: TokenCount::of(count),
    };
    quickest::raced(kernel, &forms, |form| {
        let (rows, tokens) = &*rows_and_tokens;
        for row in rows.chunks_exact(rows.len() / ROWS) {
            form.multiply(row, tokens, black_box(&mut out));
        }
    })
}
