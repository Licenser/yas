//! The instruction sets that the kernels of the CPU are compiled for, and which of them this CPU runs.

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::LazyLock;
use std::time::Duration;

/// An instruction set that each kernel of the CPU names a form for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionSet {
    /// What every CPU of the architecture runs.
    Portable,
    #[cfg(target_arch = "x86_64")]
    X86(X86),
}

/// The sets of x86 that not every CPU of it runs.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86 {
    /// SSSE3 and SSE4.1: sums of the products of bytes, and lookups of bytes, in vectors of 16 bytes.
    Sse41,
    /// [`X86::Sse41`] and AVX: vectors of 32 bytes of floats.
    Avx,
    /// [`X86::Avx`] and F16C, which turns f16 into f32.
    AvxF16c,
    /// [`X86::AvxF16c`] and FMA: a product added in one rounding.
    AvxFma,
    /// [`X86::AvxFma`] and AVX2: vectors of 32 bytes of integers.
    Avx2,
    /// [`X86::Avx2`] and sums of the products of bytes and words in one step, in vectors of 32 bytes.
    AvxVnni,
    /// [`X86::Avx2`] and vectors of 64 bytes of any integers: the parts F, BW, DQ and VL, which every core for servers
    /// has from Skylake on, and Zen from the fourth.
    Avx512,
    /// [`X86::Avx512`] and sums as those of [`X86::AvxVnni`] in vectors of 64 bytes.
    Avx512Vnni,
    /// [`X86::Avx512Vnni`] and lookups of bytes in tables of 64 (VBMI).
    Avx512Vbmi,
}

impl InstructionSet {
    /// Every set, the plainest first.
    pub const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Sse41),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::AvxF16c),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::AvxFma),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx2),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::AvxVnni),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx512),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx512Vnni),
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx512Vbmi),
    ];

    /// Whether this CPU runs it.
    fn runs(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Self::X86(set) => set.runs(),
        }
    }

    /// Whether every kernel has a form for it that outruns those of the sets before.
    fn outruns_earlier(self) -> bool {
        match self {
            Self::Portable => false,
            #[cfg(target_arch = "x86_64")]
            Self::X86(set) => set == X86::Avx2,
        }
    }
}

/// Where the sets worth timing begin among `sets`, the plainest first.
fn first_choice(mut sets: impl Iterator<Item = InstructionSet>) -> usize {
    sets.position(InstructionSet::outruns_earlier).unwrap_or(0)
}

#[cfg(target_arch = "x86_64")]
impl X86 {
    fn runs(self) -> bool {
        use std::arch::is_x86_feature_detected as has;
        match self {
            Self::Sse41 => has!("ssse3") && has!("sse4.1"),
            Self::Avx => Self::Sse41.runs() && has!("avx"),
            Self::AvxF16c => Self::Avx.runs() && has!("f16c"),
            Self::AvxFma => Self::AvxF16c.runs() && has!("fma"),
            Self::Avx2 => Self::AvxFma.runs() && has!("avx2"),
            Self::AvxVnni => Self::Avx2.runs() && has!("avxvnni"),
            Self::Avx512 => {
                let parts = has!("avx512f") && has!("avx512bw") && has!("avx512dq");
                Self::Avx2.runs() && parts && has!("avx512vl")
            }
            Self::Avx512Vnni => Self::Avx512.runs() && has!("avx512vnni"),
            Self::Avx512Vbmi => Self::Avx512Vnni.runs() && has!("avx512vbmi"),
        }
    }
}

impl fmt::Display for InstructionSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Portable => "portable code",
            #[cfg(target_arch = "x86_64")]
            Self::X86(set) => match set {
                X86::Sse41 => "SSE4.1",
                X86::Avx => "AVX",
                X86::AvxF16c => "AVX with F16C",
                X86::AvxFma => "AVX with F16C and FMA",
                X86::Avx2 => "AVX2",
                X86::AvxVnni => "AVX-VNNI",
                X86::Avx512 => "AVX-512",
                X86::Avx512Vnni => "AVX-512 with VNNI",
                X86::Avx512Vbmi => "AVX-512 with VNNI and VBMI",
            },
        })
    }
}

/// An instruction set that this CPU runs, so that code compiled for it may be called.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Runnable(InstructionSet);

/// The sets of this CPU, the plainest first.
static RUNNABLE: LazyLock<Vec<Runnable>> = LazyLock::new(|| {
    let all = InstructionSet::ALL.iter().copied();
    all.filter(|set| set.runs()).map(Runnable).collect()
});

impl Runnable {
    /// The sets that this CPU runs, the plainest first.
    #[cfg(test)]
    pub(crate) fn all() -> &'static [Self] {
        &RUNNABLE
    }

    /// The latest set that this CPU runs.
    pub(crate) fn latest() -> Self {
        *RUNNABLE.last().expect("a set that every CPU runs")
    }

    /// The sets of which the quickest is to be found: from AVX2 on, or all of a CPU without it.
    pub(crate) fn choices() -> &'static [Self] {
        &RUNNABLE[first_choice(RUNNABLE.iter().map(|on| on.set()))..]
    }

    /// The forms of a kernel among the [`choices`](Self::choices), where `form` gives one for a set.
    pub(crate) fn forms<K>(form: impl Fn(Self) -> Option<K>) -> Vec<(InstructionSet, K)> {
        let sets = Self::choices().iter();
        sets.filter_map(|&on| Some((on.set(), form(on)?))).collect()
    }

    /// How long a kernel goes before it is timed: a CPU that lowers its clock for vectors of 64 bytes takes most of a
    /// millisecond to raise it again.
    pub(crate) fn settled() -> Duration {
        match Self::latest().set() {
            InstructionSet::Portable => Duration::ZERO,
            #[cfg(target_arch = "x86_64")]
            InstructionSet::X86(set) => match set {
                X86::Avx512 | X86::Avx512Vnni | X86::Avx512Vbmi => Duration::from_millis(1),
                X86::Sse41 | X86::Avx | X86::AvxF16c | X86::AvxFma | X86::Avx2 | X86::AvxVnni => {
                    Duration::ZERO
                }
            },
        }
    }

    pub(crate) fn set(self) -> InstructionSet {
        self.0
    }
}

/// Logs which instruction sets the kernels of the CPU run in.
pub(crate) fn tell() {
    let names: Vec<_> = (Runnable::choices().iter())
        .map(|on| on.set().to_string())
        .collect();
    if let [only] = &names[..] {
        tracing::info!("the CPU's kernels run in {only}");
    } else {
        let names = names.join(", ");
        tracing::info!("the CPU's kernels run each in the quickest of {names}");
    }
}
