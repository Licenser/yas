//! The instruction sets that the kernels of the CPU are compiled for, and which of them this CPU runs.

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::LazyLock;

/// An instruction set that each kernel of the CPU names a form for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstructionSet {
    /// What every CPU of the architecture runs.
    Portable,
    #[cfg(target_arch = "x86_64")]
    X86(X86),
}

/// The sets of x86 with vectors of 32 bytes and more.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86 {
    /// AVX2, FMA and F16C.
    Avx2,
}

impl InstructionSet {
    /// Every set, the plainest first.
    pub const ALL: &[Self] = &[
        Self::Portable,
        #[cfg(target_arch = "x86_64")]
        Self::X86(X86::Avx2),
    ];

    /// Whether this CPU runs it.
    fn runs(self) -> bool {
        match self {
            Self::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Self::X86(set) => set.runs(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl X86 {
    fn runs(self) -> bool {
        use std::arch::is_x86_feature_detected as has;
        match self {
            Self::Avx2 => has!("avx2") && has!("fma") && has!("f16c"),
        }
    }
}

impl fmt::Display for InstructionSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Portable => "portable code",
            #[cfg(target_arch = "x86_64")]
            Self::X86(X86::Avx2) => "AVX2",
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

    pub(crate) fn set(self) -> InstructionSet {
        self.0
    }
}

/// Logs which instruction set the kernels of the CPU run in.
pub(crate) fn tell() {
    match Runnable::latest().set() {
        InstructionSet::Portable => {
            tracing::warn!(
                "no kernel is written for this CPU's vectors: its work runs in portable code"
            );
        }
        #[cfg(target_arch = "x86_64")]
        set @ InstructionSet::X86(_) => tracing::info!("the CPU's kernels run in {set}"),
    }
}
