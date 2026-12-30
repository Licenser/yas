//! What each place holds of the experts, their copies in slower places among it.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::stats::ExpertCount;

/// What a place holds of all layers' experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contents {
    /// The experts there that a faster place holds too.
    pub copies: ExpertCount,
    /// The bytes of all experts there.
    pub bytes: Bytes,
}

/// What each of `places` places holds and, as the last, the disk, which counts the experts that it alone holds.
/// Each of `experts` comes with its bytes and whether each place holds it, the fastest first.
pub(super) fn contents<Lies: Iterator<Item = bool>>(
    places: usize,
    experts: impl Iterator<Item = (Bytes, Lies)>,
) -> Vec<Contents> {
    let mut held = vec![Contents::default(); places + 1];
    for (bytes, lies) in experts {
        let mut faster = false;
        for (place, _) in held.iter_mut().zip(lies).filter(|(_, here)| *here) {
            place.copies.0 += usize::from(faster);
            place.bytes.0 += bytes.0;
            faster = true;
        }
        if !faster {
            held[places].bytes.0 += bytes.0;
        }
    }
    held
}
