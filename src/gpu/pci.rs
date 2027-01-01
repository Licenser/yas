//! The graphics cards on the machine's PCI buses, whatever runs them, to tell which feature of yas
//! one needs.

#[cfg(test)]
mod tests;

use super::GpuError;
use std::fs;

/// The vendor of NVIDIA's cards.
pub(super) const NVIDIA: &str = "0x10de";

/// The vendor of AMD's cards.
pub(super) const AMD: &str = "0x1002";

/// The vendor of Intel's cards.
const INTEL: &str = "0x8086";

/// Where Intel's processors have their own graphics.
const INTEGRATED: &str = "0000:00:02.0";

/// A graphics card.
pub(super) struct Card {
    address: String,
    pub(super) vendor: String,
}

/// The machine's graphics cards, where the system lists them.
pub(super) fn cards() -> Option<Vec<Card>> {
    let devices = fs::read_dir("/sys/bus/pci/devices").ok()?;
    let cards = devices.flatten().filter_map(|device| {
        let read = |name| fs::read_to_string(device.path().join(name)).unwrap_or_default();
        read("class").starts_with("0x03").then(|| Card {
            address: device.file_name().to_string_lossy().into_owned(),
            vendor: read("vendor").trim().to_owned(),
        })
    });
    Some(cards.collect())
}

/// A maker of cards that a feature of yas runs.
#[derive(Clone, Copy)]
struct Maker {
    vendor: &'static str,
    name: &'static str,
    feature: &'static str,
    /// Whether the build has the feature.
    built: bool,
}

const MAKERS: [Maker; 3] = [
    Maker {
        vendor: NVIDIA,
        name: "NVIDIA",
        feature: "cuda",
        built: cfg!(feature = "cuda"),
    },
    // TODO: tell AMD's graphics in processors from its cards, which alone have a bridge of their own before them.
    Maker {
        vendor: AMD,
        name: "AMD",
        feature: "amd",
        built: cfg!(feature = "amd"),
    },
    Maker {
        vendor: INTEL,
        name: "Intel",
        feature: "arc",
        built: cfg!(feature = "arc"),
    },
];

/// The one of `makers` that made one of `cards` and whose feature the build leaves out.
fn left_out<'a>(cards: &[Card], makers: &'a [Maker]) -> Option<&'a Maker> {
    let made = |maker: &Maker, card: &Card| {
        card.vendor == maker.vendor && !(card.vendor == INTEL && card.address == INTEGRATED)
    };
    (makers.iter()).find(|maker| !maker.built && cards.iter().any(|card| made(maker, card)))
}

/// Why yas found no GPU: the feature that runs one of the machine's is left out, or it has none.
pub(super) fn no_device() -> GpuError {
    match left_out(&cards().unwrap_or_default(), &MAKERS) {
        Some(maker) => GpuError::LeftOut {
            maker: maker.name,
            feature: maker.feature,
        },
        None => GpuError::NoDevice,
    }
}
