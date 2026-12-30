//! What each place holds of the experts: their copies in slower places, and what lies in memory lent to a card.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::stats::ExpertCount;
use serde::Serialize;

/// A number of slots for experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct SlotCount(pub usize);

/// The slots that a card has for good.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Slots {
    #[serde(rename = "slots")]
    pub count: SlotCount,
    /// The memory set aside for them.
    pub bytes: Bytes,
}

/// How an expert lies in a place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::experts) enum Lying {
    /// In memory that is the place's for good.
    Fixed,
    /// In memory lent to a card.
    Lent,
}

/// What lies in a card's slots.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Fixed {
    #[serde(flatten)]
    pub slots: Slots,
    /// How many of them hold an expert.
    pub experts: ExpertCount,
}

/// What lies in memory lent to a card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Lent {
    pub experts: ExpertCount,
    pub bytes: Bytes,
}

/// What a card holds, its copies among it, by whether the memory is its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct OnCard {
    pub fixed: Fixed,
    pub lent: Lent,
}

/// What a place holds of all layers' experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Contents {
    /// The experts there that a faster place holds too.
    pub copies: ExpertCount,
    /// The bytes of all experts there.
    pub bytes: Bytes,
    /// Of a card, how they lie there.
    pub card: Option<OnCard>,
}

impl Contents {
    /// A card with `slots`, none of them filled.
    fn of_card(slots: Slots) -> Self {
        let fixed = Fixed {
            slots,
            ..Fixed::default()
        };
        Self {
            card: Some(OnCard {
                fixed,
                ..OnCard::default()
            }),
            ..Self::default()
        }
    }

    /// Counts an expert of `bytes` in, which lies here as `lying` says.
    fn add(&mut self, bytes: Bytes, lying: Lying) {
        self.bytes.0 += bytes.0;
        match (&mut self.card, lying) {
            (Some(card), Lying::Fixed) => card.fixed.experts.0 += 1,
            (Some(card), Lying::Lent) => {
                card.lent.experts.0 += 1;
                card.lent.bytes.0 += bytes.0;
            }
            (None, _) => {}
        }
    }
}

/// What each card, with its slots in `cards`, holds, then memory, then the disk, which counts the experts that it
/// alone holds. Each of `experts` comes with its bytes and how it lies in each place before the disk, if it does.
pub(super) fn contents<Lies: Iterator<Item = Option<Lying>>>(
    cards: impl Iterator<Item = Slots>,
    experts: impl Iterator<Item = (Bytes, Lies)>,
) -> Vec<Contents> {
    let mut places: Vec<Contents> = cards.map(Contents::of_card).collect();
    places.push(Contents::default());
    let mut disk = Contents::default();
    for (bytes, lies) in experts {
        let mut faster = false;
        for (place, lying) in places.iter_mut().zip(lies) {
            if let Some(lying) = lying {
                place.copies.0 += usize::from(faster);
                place.add(bytes, lying);
                faster = true;
            }
        }
        if !faster {
            disk.bytes.0 += bytes.0;
        }
    }
    places.push(disk);
    places
}
