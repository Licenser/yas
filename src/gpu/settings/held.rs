//! Settings that a run holds at other values than yas's code, to time what those are worth on a card.

#[cfg(test)]
mod tests;

use super::{Setting, of};
use crate::gpu::Gpu;
use serde::de::IntoDeserializer;
use serde::de::value::Error as NoName;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// A setting held at another value than that of yas's code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Held {
    pub setting: Setting,
    pub at: At,
}

/// Where a setting is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum At {
    /// Where no launch takes what it is about.
    Off,
    /// At the count that its [value](super::Value) names: tokens, blocks, warps or products.
    Count(u32),
}

/// What a setting can be held at on a card.
#[derive(Clone, Copy, Debug)]
pub struct Trials {
    /// The values to time on a card that it was not timed on.
    pub worth: &'static [At],
    /// The least and the most that its count can be, if it has one.
    within: Option<[u32; 2]>,
}

/// Why a text holds no setting at a value.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HeldError {
    #[error("not of the form `setting=value`")]
    Form,
    #[error("there is no setting `{0}`")]
    Setting(String),
    #[error("yas times `{0}` on the card itself")]
    Timed(String),
    #[error("`{setting}` takes {takes}")]
    Value { setting: String, takes: String },
}

impl At {
    /// Its count, or `off`.
    pub(crate) const fn count_or(self, off: u32) -> u32 {
        match self {
            Self::Off => off,
            Self::Count(count) => count,
        }
    }
}

impl fmt::Display for At {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Count(count) => count.fmt(f),
        }
    }
}

impl fmt::Display for Held {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.setting.serialize(&mut *f)?;
        write!(f, "={}", self.at)
    }
}

impl FromStr for Held {
    type Err = HeldError;

    fn from_str(text: &str) -> Result<Self, HeldError> {
        let (name, value) = text.split_once('=').ok_or(HeldError::Form)?;
        let named: Result<_, NoName> = Setting::deserialize(name.into_deserializer());
        let setting = named.map_err(|_| HeldError::Setting(name.to_owned()))?;
        let trials = (setting.trials()).ok_or_else(|| HeldError::Timed(name.to_owned()))?;
        let at = match value {
            "off" => Some(At::Off),
            count => count.parse().ok().map(At::Count),
        };
        let at = at.filter(|&at| trials.allow(at));
        let at = at.ok_or_else(|| HeldError::Value {
            setting: name.to_owned(),
            takes: trials.to_string(),
        })?;
        Ok(Self { setting, at })
    }
}

impl Trials {
    /// Whether its setting can be held at `at`.
    fn allow(&self, at: At) -> bool {
        match at {
            At::Off => self.worth.contains(&At::Off),
            At::Count(count) => {
                (self.within).is_some_and(|[least, most]| (least..=most).contains(&count))
            }
        }
    }
}

impl fmt::Display for Trials {
    /// The values that its setting can be held at.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let off = self.allow(At::Off);
        match self.within {
            Some([least, most]) => {
                let off = if off { "off or " } else { "" };
                write!(f, "{off}a count from {least} to {most}")
            }
            None if off => f.write_str("off"),
            None => f.write_str("no other value"),
        }
    }
}

impl Setting {
    /// What it can be held at, none where yas times its ways on each card, as a [`Choice`](crate::gpu::Choice) of the
    /// launches it is for.
    #[must_use]
    pub const fn trials(self) -> Option<Trials> {
        use At::{Count, Off};
        let (worth, within): (&'static [At], _) = match self {
            Self::DecodeAMatrixToF16Once => (
                &[Count(256), Count(512), Count(2048), Off],
                Some([96, 1 << 20]),
            ),
            Self::MultiplyFloatsInTiles => (&[Count(768), Count(3072), Off], Some([64, 1 << 20])),
            Self::TilesOfFloatsAMultiprocessor => (&[Count(2), Count(4)], Some([1, 64])),
            Self::DecodeStqMatricesOnce => {
                (&[Count(16), Count(32), Count(128), Off], Some([1, 1 << 20]))
            }
            // More blocks take GPU memory that passes do not count.
            Self::SplitAMatrixByColumns => (&[Count(24), Off], Some([1, 48])),
            Self::LeastWarpsOfSpreadRows => (&[Count(1), Count(4), Count(16)], Some([1, 24])),
            Self::BlocksOfPicksBesideLongerWork => (&[Count(1), Count(2), Count(4)], Some([1, 4])),
            Self::IndexScoresABlock => (&[], None),
            Self::IndexScoresATokenAtATime => {
                (&[Off, Count(4), Count(16), Count(32)], Some([1, 64]))
            }
            Self::PickIndexKeysFromF16Scores => (&[Off, Count(2), Count(17)], Some([1, 1 << 20])),
            Self::AttendOverSharedRows => (&[Off, Count(1), Count(2), Count(6)], Some([1, 16])),
            Self::AttendWithQueriesInRegisters => {
                (&[Off, Count(0), Count(2), Count(8)], Some([0, 64]))
            }
            // A pass that can be taken back in parts steps through up to 16 tokens.
            Self::DeltaNetInChunks => (&[Off, Count(17), Count(48)], Some([17, 1 << 20])),
            // The kernels have room for 7.
            Self::TakeADeltaNetBackInTheNextScan => (&[Off, Count(3), Count(7)], Some([1, 7])),
            Self::StartKernelsBesideThoseBefore => (&[Off, Count(0), Count(4)], Some([0, 64])),
            Self::AttendWithEightHeadsAKey
            | Self::AttendInWideTiles
            | Self::ScoreWideIndexKeysInTiles
            | Self::UpdateGraphsOfCapturedWork
            | Self::RunAllForkedWorkAside => (&[Off], None),
            Self::MultiplyFloatTilesInF16WhereAllowed
            | Self::MultiplyInFp8WhereAllowed
            | Self::MultiplyFloatTilesInFp8WhereAllowed
            | Self::MultiplyLevelsInF32Tiles
            | Self::SeveralFloatRowsAWarp
            | Self::FloatRowsWithATokenABlock
            | Self::FloatRowsTokensABlock
            | Self::OneTokensFloatRowsInHalfBlocks
            | Self::OneTokensFloatRowsLoadedAhead
            | Self::PartsOfASplitMatrixInTurn
            | Self::TokenTilesAGroup
            | Self::MostWarpsOfSpreadRows
            | Self::ReadARepeatedPickOnce
            | Self::PickedRowsAWarpEach
            | Self::PickedRowsAWarpEachWithIdleLanes
            | Self::PackedPickedRowsOfTwiceTheThreads
            | Self::LoadPackedPickedRowsFourWordsAtATime
            | Self::PackedPickedRowsOfOneTokenAsOfSeveral
            | Self::SpreadPickedRows
            | Self::SpreadPickedRowsOfFourLanes
            | Self::MixedPickedRowsOfFourLanes
            | Self::ExpertsOfFewTokensInInt8
            | Self::ExpertsOfFewTokensInF16
            | Self::ExpertsOfFewTokensBeforeSpreadRows
            | Self::WriteStreamsBeforeTheirOneRead
            | Self::ShareATokensStreamsAmongBlocks
            | Self::ReadStreamsInOneLaunch
            | Self::ReadStreamsByColumns
            | Self::ReadFourTokensStreamsAtATime
            | Self::RouteAsStreamsAreRead
            | Self::WriteASummedOutputAsStreamsAreRead
            | Self::WriteOneTokensPartsAsStreamsAreRead
            | Self::RoundManyTokensStreamsAsTheyAreRead
            | Self::ReadAllTokensStreamsAtOnce
            | Self::RouteManyTokensFromF16Logits => return None,
        };
        Some(Trials { worth, within })
    }
}

impl Gpu {
    /// Whether its kernels go by `setting`.
    #[must_use]
    pub fn goes_by(&self, setting: Setting) -> bool {
        let own = of(self.architecture.backend(self.own));
        own.iter().any(|fixed| fixed.setting == setting)
    }
}
