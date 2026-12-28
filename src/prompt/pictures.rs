//! The pictures in a prompt: how they get there from a request, and which its tokens stand for. Every picture's tokens
//! have the same id, so those alone do not tell which it is.

#[cfg(test)]
pub(crate) mod tests;

use crate::lookup::given::{Breaks, Grid};
use crate::openai::ImageUrl;
use crate::tokens::{PictureTokens, Position, TokenId};
use crate::vision::config::Config;
use crate::vision::patches::Patches;
use crate::vision::picture::{Picture, PictureError};
use base64::alphabet::STANDARD;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use base64::{DecodeError, Engine};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::HashMap;
use std::iter;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// The base64 of `data:` URLs, which some clients end without its padding.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &STANDARD,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// The most pictures whose sizes are remembered at a time.
const REMEMBERED: usize = 4096;

/// Why the model cannot be shown the pictures of a conversation.
#[derive(Debug, thiserror::Error)]
pub enum ShowError {
    #[error("the model cannot be shown pictures: it was loaded without an image encoder")]
    NoEncoder,
    #[error(
        "a picture's `url` must hold its file in base64, as `data:image/png;base64,...`: yas loads none from elsewhere"
    )]
    Url,
    #[error("the base64 of a picture cannot be read: {0}")]
    Base64(#[from] DecodeError),
    #[error(transparent)]
    Picture(#[from] PictureError),
    #[error(
        "the conversation has {pictures} pictures, but its prompt has the token of one {written} times: \
         a message's text may not hold that token, and the chat template must write it once for each"
    )]
    Written { pictures: usize, written: usize },
}

/// Tells a picture from others: the SHA-256 of its file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PictureId(pub [u8; 32]);

/// How a model is shown pictures.
#[derive(Debug)]
pub struct Sight {
    /// The settings of the encoder that makes the rows of their tokens.
    encoder: Config,
    tokens: PictureTokens,
    /// The tokens of the pictures decoded before: a conversation sends its pictures again with each request.
    decoded: Mutex<HashMap<PictureId, Grid>>,
}

/// A picture that a prompt shows.
#[derive(Debug, PartialEq, Eq)]
pub struct Shown {
    pub id: PictureId,
    /// How its tokens lie in it.
    pub grid: Grid,
    file: Vec<u8>,
    /// What an encoder reads of it, unless it was decoded before.
    patches: Option<Patches>,
}

impl Sight {
    /// Pictures shown by an encoder with the settings `encoder` to a model that has `tokens` for one.
    #[must_use]
    pub fn new(encoder: Config, tokens: PictureTokens) -> Self {
        Self {
            encoder,
            tokens,
            decoded: Mutex::default(),
        }
    }

    /// The tokens that a picture has beside those of its rows: those the encoder learned rows for, or the model's own.
    const fn breaks(&self) -> Breaks {
        if self.encoder.parts.marked {
            Breaks::Given
        } else if self.tokens.ends.is_some() {
            Breaks::Embedded
        } else {
            Breaks::None
        }
    }

    /// The picture that `image` holds, cut into patches where it was not before: the model has most likely read
    /// the others.
    ///
    /// # Errors
    ///
    /// [`ShowError`] when it holds no picture that the encoder takes.
    pub fn look(&self, image: &ImageUrl) -> Result<Shown, ShowError> {
        let file = file(&image.url)?;
        let id = PictureId(Sha256::digest(&file).into());
        let decoded = || self.decoded.lock().unwrap_or_else(PoisonError::into_inner);
        let before = decoded().get(&id).copied();
        let (grid, patches) = if let Some(grid) = before {
            (grid, None)
        } else {
            let patches = Patches::of(&Picture::decode(&file)?, &self.encoder)?;
            let grid = Grid {
                rows: patches.rows.div_ceil(self.encoder.merge),
                columns: patches.columns.div_ceil(self.encoder.merge),
                breaks: self.breaks(),
            };
            let mut decoded = decoded();
            if decoded.len() == REMEMBERED {
                decoded.clear();
            }
            decoded.insert(id, grid);
            (grid, Some(patches))
        };
        Ok(Shown {
            id,
            grid,
            file,
            patches,
        })
    }

    /// A prompt's `tokens` with all those of a picture where the template wrote the one for its rows, once for each of
    /// `shown`, and where the pictures are then.
    ///
    /// # Errors
    ///
    /// [`ShowError::Written`] when the prompt does not have the token as often as there are pictures.
    pub fn place(
        &self,
        tokens: &[TokenId],
        shown: &[Shown],
    ) -> Result<(Vec<TokenId>, Pictures), ShowError> {
        let PictureTokens { row, ends } = self.tokens;
        let written = tokens.iter().filter(|&&token| token == row).count();
        if written != shown.len() {
            return Err(ShowError::Written {
                pictures: shown.len(),
                written,
            });
        }
        let more: usize = shown.iter().map(|shown| shown.grid.tokens()).sum();
        let (mut placed, mut pictures) =
            (Vec::with_capacity(tokens.len() + more), Pictures::default());
        let mut parts = tokens.split(|&token| token == row);
        placed.extend_from_slice(parts.next().unwrap_or_default());
        for (shown, after) in shown.iter().zip(parts) {
            let start = Position::after(placed.len());
            match ends.filter(|_| shown.grid.breaks == Breaks::Embedded) {
                Some(ends) => {
                    for left in (0..shown.grid.rows).rev() {
                        placed.extend(iter::repeat_n(row, shown.grid.columns));
                        placed.push(if left > 0 { ends.line } else { ends.picture });
                    }
                }
                None => placed.extend(iter::repeat_n(row, shown.grid.tokens())),
            }
            pictures.put(start..Position::after(placed.len()), shown.id);
            placed.extend_from_slice(after);
        }
        Ok((placed, pictures))
    }
}

impl Shown {
    /// What the encoder with the settings `encoder` reads of it.
    ///
    /// # Panics
    ///
    /// When that is not the one it was looked at for, which can then refuse it.
    #[must_use]
    pub fn patches(&self, encoder: &Config) -> Cow<'_, Patches> {
        let again = || {
            let patches = Patches::of(&Picture::decode(&self.file)?, encoder)?;
            Ok::<_, PictureError>(Cow::Owned(patches))
        };
        let patches = self.patches.as_ref().map(Cow::Borrowed);
        patches.unwrap_or_else(|| again().expect("a picture that was decoded before"))
    }
}

/// The file that a `data:` URL holds in base64.
fn file(url: &str) -> Result<Vec<u8>, ShowError> {
    let data = url
        .strip_prefix("data:")
        .and_then(|url| url.split_once(','));
    let (kind, data) = data.ok_or(ShowError::Url)?;
    if !kind.ends_with(";base64") {
        return Err(ShowError::Url);
    }
    Ok(BASE64.decode(data)?)
}

/// The pictures in a prompt, earliest first, each by the positions of its tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pictures(Vec<(Range<Position>, PictureId)>);

impl Pictures {
    /// Has the tokens at the positions `at` stand for `picture`.
    ///
    /// # Panics
    ///
    /// When there are no positions, or they do not follow those of the pictures before.
    pub fn put(&mut self, at: Range<Position>, picture: PictureId) {
        assert!(!at.is_empty(), "a picture of a token or more");
        let last = self.0.last().map_or(Position(0), |(before, _)| before.end);
        assert!(last <= at.start, "pictures in the order of their positions");
        self.0.push((at, picture));
    }

    /// Where the tokens of each are, earliest first.
    pub fn places(&self) -> impl Iterator<Item = Range<Position>> {
        self.0.iter().map(|(at, _)| at.clone())
    }

    /// How many of the first `tokens` tokens, alike in a prompt with these pictures and one with those of
    /// `other`, stand for the same in both.
    #[must_use]
    pub fn shared(&self, other: &Self, tokens: usize) -> usize {
        let alike = (self.0.iter().zip(&other.0))
            .take_while(|(one, other)| one == other)
            .count();
        let parting = [self, other].map(|pictures| pictures.0.get(alike));
        (parting.into_iter().flatten())
            .map(|(at, _)| at.start.0 as usize)
            .fold(tokens, usize::min)
    }
}
