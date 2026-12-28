use super::{BASE64, PictureId, Pictures, ShowError, Shown, Sight};
use crate::lookup::given::Grid;
use crate::openai::ImageUrl;
use crate::tokens::{LineEnds, PictureTokens, Position, TokenId};
use crate::vision::config::Config;
use crate::vision::fixture::tiny;
use crate::vision::picture::PictureError;
use base64::Engine;
use image::{DynamicImage, ImageFormat, RgbImage};
use proptest::collection::vec;
use proptest::prelude::*;
use std::io::Cursor;
use std::iter;

/// The token that stands for a picture's rows here.
const PICTURE: TokenId = TokenId(9);

/// The tokens after its lines, for a model that has such.
const ENDS: LineEnds = LineEnds {
    line: TokenId(10),
    picture: TokenId(11),
};

/// How a model with the encoder made up for the tests is shown pictures.
pub fn sight() -> (Sight, Config) {
    sight_with(None)
}

/// As [`sight`], for a model that has `ends` after the lines of a picture.
fn sight_with(ends: Option<LineEnds>) -> (Sight, Config) {
    let encoder = Config::from_metadata(tiny().metadata()).unwrap();
    let tokens = PictureTokens { row: PICTURE, ends };
    (Sight::new(encoder.clone(), tokens), encoder)
}

/// The file of a picture of `width` by `height` pixels.
pub fn png(width: u32, height: u32) -> Vec<u8> {
    let mut file = Cursor::new(Vec::new());
    DynamicImage::from(RgbImage::new(width, height))
        .write_to(&mut file, ImageFormat::Png)
        .unwrap();
    file.into_inner()
}

/// `file` as a request holds it.
pub fn sent(file: &[u8]) -> ImageUrl {
    ImageUrl {
        url: format!("data:image/png;base64,{}", BASE64.encode(file)),
    }
}

/// A conversation sends its pictures again with each request: one that was decoded before is known by its file, and
/// is decoded again only for an encoder that asks for its patches.
#[test]
fn a_picture_seen_before_is_decoded_only_when_asked_for() {
    let (sight, encoder) = sight();
    let image = sent(&png(40, 24));
    let (first, again) = (sight.look(&image).unwrap(), sight.look(&image).unwrap());
    assert!(first.patches.is_some() && again.patches.is_none());
    assert_eq!((first.id, first.grid), (again.id, again.grid));
    let patches = first.patches(&encoder);
    let tokens = [patches.rows, patches.columns].map(|patches| patches / encoder.merge);
    assert_eq!([first.grid.rows, first.grid.columns], tokens);
    assert_eq!(patches, again.patches(&encoder));
    let other = sight.look(&sent(&png(24, 40))).unwrap();
    assert_ne!(first.id, other.id);
}

/// Pictures come in the request itself, in base64 with its padding or without; all else is refused with its reason.
#[test]
fn a_picture_comes_as_a_file_in_base64() {
    let (sight, _) = sight();
    let looked = |url: &str| sight.look(&ImageUrl { url: url.into() });
    // A file of a length that base64 pads.
    let mut file = png(40, 24);
    file.resize(file.len().next_multiple_of(3) + 1, 0);
    let ImageUrl { url } = sent(&file);
    assert!(url.ends_with('='));
    assert!(looked(&url).is_ok() && looked(url.trim_end_matches('=')).is_ok());
    for elsewhere in [
        "https://example.com/cat.png",
        "data:image/png,cat",
        "data:image/png;base64",
        "",
    ] {
        assert!(matches!(looked(elsewhere), Err(ShowError::Url)));
    }
    let broken = looked("data:image/png;base64,c?t");
    assert!(matches!(broken, Err(ShowError::Base64(_))));
    let text = looked(&sent(b"a cat").url);
    let format = ShowError::Picture(PictureError::Format);
    assert_eq!(text.unwrap_err().to_string(), format.to_string());
}

/// Where a picture starts and ends, and which it is.
type Standing = (usize, usize, u8);

/// The pictures of a prompt, each so many tokens after the one before and of so many tokens, and what
/// stands at each of its positions.
fn placed(runs: &[(usize, usize, u8)]) -> (Pictures, Vec<Option<Standing>>) {
    let (mut pictures, mut stands) = (Pictures::default(), Vec::new());
    for &(gap, len, picture) in runs {
        stands.extend(iter::repeat_n(None, gap));
        let (start, end) = (stands.len(), stands.len() + len);
        stands.extend(iter::repeat_n(Some((start, end, picture)), len));
        pictures.put(
            Position::after(start)..Position::after(end),
            PictureId([picture; 32]),
        );
    }
    stands.resize(40, None);
    (pictures, stands)
}

proptest! {
    /// Prompts whose first tokens are alike share those up to the first that stands for another picture in one
    /// of them, whichever is asked.
    #[test]
    fn prompts_share_tokens_up_to_where_their_pictures_differ(
        // Few pictures at few places, so that prompts often start with the same ones.
        [one, other] in [(); 2].map(|()| vec((0..3_usize, 1..3_usize, 0..2_u8), 0..5)),
        tokens in 0..40_usize,
    ) {
        let ((one, here), (other, there)) = (placed(&one), placed(&other));
        let alike = here.iter().zip(&there).take_while(|(here, there)| here == there).count();
        prop_assert_eq!(one.shared(&other, tokens), alike.min(tokens));
        prop_assert_eq!(other.shared(&one, tokens), alike.min(tokens));
        prop_assert_eq!(one.shared(&one, tokens), tokens);
    }

    /// Each token that stands for a picture becomes one for each of its rows, with those that end its lines where the
    /// model has such, which the picture is then at, and all others stay, in their order.
    #[test]
    fn a_picture_takes_a_token_for_each_of_its_rows(
        // A token of text, or a picture's rows and columns.
        prompt in vec(prop_oneof![(0..9_u32).prop_map(Ok), (1..4_usize, 1..4_usize).prop_map(Err)], 0..12),
        more in 1..3_usize,
        ended: bool,
    ) {
        let (sight, _) = sight_with(ended.then_some(ENDS));
        let (mut tokens, mut shown) = (Vec::new(), Vec::new());
        let (mut want, mut at) = (Vec::new(), Vec::new());
        for part in prompt {
            let Err((rows, columns)) = part else {
                tokens.extend(part.map(TokenId));
                want.extend(part.map(TokenId));
                continue;
            };
            tokens.push(PICTURE);
            let start = want.len();
            for row in 1..=rows {
                want.extend(iter::repeat_n(PICTURE, columns));
                if ended {
                    want.push(if row == rows { ENDS.picture } else { ENDS.line });
                }
            }
            at.push(start..want.len());
            shown.push(Shown {
                id: PictureId([u8::try_from(shown.len()).unwrap(); 32]),
                grid: Grid { rows, columns, ends: ended },
                file: Vec::new(),
                patches: None,
            });
        }
        let (placed, pictures) = sight.place(&tokens, &shown).unwrap();
        prop_assert_eq!(placed, want);
        let places = pictures.places().map(|at| at.start.0 as usize..at.end.0 as usize);
        prop_assert_eq!(places.collect::<Vec<_>>(), at);

        // A message may write the token too, and a template leave it out: which is a picture's is then unknown.
        tokens.extend(iter::repeat_n(PICTURE, more));
        let written = tokens.iter().filter(|&&token| token == PICTURE).count();
        let refused = sight.place(&tokens, &shown).unwrap_err().to_string();
        let pictures = shown.len();
        prop_assert_eq!(refused, ShowError::Written { pictures, written }.to_string());
    }
}
