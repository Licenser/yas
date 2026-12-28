use super::{Patches, fitting, places};
use crate::vision::config::{Config, Sizes};
use crate::vision::fixture::{digest, picture, tiny, tiny_mistral};
use crate::vision::picture::{PictureError, Size};
use proptest::prelude::*;
use std::sync::LazyLock;

/// The settings of the made encoder, but for the sizes, which are those that Qwen publishes.
static PUBLISHED: LazyLock<Config> = LazyLock::new(|| Config {
    patch: 16,
    merge: 2,
    sizes: Sizes::Pixels {
        min: 65_536,
        max: 16_777_216,
    },
    ..Config::from_metadata(tiny().metadata()).unwrap()
});

/// The settings of Mistral's made encoder, but for the sizes, which are those that Mistral publishes.
static MISTRALS: LazyLock<Config> = LazyLock::new(|| Config {
    patch: 14,
    merge: 2,
    sizes: Sizes::Sides(1540),
    ..Config::from_metadata(tiny_mistral().metadata()).unwrap()
});

/// The sizes are those that `smart_resize` of transformers 5.20.2 gives.
#[test]
fn a_picture_gets_the_size_that_qwens_processor_gives_it() {
    for ((width, height), want) in [
        ((1024, 1024), [1024, 1024]),
        ((640, 480), [640, 480]),
        ((100, 60), [352, 224]),
        ((1, 1), [256, 256]),
        ((31, 33), [256, 288]),
        // Half a token more rounds to an even number of them.
        ((48, 16), [448, 160]),
        ((80, 112), [224, 320]),
        ((6000, 4000), [4992, 3328]),
        ((12000, 9000), [4704, 3520]),
        ((20, 4000), [32, 4000]),
        ((4000, 20), [4000, 32]),
        ((255, 257), [256, 256]),
        ((4128, 4096), [4096, 4064]),
        ((3, 599), [32, 3648]),
        ((200, 1), [3648, 32]),
    ] {
        let size = fitting(Size { width, height }, &PUBLISHED).unwrap();
        assert_eq!([size.width, size.height], want, "{width} by {height}");
    }
    let narrow = fitting(
        Size {
            width: 1,
            height: 201,
        },
        &PUBLISHED,
    );
    assert!(matches!(narrow, Err(PictureError::Narrow(_))), "{narrow:?}");
}

/// The digests are of the patches that transformers 5.20.2 makes of the same pictures, as bytes.
#[test]
fn a_picture_is_cut_as_qwens_processor_cuts_it() {
    for ([width, height], grid, want) in [
        (
            [100, 60],
            [14, 22],
            "ad2b6570ed4befd3bc6a7b5c04d65ba34d226abeaa4a03fa194ebdbc029c7b7d",
        ),
        (
            [300, 260],
            [16, 18],
            "977586c7dd038e9aa1297f1aa43b5059bb95230df39ab92c6f514eb892dd0314",
        ),
    ] {
        let patches = Patches::of(&picture(width, height), &PUBLISHED).unwrap();
        assert_eq!([patches.rows, patches.columns], grid);
        assert_eq!(digest(&patches.bytes), want, "{width} by {height}");
    }
}

/// The sizes are those that the Pixtral processor of transformers 5.20.2 gives.
#[test]
fn a_picture_gets_the_size_that_mistrals_processor_gives_it() {
    for ((width, height), want) in [
        ((1024, 1024), [1036, 1036]),
        ((640, 480), [644, 504]),
        ((1, 1), [28, 28]),
        ((28, 29), [28, 56]),
        ((1540, 1540), [1540, 1540]),
        ((1541, 1540), [1540, 1540]),
        ((6000, 4000), [1540, 1036]),
        ((12000, 9000), [1540, 1176]),
        ((20, 4000), [28, 1540]),
        ((4000, 20), [1540, 28]),
        ((3, 599), [28, 616]),
        ((1999, 1501), [1540, 1176]),
    ] {
        let size = fitting(Size { width, height }, &MISTRALS).unwrap();
        assert_eq!([size.width, size.height], want, "{width} by {height}");
    }
}

/// The digests are of the patches that transformers 5.20.2 makes of the same pictures, as bytes.
#[test]
fn a_picture_is_cut_as_mistrals_processor_cuts_it() {
    for ([width, height], grid, want) in [
        (
            [100, 60],
            [6, 8],
            "29c3cdbe492cc252131c034cdbc300d9b8fccd1d5eb19b31f4428f7a07bfcceb",
        ),
        (
            [300, 260],
            [20, 22],
            "dc334d6d6c0600d18073083f3a209309fdacdd7f9c9b83b1465c390ac9025734",
        ),
        (
            [1700, 900],
            [60, 110],
            "e923ed504883901d60efdadd80f695c273cec7fcf1edf7275a90919dec78ade2",
        ),
    ] {
        let patches = Patches::of(&picture(width, height), &MISTRALS).unwrap();
        assert_eq!([patches.rows, patches.columns], grid);
        assert_eq!(digest(&patches.bytes), want, "{width} by {height}");
    }
}

#[test]
fn the_patches_of_a_token_stand_together() {
    let order: Vec<_> = places(4, 4, 2).collect();
    let first = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
    ];
    let second = first.map(|(row, column)| (row + 2, column));
    assert_eq!(order, [first, second].concat());
}

#[test]
fn a_patchs_values_are_normed_by_colour() {
    let config = Config {
        mean: [0.0, 0.5, 1.0],
        std: [1.0, 0.5, 0.25],
        ..PUBLISHED.clone()
    };
    let part = config.patch * config.patch;
    let patches = Patches {
        rows: 1,
        columns: 2,
        bytes: [0, 0, 0, 255, 255, 255]
            .iter()
            .flat_map(|&byte| vec![byte; part])
            .collect(),
    };
    let values = patches.values(&config);
    let parts: Vec<f32> = values.chunks(part).map(|values| values[part - 1]).collect();
    assert_eq!(parts, [0.0, -1.0, -4.0, 1.0, 1.0, 0.0]);
}

proptest! {
    /// An encoder takes whole tokens only, and no more pixels than it was made for.
    #[test]
    fn a_size_is_of_whole_tokens_within_the_limits(
        (width, height) in (1..20_000_usize).prop_flat_map(|long| (Just(long), long.div_ceil(200)..=long)),
    ) {
        for size in [Size { width, height }, Size { width: height, height: width }] {
            let of = fitting(size, &PUBLISHED).unwrap();
            prop_assert!(of.width.is_multiple_of(32) && of.height.is_multiple_of(32), "{:?}", of);
            prop_assert!((65_536..=16_777_216).contains(&(of.width * of.height)), "{:?}", of);
            let of = fitting(size, &MISTRALS).unwrap();
            prop_assert!(of.width.is_multiple_of(28) && of.height.is_multiple_of(28), "{:?}", of);
            prop_assert!((28..=1540).contains(&of.width) && (28..=1540).contains(&of.height), "{:?}", of);
        }
    }
}
