use super::{Weighed, framed, resize};
use crate::vision::fixture::{digest, picture};
use crate::vision::picture::{Picture, Size};
use proptest::prelude::*;

/// The digests are of what torchvision 0.29.1 makes of the same pictures: `resize` with `BICUBIC` and `antialias`.
#[test]
fn a_resized_picture_is_that_of_torchvision() {
    for ([width, height], [wide, high], want) in [
        (
            [23, 17],
            [5, 4],
            "cbd73df91da41eb88da59ba3022f1e1499a87ee5f2fb1c76af34035939f68b30",
        ),
        (
            [23, 17],
            [64, 48],
            "d9a065847e65838cf73050afad5f7e2c4a6200447ab34b5b8dd74a7a4cae5bd1",
        ),
        (
            [23, 17],
            [23, 40],
            "c36f40130fa5b34604d526b1245d41cd221b012d8c51b170ee8be83fabd2b07d",
        ),
        (
            [23, 17],
            [9, 17],
            "eb0742d3c49047744975e88d5f118be54798f49eb57fe369475b7add7b125e1a",
        ),
        (
            [200, 3],
            [7, 30],
            "a1af86ceb90450c8467503c429fc5362db72918a34ebb08f49933dfb456aaf94",
        ),
        (
            [61, 47],
            [60, 48],
            "2b4c54b9517b2d4234738abb25a7fd2049e8a1b9deebcbf3bd4f2d8e53548c4a",
        ),
        (
            [1, 1],
            [8, 5],
            "33b9cc69847242008c1ee5bc183cc31c22f2fe8cb22cbff5dccf4296fe3cc563",
        ),
        (
            [301, 211],
            [96, 64],
            "fa9797a7466c0a36e80e4f3f91a8d583d856397e82155c50ee130b09a3d42ed2",
        ),
    ] {
        let size = Size {
            width: wide,
            height: high,
        };
        let resized = resize(&picture(width, height), size, Weighed::Short);
        assert_eq!(resized.size, size);
        assert_eq!(
            digest(&resized.pixels),
            want,
            "{width} by {height} to {wide} by {high}"
        );
    }
}

fn size() -> impl Strategy<Value = Size> {
    (1..80_usize, 1..80_usize).prop_map(|(width, height)| Size { width, height })
}

/// The digests are of what Pillow 13.0.0 makes of the same pictures: `resize` with `BICUBIC`.
#[test]
fn a_finely_resized_picture_is_that_of_pillow() {
    for ([width, height], [wide, high], want) in [
        (
            [23, 17],
            [5, 4],
            "f71fc86b25b1c290e760c70b84fd1c4aa723ce9c2d2f2de5a34cb615d2eeb0b9",
        ),
        (
            [23, 17],
            [64, 48],
            "4295ce21f6fd139fbe1dead4a5b1b06ce39351e22dfd75e5261fefe945e98cde",
        ),
        (
            [61, 47],
            [60, 48],
            "e3e3e11b2de5ba9f0b9cb18a3fe86fc1550d4f09df3f6babe18883672c192c24",
        ),
        (
            [301, 211],
            [96, 64],
            "e0994c0f051a74b33a1291e0e4a33e8acd28758d361933130a01f88fe3e9cc67",
        ),
    ] {
        let size = Size {
            width: wide,
            height: high,
        };
        let resized = resize(&picture(width, height), size, Weighed::Long);
        assert_eq!(digest(&resized.pixels), want, "{size:?}");
    }
}

/// The digests are of what Pillow 13.0.0 makes of the same pictures: `ImageOps.pad` with a colour of 127.
#[test]
fn a_framed_picture_is_that_of_pillow() {
    for ([width, height], [wide, high], want) in [
        (
            [23, 17],
            [64, 48],
            "b68215bbb3b6d0bb485934173092629538fe85cc3e47562846f13508791e72ad",
        ),
        (
            [23, 17],
            [64, 20],
            "e3bc4f876b71288d39d050a5df70273866b5dd6a2f1169f3b4db931dcfb3023d",
        ),
        (
            [23, 17],
            [9, 40],
            "c1f9c9a1740d77fce51b8d19cd420473d94d9e8079e68d44acf6e2c4959e7a60",
        ),
        (
            [301, 211],
            [96, 66],
            "6199aa9f3ccbe7d1a8852c47ade01aad1870401bcd9d6f5d6de1e3af1e314d3d",
        ),
    ] {
        let size = Size {
            width: wide,
            height: high,
        };
        let framed = framed(&picture(width, height), size);
        assert_eq!(digest(&framed.pixels), want, "{size:?}");
    }
}

proptest! {
    /// Weights that did not add up to 1 would darken or brighten a picture.
    #[test]
    fn a_picture_of_one_colour_keeps_it(from in size(), to in size(), colour: [u8; 3]) {
        let of = |size: Size| Picture { size, pixels: colour.repeat(size.width * size.height) };
        for weighed in [Weighed::Short, Weighed::Long] {
            prop_assert_eq!(resize(&of(from), to, weighed), of(to));
        }
    }
}
