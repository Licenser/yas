use super::{Picture, PictureError, Size};
use image::codecs::gif::GifEncoder;
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, Frame, ImageEncoder, ImageError, ImageFormat, Rgba, RgbaImage};
use std::io::Cursor;

const RED: [u8; 4] = [250, 5, 10, 255];
const BLUE: [u8; 4] = [10, 5, 250, 255];

/// A picture of 24 by 16 pixels, its left half `left` and its right half `right`.
fn halves(left: [u8; 4], right: [u8; 4]) -> RgbaImage {
    RgbaImage::from_fn(24, 16, |x, _| Rgba(if x < 12 { left } else { right }))
}

fn file(picture: &DynamicImage, format: ImageFormat) -> Vec<u8> {
    let mut file = Cursor::new(Vec::new());
    picture.write_to(&mut file, format).unwrap();
    file.into_inner()
}

/// Holds when `picture` has `want` at column `x` and line `y`, give or take what JPEG loses.
fn shows(picture: &Picture, [x, y]: [usize; 2], want: [u8; 4]) -> bool {
    let pixel = &picture.pixels[3 * (y * picture.size.width + x)..][..3];
    pixel
        .iter()
        .zip(want)
        .all(|(&have, want)| have.abs_diff(want) <= 6)
}

#[test]
fn pictures_of_every_format_are_read() {
    let picture = DynamicImage::from(halves(RED, BLUE));
    let opaque = DynamicImage::from(picture.to_rgb8());
    let mut animation = Vec::new();
    let frames = [halves(RED, BLUE), halves(BLUE, RED)].map(Frame::new);
    GifEncoder::new(&mut animation)
        .encode_frames(frames)
        .unwrap();
    for (name, file) in [
        ("PNG", file(&picture, ImageFormat::Png)),
        (
            "PNG of 16 bits",
            file(&DynamicImage::from(picture.to_rgb16()), ImageFormat::Png),
        ),
        ("JPEG", file(&opaque, ImageFormat::Jpeg)),
        ("WebP", file(&picture, ImageFormat::WebP)),
        ("the first picture of a GIF", animation),
    ] {
        let read = Picture::decode(&file).unwrap();
        let size = Size {
            width: 24,
            height: 16,
        };
        assert_eq!(
            (read.size, read.pixels.len()),
            (size, 24 * 16 * 3),
            "{name}"
        );
        assert!(
            shows(&read, [2, 8], RED) && shows(&read, [21, 8], BLUE),
            "{name}"
        );
    }
}

#[test]
fn what_is_transparent_shows_white() {
    let picture = halves([0, 0, 0, 0], [200, 100, 0, 51]);
    let read = Picture::decode(&file(&picture.into(), ImageFormat::Png)).unwrap();
    assert_eq!(read.pixels[..3], [255; 3]);
    assert_eq!(read.pixels[3 * 23..][..3], [244, 224, 204]);
}

#[test]
fn a_photo_stands_as_its_camera_noted() {
    // Exif with one entry, the orientation: the first line is the right side.
    let mut exif = b"II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0".to_vec();
    exif.extend([6, 0, 0, 0, 0, 0, 0, 0]);
    let mut file = Vec::new();
    let mut encoder = JpegEncoder::new(&mut file);
    encoder.set_exif_metadata(exif).unwrap();
    let picture = DynamicImage::from(halves(RED, BLUE)).to_rgb8();
    encoder.encode_image(&picture).unwrap();
    let read = Picture::decode(&file).unwrap();
    assert_eq!(
        read.size,
        Size {
            width: 16,
            height: 24
        }
    );
    assert!(shows(&read, [8, 2], RED) && shows(&read, [8, 21], BLUE));
}

#[test]
fn a_file_that_is_no_picture_is_refused() {
    let picture = DynamicImage::from(halves(RED, BLUE));
    for file in [&b""[..], b"a picture", b"BM a bitmap", b"II*\0 a TIFF"] {
        assert!(
            matches!(Picture::decode(file), Err(PictureError::Format)),
            "{file:?}"
        );
    }
    let mut file = file(&picture, ImageFormat::Gif);
    let cut = Picture::decode(&file[..file.len() / 2]);
    assert!(matches!(cut, Err(PictureError::Decode(_))), "{cut:?}");
    // Its header's width and height.
    file[6..10].fill(0xff);
    let huge = Picture::decode(&file);
    assert!(
        matches!(huge, Err(PictureError::Decode(ImageError::Limits(_)))),
        "{huge:?}"
    );
}
