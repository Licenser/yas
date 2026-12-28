use super::{Encoding, STAYS};
use crate::prompt::pictures::tests::{png, sent, sight};
use crate::vision::Encoder;
use crate::vision::fixture::tiny;

/// The first picture loads the encoder, which stays while pictures come with fewer answers between them than it
/// stays for without one, and gives its memory back after those.
#[test]
fn the_encoder_stays_while_pictures_come() {
    let files = tiny();
    let (sight, config) = sight();
    let shown = sight.look(&sent(&png(40, 24))).unwrap();
    let mut encoder = Encoder::open(&files).unwrap();
    encoder.read(&files).unwrap();
    let want = encoder.rows(&shown.patches(&config));

    let mut encoding = Encoding::new(&files, &config, None);
    assert!(!encoding.is_loaded());
    let rows = |encoding: &mut Encoding| {
        let rows = encoding.rows(&shown, |_, _| unreachable!("the CPU encodes"));
        assert_eq!(rows.unwrap(), want);
    };
    for between in 0..STAYS {
        rows(&mut encoding);
        // The answer about the picture, and those between it and the next one.
        (0..=between).for_each(|_| encoding.answered());
        assert!(encoding.is_loaded(), "{between} answers without a picture");
    }
    rows(&mut encoding);
    for _ in 0..=STAYS {
        assert!(encoding.is_loaded());
        encoding.answered();
    }
    assert!(!encoding.is_loaded());
    rows(&mut encoding);
}
