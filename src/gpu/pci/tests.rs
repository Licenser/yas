use super::{AMD, Card, INTEGRATED, INTEL, MAKERS, Maker, NVIDIA, left_out};

/// The features named for a card of `vendor` at `address`, with the features `built`.
fn named(vendor: &str, address: &str, built: [bool; 3]) -> Option<&'static str> {
    let card = Card {
        address: address.to_owned(),
        vendor: vendor.to_owned(),
    };
    let makers: Vec<Maker> = (MAKERS.into_iter().zip(built))
        .map(|(maker, built)| Maker { built, ..maker })
        .collect();
    left_out(&[card], &makers).map(|maker| maker.feature)
}

/// A card names the feature that runs it where the build leaves that out; a processor's own
/// graphics and other makers' cards name none.
#[test]
fn cards_name_the_feature_the_build_leaves_out() {
    const SLOT: &str = "0000:17:00.0";
    assert_eq!(named(NVIDIA, SLOT, [false, true, true]), Some("cuda"));
    assert_eq!(named(NVIDIA, SLOT, [true, false, false]), None);
    assert_eq!(named(AMD, SLOT, [true, false, true]), Some("amd"));
    assert_eq!(named(AMD, SLOT, [false, true, false]), None);
    assert_eq!(named(INTEL, SLOT, [true, true, false]), Some("arc"));
    assert_eq!(named(INTEL, SLOT, [false, false, true]), None);
    assert_eq!(named(INTEL, INTEGRATED, [true, true, false]), None);
    assert_eq!(named("0x1a03", SLOT, [false; 3]), None);
}
