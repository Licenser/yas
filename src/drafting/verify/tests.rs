use super::Verify;

/// A rule reads as `fixed:<drafts>`, `sure:<chance from 0 to 1>` or `gated:<drafts kept>:<chance>`.
#[test]
fn rules_read_from_their_names() {
    assert_eq!("fixed:3".parse::<Verify>().unwrap(), Verify::Fixed(3));
    assert_eq!("sure:0.25".parse::<Verify>().unwrap(), Verify::Sure(0.25));
    let gated = Verify::Gated {
        least: 2.5,
        sure: 0.3,
    };
    assert_eq!("gated:2.5:0.3".parse::<Verify>().unwrap(), gated);
    let wrong = [
        "3",
        "fixed:-1",
        "sure:1.5",
        "sure:x",
        "most:2",
        "gated:2",
        "gated:-1:0.3",
    ];
    for wrong in wrong
        .into_iter()
        .chain(["gated:x:0.3", "gated:2:1.5", "gated:NaN:0.3"])
    {
        assert!(wrong.parse::<Verify>().is_err(), "{wrong}");
    }
}
