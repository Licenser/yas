use super::{SLOT, TEMPLATE, page, script_safe};

#[test]
fn a_string_cannot_close_the_script() {
    let json = serde_json::to_string("</script><b>").unwrap();
    let safe = script_safe(&json);
    assert!(!safe.contains('<'));
    let back: String = serde_json::from_str(&safe).unwrap();
    assert_eq!(back, "</script><b>");
}

#[test]
fn the_template_takes_the_trace_once() {
    assert_eq!(TEMPLATE.matches(SLOT).count(), 1);
    let empty = page(None).unwrap();
    assert!(!empty.contains(SLOT));
    assert!(empty.contains(r#"<script type="application/json" id="trace">null</script>"#));
}
