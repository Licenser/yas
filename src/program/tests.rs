use super::{Settings, Unread};
use std::path::Path;

#[test]
fn settings_name_a_file_and_steps() {
    let settings: Settings = "/a,b/steps.txt,200-220".parse().unwrap();
    assert_eq!(settings.file, Path::new("/a,b/steps.txt"));
    assert_eq!(settings.steps, 200..=220);
    for unread in ["", "/a", "/a,5", ",1-2", "/a,9-3", "/a,x-3"] {
        assert_eq!(unread.parse::<Settings>(), Err(Unread), "{unread}");
    }
}
