use super::{BUILT_IN, Files, INDEX, router, within};
use axum::Router;
use axum::body::{Body, to_bytes};
use axum::http::header::CONTENT_TYPE;
use axum::http::{Request, StatusCode};
use proptest::collection::vec;
use proptest::prelude::*;
use std::fs;
use std::path::{Component, Path};
use tower::ServiceExt;

const HTML: &str = "text/html; charset=utf-8";

/// What `app` answers a `GET` of `path` with: its status, media type and body.
async fn get(app: &Router, path: &str) -> (StatusCode, Option<String>, Vec<u8>) {
    let request = Request::get(path).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let kind = response.headers().get(CONTENT_TYPE);
    let kind = kind.map(|kind| kind.to_str().unwrap().to_owned());
    let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, kind, body.to_vec())
}

/// What a `GET` that finds `body` of the media type `kind` is answered with.
fn found(kind: &str, body: &[u8]) -> (StatusCode, Option<String>, Vec<u8>) {
    (StatusCode::OK, Some(kind.to_owned()), body.to_vec())
}

/// Adds to `found` the files in `dir` and below, each as its path from `root`.
fn list(dir: &Path, root: &Path, found: &mut Vec<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            list(&path, root, found);
        } else {
            let from_root = path.strip_prefix(root).unwrap();
            found.push(from_root.to_str().unwrap().to_owned());
        }
    }
}

/// The binary holds every file of the `gui` directory under its path there, so it serves what
/// the directory does.
#[test]
fn every_file_of_the_gui_directory_is_built_in() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("gui");
    let mut in_dir = Vec::new();
    list(&dir, &dir, &mut in_dir);
    in_dir.sort_unstable();
    let mut built_in: Vec<&str> = BUILT_IN.iter().map(|(path, _)| *path).collect();
    built_in.sort_unstable();
    assert_eq!(built_in, in_dir);
}

/// The root address gives the page, and each built-in file comes under `/gui/` with the media
/// type of its extension, which every one of them has.
#[tokio::test]
async fn the_root_gives_the_page_and_gui_each_file_with_its_media_type() {
    let app = router(Files::BuiltIn);
    let page = BUILT_IN.iter().find(|(path, _)| *path == INDEX).unwrap().1;
    assert_eq!(get(&app, "/").await, found(HTML, page));
    for (path, bytes) in BUILT_IN {
        let kind = match path.rsplit_once('.').unwrap().1 {
            "html" => HTML,
            "css" => "text/css; charset=utf-8",
            "js" => "text/javascript; charset=utf-8",
            "svg" => "image/svg+xml",
            "txt" => "text/plain; charset=utf-8",
            "woff2" => "font/woff2",
            other => panic!("{path}: no media type for .{other}"),
        };
        assert_eq!(get(&app, &format!("/gui/{path}")).await, found(kind, bytes));
    }
}

/// The page comes under a policy by which a browser loads and runs the server's files alone,
/// and its tags hold only what that policy lets through: scripts as files, no styles or handlers.
#[tokio::test]
async fn the_page_comes_under_a_policy_it_keeps() {
    let request = Request::get("/").body(Body::empty()).unwrap();
    let response = router(Files::BuiltIn).oneshot(request).await.unwrap();
    let headers = response.headers();
    let policy = headers["content-security-policy"].to_str().unwrap();
    let mut rules = policy.split("; ");
    assert!(rules.any(|rule| rule == "default-src 'self'"), "{policy}");
    assert_eq!(headers["referrer-policy"], "no-referrer");

    let page = BUILT_IN.iter().find(|(path, _)| *path == INDEX).unwrap().1;
    let page = std::str::from_utf8(page).unwrap();
    for tag in page.split('<').skip(1) {
        let tag = tag.split('>').next().unwrap();
        // The tag's text outside its quoted values: its name, then those of its attributes.
        let unquoted = tag.split('"').step_by(2);
        let mut names = unquoted.flat_map(|part| part.split([' ', '\n', '=']));
        let element = names.next().unwrap();
        let names: Vec<&str> = names.filter(|name| !name.is_empty()).collect();
        assert_ne!(element, "style", "<{tag}>");
        let inline = |name: &&str| *name == "style" || name.starts_with("on");
        assert!(!names.iter().any(inline), "<{tag}>");
        assert!(element != "script" || names.contains(&"src"), "<{tag}>");
    }
}

/// A directory's files are read at each request: an edit shows at the next one, and so does a
/// file the binary does not hold.
#[tokio::test]
async fn a_directory_serves_its_files_as_they_are_at_each_request() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join(INDEX), "first").unwrap();
    let app = router(Files::new(Some(dir.path())).unwrap());
    assert_eq!(get(&app, "/").await, found(HTML, b"first"));
    fs::write(dir.path().join(INDEX), "second").unwrap();
    assert_eq!(get(&app, "/").await, found(HTML, b"second"));
    assert_eq!(get(&app, "/gui/index.html").await, found(HTML, b"second"));
    fs::create_dir(dir.path().join("more")).unwrap();
    fs::write(dir.path().join("more/new.js"), "let x;").unwrap();
    let script = found("text/javascript; charset=utf-8", b"let x;");
    assert_eq!(get(&app, "/gui/more/new.js").await, script);
}

/// A path that names no file, or one outside the directory, is not found.
#[tokio::test]
async fn a_path_that_names_no_file_or_leaves_the_directory_is_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let gui = dir.path().join("gui");
    fs::create_dir(&gui).unwrap();
    fs::write(gui.join(INDEX), "page").unwrap();
    let outside = dir.path().join("outside");
    fs::write(&outside, "outside").unwrap();
    let absolute = format!("/gui/{}", outside.display());
    let paths = [
        "/gui/missing.js",
        "/gui/../outside",
        "/gui/%2e%2e/outside",
        "/gui/..%2foutside",
        "/gui/more/../../outside",
        absolute.as_str(),
    ];
    for app in [
        router(Files::new(Some(&gui)).unwrap()),
        router(Files::BuiltIn),
    ] {
        for path in paths {
            let (status, _, body) = get(&app, path).await;
            assert_eq!(
                (status, body),
                (StatusCode::NOT_FOUND, Vec::new()),
                "{path}"
            );
        }
    }
}

/// A directory serves the page only when it holds one, and the refusal names the directory.
#[test]
fn a_directory_without_the_page_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let refused = Files::new(Some(dir.path())).unwrap_err().to_string();
    assert!(refused.contains(dir.path().to_str().unwrap()), "{refused}");
    fs::write(dir.path().join(INDEX), "").unwrap();
    assert!(matches!(Files::new(Some(dir.path())), Ok(Files::Dir(_))));
    assert!(matches!(Files::new(None), Ok(Files::BuiltIn)));
}

proptest! {
    /// A path is taken as given when it is names alone; and whatever path is taken, joined to a
    /// directory, lies inside it, as a file's path has to before it is read.
    #[test]
    fn a_path_that_is_taken_stays_inside_the_directory(
        parts in vec(
            prop_oneof![
                4 => "[a-z.]{1,4}",
                1 => Just(String::new()),
                1 => Just("..".to_owned()),
            ],
            0..6,
        ),
        rooted in any::<bool>(),
    ) {
        let path = format!("{}{}", if rooted { "/" } else { "" }, parts.join("/"));
        let dir = Path::new("/srv/gui");
        let taken = within(&path);
        if let Some(inside) = taken {
            let joined = dir.join(inside);
            prop_assert!(joined.starts_with(dir), "{}", joined.display());
            let up = |part: Component| part == Component::ParentDir;
            prop_assert!(!joined.components().any(up), "{}", joined.display());
        }
        let names = !parts.is_empty() && parts.iter().all(|part| part.contains(char::is_alphabetic));
        if names && !rooted {
            prop_assert_eq!(taken, Some(Path::new(&path)));
        }
    }
}
