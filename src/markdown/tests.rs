use super::to_html;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;

/// The elements the translator may write, each with the attributes it may carry.
const MARKUP: &[(&str, &[&str])] = &[
    ("a", &["href", "title"]),
    ("blockquote", &[]),
    ("br", &[]),
    ("code", &["class"]),
    ("del", &[]),
    ("em", &[]),
    ("h1", &[]),
    ("h2", &[]),
    ("h3", &[]),
    ("h4", &[]),
    ("h5", &[]),
    ("h6", &[]),
    ("hr", &[]),
    ("input", &["type", "disabled", "checked"]),
    ("li", &[]),
    ("ol", &["start"]),
    ("p", &[]),
    ("pre", &[]),
    ("strong", &[]),
    ("table", &[]),
    ("tbody", &[]),
    ("td", &["align"]),
    ("th", &["align"]),
    ("thead", &[]),
    ("tr", &[]),
    ("ul", &[]),
];

/// The protocols of the addresses a page may follow.
const PROTOCOLS: &[&str] = &["http", "https", "mailto"];

/// What an answer may hold: markdown's marks, raw HTML, and addresses of every kind.
const PIECES: &[&str] = &[
    "\n",
    "\n\n",
    " ",
    "\t",
    "    ",
    "[",
    "]",
    "(",
    ")",
    "](",
    "![",
    "!",
    "<",
    ">",
    "\"",
    "'",
    "`",
    "```",
    "```js\" onmouseover=\"alert(1)\n",
    "~~",
    "*",
    "**",
    "_",
    "|",
    "| a | b |\n|:-:|--:|\n",
    "-",
    "---",
    "#",
    "1.",
    "7.",
    "- [ ]",
    "- [x]",
    "\\",
    "&",
    "&amp;",
    "&lt;",
    "&#58;",
    "&#x3A;",
    "&colon;",
    "&Tab;",
    "&NewLine;",
    "&#0;",
    "&#x1;",
    ":",
    "/",
    "//",
    "?",
    "#x",
    "%0A",
    "%6A",
    "javascript:",
    "JaVaScRiPt:",
    "java\tscript:",
    "java&#x73;cript:",
    "vbscript:",
    "data:text/html,",
    "file:///etc/passwd",
    "https://example.org/",
    "http://a.b",
    "mailto:a@b.c",
    "xmpp:a@b.c",
    "www.example.org",
    "a@b.c",
    "alert(1)",
    "[x](javascript:alert(1))",
    "[x](<javascript:alert(1)>)",
    "[x](https://example.org \"a\\\" onmouseover=\\\"alert(1)\")",
    "![x](https://example.org/a.png)",
    "[![x](https://example.org/a.png)](http://a.b)",
    "![a ![b](http://a.b) c](http://a.b)",
    "<javascript:alert(1)>",
    "<https://example.org>",
    "[a]: javascript:alert(1)\n",
    "[a]",
    "[^1]",
    "[^1]: a note\n",
    "<script>",
    "</script>",
    "<img src=x onerror=alert(1)>",
    "<svg onload=alert(1)>",
    "<iframe src=",
    "<a href=\"",
    "<div>",
    "</div>",
    "<!--",
    "-->",
    "<![CDATA[",
    "]]>",
    "<?",
    "?>",
    "<x",
    " onclick=\"",
    "$",
    "$$",
    "{",
    "}",
    "=",
];

/// The translator's HTML for `text`.
fn html(text: &str) -> String {
    to_html(text).into_string()
}

/// `value` as a browser reads it, its character references resolved; panics on an unknown one.
fn decoded(value: &str) -> String {
    let mut text = String::new();
    let mut rest = value;
    while let Some((before, after)) = rest.split_once('&') {
        text.push_str(before);
        let (reference, after) = after.split_once(';').unwrap();
        text.push(match reference {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "#x27" | "#39" => '\'',
            other => panic!("the reference &{other}; in {value}"),
        });
        rest = after;
    }
    text + rest
}

/// The tags of `html` in order, each with its attributes; an end tag's name starts with `/`.
fn tags(html: &str) -> Vec<(String, Vec<(String, String)>)> {
    let mut tags = Vec::new();
    let mut rest = html;
    while let Some((_, after)) = rest.split_once('<') {
        let named = |c: char| c.is_ascii_alphanumeric() || c == '/';
        let end = after.find(|c: char| !named(c)).unwrap();
        let name = after[..end].to_owned();
        rest = &after[end..];
        let mut attributes = Vec::new();
        loop {
            rest = rest.trim_start_matches(' ');
            let closed = rest.strip_prefix("/>").or_else(|| rest.strip_prefix('>'));
            if let Some(after) = closed {
                rest = after;
                break;
            }
            let (attribute, after) = rest.split_once("=\"").unwrap();
            let (value, after) = after.split_once('"').unwrap();
            attributes.push((attribute.to_owned(), decoded(value)));
            rest = after;
        }
        tags.push((name, attributes));
    }
    tags
}

/// The names of the elements that start in `html`, in order.
fn elements(html: &str) -> Vec<String> {
    let names = tags(html).into_iter().map(|(name, _)| name);
    names.filter(|name| !name.starts_with('/')).collect()
}

/// The addresses of the links in `html`, in order.
fn links(html: &str) -> Vec<String> {
    let links = tags(html).into_iter().filter(|(name, _)| name == "a");
    let href = |(attribute, _): &(String, String)| attribute == "href";
    links
        .map(|(_, attributes)| attributes.into_iter().find(href).unwrap().1)
        .collect()
}

/// Whether `address` is of a listed protocol or stays on the server, read as a browser reads it.
fn may_follow(address: &str) -> bool {
    // A browser drops tabs and line ends from an address, and blanks at its start.
    let read: String = address
        .chars()
        .filter(|c| !matches!(c, '\t' | '\n' | '\r'))
        .collect();
    match read.trim_start_matches(|c: char| c <= ' ').split_once(':') {
        Some((protocol, _)) if !protocol.contains(['/', '?', '#']) => {
            PROTOCOLS.contains(&protocol.to_ascii_lowercase().as_str())
        }
        _ => true,
    }
}

/// Whether `value` is one the translator may give `attribute`.
fn fits(attribute: &str, value: &str) -> bool {
    match attribute {
        "href" => may_follow(value),
        "class" => value.starts_with("language-"),
        "align" => ["left", "center", "right"].contains(&value),
        "start" => value.parse::<u32>().is_ok(),
        "type" => value == "checkbox",
        "disabled" | "checked" => value.is_empty(),
        "title" => true,
        _ => false,
    }
}

/// Raw HTML comes out as text: a page that took it as HTML would run its scripts.
#[test]
fn raw_html_comes_out_as_text() {
    let block = html("<script>alert(1)</script>");
    assert!(elements(&block).iter().all(|name| name == "p"), "{block}");
    assert!(
        block.contains("&lt;script&gt;alert(1)&lt;/script&gt;"),
        "{block}"
    );
    let inline = html("a <img src=x onerror=alert(1)> b");
    assert_eq!(elements(&inline), ["p"], "{inline}");
    assert!(
        inline.contains("&lt;img src=x onerror=alert(1)&gt;"),
        "{inline}"
    );
}

/// A link keeps only an address a page may follow: a click on a `javascript:` one runs script.
#[test]
fn a_link_keeps_only_an_address_a_page_may_follow() {
    let kept = [
        "https://example.org/a?b=1",
        "/v1/models",
        "mailto:a@example.org",
    ];
    for address in kept {
        assert_eq!(links(&html(&format!("[x]({address})"))), [address]);
    }
    let lost = [
        "javascript:alert(1)",
        "JaVaScRiPt:alert(1)",
        "java&#x73;cript:alert(1)",
        "java&Tab;script:alert(1)",
        "&#x1;javascript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,alert(1)",
        "file:///etc/passwd",
        "xmpp:a@example.org",
    ];
    for address in lost {
        let marks = [
            format!("[x]({address})"),
            format!("[x](<{address}>)"),
            format!("<{address}>"),
        ];
        for text in marks {
            let out = html(&text);
            assert_eq!(elements(&out), ["p"], "{out}");
        }
    }
}

/// An image comes out as a link: a page that showed it would fetch its address unasked.
#[test]
fn an_image_comes_out_as_a_link() {
    let out = html("![a chart](https://example.org/chart.png)");
    assert_eq!(elements(&out), ["p", "a"], "{out}");
    assert_eq!(links(&out), ["https://example.org/chart.png"]);
    assert!(out.contains("a chart"), "{out}");
}

/// A link in a link comes out as its text: a browser ends a link where another starts.
#[test]
fn a_link_in_a_link_comes_out_as_its_text() {
    let out = html("[![a badge](https://example.org/b.svg) of it](https://example.org)");
    assert_eq!(elements(&out), ["p", "a"], "{out}");
    assert_eq!(links(&out), ["https://example.org"]);
    assert!(out.contains("a badge of it"), "{out}");
    let out = html("[![a badge](https://example.org/b.svg) of it](javascript:alert(1))");
    assert_eq!(elements(&out), ["p", "a"], "{out}");
    assert_eq!(links(&out), ["https://example.org/b.svg"]);
}

/// A footnote stays text: its anchors would repeat in every answer on a page.
#[test]
fn a_footnote_stays_text() {
    let out = html("So it is.[^1]\n\n[^1]: Says the note.");
    assert_eq!(elements(&out), ["p", "p"], "{out}");
    assert!(out.contains("[^1]: Says the note."), "{out}");
}

/// GitHub's marks come out as elements too: tables with their alignment, struck text, ticked lists.
#[test]
fn an_answers_marks_come_out_as_their_elements() {
    let table = html("| a | b |\n|:-:|--:|\n| 1 | 2 |");
    let cells = [
        "table", "thead", "tr", "th", "th", "tbody", "tr", "td", "td",
    ];
    assert_eq!(elements(&table), cells, "{table}");
    let aligned: Vec<_> = tags(&table).into_iter().flat_map(|tag| tag.1).collect();
    let align = |side: &str| ("align".to_owned(), side.to_owned());
    let sides = [
        align("center"),
        align("right"),
        align("center"),
        align("right"),
    ];
    assert_eq!(aligned, sides, "{table}");
    let code = html("```rust\nlet x = 1 < 2;\n```");
    let language = ("class".to_owned(), "language-rust".to_owned());
    assert_eq!(
        tags(&code)[1],
        ("code".to_owned(), vec![language]),
        "{code}"
    );
    assert!(code.contains("let x = 1 &lt; 2;"), "{code}");
    assert_eq!(
        elements(&html("~~gone~~ and **kept**")),
        ["p", "del", "strong"]
    );
    assert_eq!(elements(&html("- [x] done")), ["ul", "li", "input"]);
}

/// An answer in pieces: mostly those of `PIECES`, with words and single characters between.
fn text() -> impl Strategy<Value = String> {
    let piece = prop_oneof![
        6 => select(PIECES).prop_map(str::to_owned),
        2 => "[a-z ]{1,6}",
        1 => any::<char>().prop_map(String::from),
    ];
    vec(piece, 0..40).prop_map(|pieces| pieces.concat())
}

proptest! {
    /// A page puts this HTML into itself as it is, and an answer may hold anything: whatever the
    /// text, only listed elements come out, with fitting attributes, and no link holds a link.
    #[test]
    fn only_listed_markup_comes_out_whatever_the_text(text in text()) {
        let out = html(&text);
        let mut linked = false;
        for (name, attributes) in tags(&out) {
            let element = name.trim_start_matches('/');
            let listed = MARKUP.iter().find(|(listed, _)| *listed == element);
            prop_assert!(listed.is_some(), "<{name}> in {out}");
            prop_assert!(!name.starts_with('/') || attributes.is_empty(), "<{name}> in {out}");
            for (attribute, value) in attributes {
                let carries = |(_, carried): &(&str, &[&str])| carried.contains(&&*attribute);
                prop_assert!(listed.is_some_and(carries), "{attribute} on <{name}> in {out}");
                prop_assert!(fits(&attribute, &value), "{attribute}={value:?} in {out}");
            }
            if element == "a" {
                prop_assert!(linked == name.starts_with('/'), "a link in a link in {out}");
                linked = !linked;
            }
        }
    }
}
