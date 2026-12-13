//! Markdown as HTML that a page may show as it is.

#[cfg(test)]
mod tests;

use pulldown_cmark::{Alignment, CowStr, Event, Options, Parser, Tag, TagEnd, html};

/// The protocols of the addresses a page may follow.
const PROTOCOLS: [&str; 3] = ["http", "https", "mailto"];

/// HTML that a page may show as it is.
#[derive(Debug)]
pub struct Html(String);

impl Html {
    /// The HTML as text.
    #[must_use]
    pub fn into_string(self) -> String {
        self.0
    }
}

/// Markdown `text` as HTML, its raw HTML as text and its links with addresses a page may follow.
#[must_use]
pub fn to_html(text: &str) -> Html {
    let marks = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    let mut guard = Guard::default();
    let events = Parser::new_ext(text, marks).filter_map(|event| guard.pass(event));
    let mut out = String::with_capacity(text.len() + text.len() / 2);
    html::push_html(&mut out, events);
    Html(out)
}

/// Turns the parser's events into those a page may show.
#[derive(Default)]
struct Guard {
    /// For each open link or image, whether it is written as a link.
    links: Vec<bool>,
    /// The alignment of each column of the open table.
    aligns: Vec<Alignment>,
    /// The column of the next cell of the open row.
    column: usize,
    /// Whether the open row is the head of its table.
    head: bool,
}

impl Guard {
    /// The event to write for `event`, if any.
    fn pass<'a>(&mut self, event: Event<'a>) -> Option<Event<'a>> {
        match &event {
            Event::Start(Tag::Table(aligns)) => self.aligns.clone_from(aligns),
            Event::Start(Tag::TableHead) => (self.head, self.column) = (true, 0),
            Event::End(TagEnd::TableHead) => self.head = false,
            Event::Start(Tag::TableRow) => self.column = 0,
            _ => {}
        }
        Some(match event {
            Event::Html(raw) | Event::InlineHtml(raw) => Event::Text(raw),
            Event::Start(
                Tag::Link {
                    link_type,
                    dest_url,
                    title,
                    id,
                }
                | Tag::Image {
                    link_type,
                    dest_url,
                    title,
                    id,
                },
            ) => {
                // A link inside a link is its text: a browser ends a link where another starts.
                let written = !self.links.contains(&true) && followable(&dest_url);
                self.links.push(written);
                let link = Tag::Link {
                    link_type,
                    dest_url,
                    title,
                    id,
                };
                return written.then_some(Event::Start(link));
            }
            Event::End(TagEnd::Link | TagEnd::Image) => {
                return self.links.pop()?.then_some(Event::End(TagEnd::Link));
            }
            Event::Start(Tag::TableCell) => {
                let align = self.aligns.get(self.column).copied();
                self.column += 1;
                Event::Html(CowStr::Borrowed(cell(self.head, align)))
            }
            Event::End(TagEnd::TableCell) => {
                Event::Html(CowStr::Borrowed(if self.head { "</th>" } else { "</td>" }))
            }
            other => other,
        })
    }
}

/// Whether a page may follow `address`: it stays on the server or is of a listed protocol.
fn followable(address: &str) -> bool {
    // A browser reads an address without its tabs and line ends, and without blanks at its start.
    let read = address.replace(['\t', '\n', '\r'], "");
    match read.trim_start_matches(|c: char| c <= ' ').split_once(':') {
        Some((protocol, _)) if !protocol.contains(['/', '?', '#']) => PROTOCOLS
            .iter()
            .any(|listed| protocol.eq_ignore_ascii_case(listed)),
        _ => true,
    }
}

/// The start tag of a cell of a table's head or body, with the alignment of its column.
fn cell(head: bool, align: Option<Alignment>) -> &'static str {
    match (head, align) {
        (true, Some(Alignment::Left)) => r#"<th align="left">"#,
        (true, Some(Alignment::Center)) => r#"<th align="center">"#,
        (true, Some(Alignment::Right)) => r#"<th align="right">"#,
        (true, Some(Alignment::None) | None) => "<th>",
        (false, Some(Alignment::Left)) => r#"<td align="left">"#,
        (false, Some(Alignment::Center)) => r#"<td align="center">"#,
        (false, Some(Alignment::Right)) => r#"<td align="right">"#,
        (false, Some(Alignment::None) | None) => "<td>",
    }
}
