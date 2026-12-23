// The families of models as the models page and the catalog draw them: sections that open and close, with a row for
// each version.
import { html, selected } from "./charts.js";

const SIZE = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const COUNT = new Intl.NumberFormat("en");
// How far a pointer may move in a click, in pixels.
const SLIP = 4;

// The section called `name`, which stands open while `open` has it, with its head and its body for the rows. What
// `about` tells holds for the whole family.
export function section(name, about, open) {
  const whole = html("details", "family");
  whole.open = open.has(name);
  whole.addEventListener("toggle", () => (whole.open ? open.add(name) : open.delete(name)));
  const head = html("summary", "family__head");
  head.append(html("h2", "family__name", name));
  // A pointer that was drawn over the name to select it does not open or close the section.
  let from = { x: 0, y: 0 };
  head.addEventListener("pointerdown", ({ x, y }) => (from = { x, y }));
  head.addEventListener("click", (event) => {
    const drawn = event.detail > 0 && Math.hypot(event.clientX - from.x, event.clientY - from.y) > SLIP;
    if (drawn && selected(head)) event.preventDefault();
  });
  const body = html("div", "family__body");
  const { "trained-by": by, context, license } = about;
  const facts = [by, context && `context up to ${COUNT.format(context)} tokens`, license].filter(Boolean);
  if (facts.length) body.append(html("p", "family__facts", facts.join(" · ")));
  whole.append(head, body);
  return { whole, head, body };
}

// The row of a version called `name`, made by `by` and of `bytes`, with `action` last.
export function row(name, by, bytes, action) {
  const line = html("div", "version");
  const maker = html("span", "version__by", by ?? "");
  maker.title = by ?? "";
  const size = bytes ? `${SIZE.format(bytes / 1e9)} GB` : "";
  line.append(html("span", "version__name", name), maker, html("span", "version__size", size), action);
  return line;
}

// A button in a row, which does `press`.
export function rowButton(press) {
  const button = html("button", "version__load");
  button.type = "button";
  button.addEventListener("click", press);
  return button;
}
