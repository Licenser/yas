// Charts drawn as SVG: a line of one series with a table of its points, a meter, and the
// elements a chart is made of.
const SVG = "http://www.w3.org/2000/svg";
// A line chart's height, and the room around its plot for its labels, in pixels.
const HEIGHT = 190;
const PAD = { top: 14, right: 12, bottom: 26, left: 42 };

const COMPACT = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const tenth = (length) => Math.round(length * 10) / 10;

// An SVG element `name` of class `cls` with `attributes`.
export function svg(name, cls, attributes = {}) {
  const made = document.createElementNS(SVG, name);
  made.setAttribute("class", cls);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  return made;
}

// An HTML element `name` of class `cls` that reads `text`.
export function html(name, cls = "", text = "") {
  const made = document.createElement(name);
  made.className = cls;
  made.textContent = text;
  return made;
}

// Whether the reader has something of `element` selected.
export function selected(element) {
  const chosen = getSelection();
  return !chosen.isCollapsed && chosen.containsNode(element, true);
}

// Has `element` read `text`. What the reader has selected stays as it is until it is let go, as a new text would end
// the selection.
export function tell(element, text) {
  if (element.textContent !== text && !selected(element)) element.textContent = text;
}

// Puts `children` in `element`, under the same rule.
export function fill(element, ...children) {
  if (!selected(element)) element.replaceChildren(...children);
}

// A line of `text` in a chart at `x`, centred on `y` and anchored at its `anchor`.
export function label(cls, x, y, text, anchor) {
  const place = { x: tenth(x), y: tenth(y), dy: "0.32em", "text-anchor": anchor };
  const made = svg("text", cls, place);
  made.textContent = text;
  return made;
}

// Round numbers that span `low` to `high` in about `count` steps, and the digits after the
// point that tell them apart.
export function ticks(low, high, count = 4) {
  if (low === high) {
    const room = Math.abs(low) * 0.1 || 1;
    [low, high] = [low - room, high + room];
  }
  const rough = (high - low) / count;
  const power = Math.floor(Math.log10(rough));
  const times = [1, 2, 5, 10].find((times) => times * 10 ** power >= rough);
  const step = times * 10 ** power;
  const first = Math.floor(low / step);
  const last = Math.ceil(high / step);
  const mark = (_, at) => Number(((first + at) * step).toPrecision(12));
  const marks = Array.from({ length: last - first + 1 }, mark);
  return { marks, digits: Math.max(0, times === 10 ? -power - 1 : -power) };
}

// The table that holds a chart's points in `rows`, folded away until it is asked for.
function table(rows, unit) {
  const names = html("tr");
  for (const name of ["Answer ended", "Tokens", unit]) {
    const cell = html("th", "", name);
    cell.scope = "col";
    names.append(cell);
  }
  const head = html("thead");
  head.append(names);
  const grid = html("table");
  grid.append(head, rows);
  const folded = html("details", "chart__table");
  folded.append(html("summary", "", "Table"), grid);
  return folded;
}

// A line chart in `figure` of the series `title`, under its latest value in large and its mean, and
// over a table of the same points.
// Gives the function that draws points of {value, when, detail} and the mean of all values.
export function lineChart(figure, { title, subtitle, unit, format }) {
  const head = html("figcaption", "chart__head");
  head.append(html("span", "chart__title", title), html("span", "chart__subtitle", subtitle));
  const latest = html("div", "chart__latest");
  const value = html("strong", "chart__value", "–");
  const about = html("span", "chart__about");
  const middle = html("span", "chart__mean");
  latest.append(value, html("span", "chart__unit", unit), about, middle);
  const picture = svg("svg", "chart__svg", { role: "img", tabindex: "0", height: HEIGHT });
  const tip = html("div", "tooltip");
  const tipValue = html("strong", "tooltip__value");
  const tipLabel = html("span", "tooltip__label");
  tip.hidden = true;
  tip.append(tipValue, tipLabel);
  const plot = html("div", "chart__plot");
  plot.append(picture, tip);
  const rows = html("tbody");
  figure.replaceChildren(head, latest, plot, table(rows, unit));

  // What the last draw placed, and the point the pointer or the keyboard is at.
  let shown = { points: [], valued: [] };
  let over = null;

  // Draws `points`, oldest first, and `mean` as a line across them.
  function draw(points, mean) {
    const width = Math.max(plot.clientWidth, 280);
    const right = width - PAD.right;
    const bottom = HEIGHT - PAD.bottom;
    const valued = points.flatMap((point, at) => (point.value === null ? [] : [at]));
    picture.setAttribute("width", width);
    picture.setAttribute("viewBox", `0 0 ${width} ${HEIGHT}`);
    fill(rows, ...points.toReversed().map(row));
    shown = { points, valued, width };
    const newest = points[valued.at(-1)];
    tell(value, newest ? format(newest.value) : "–");
    tell(about, newest?.detail ?? "");
    tell(middle, mean === null ? "" : `mean ${format(mean)}`);
    if (!valued.length) {
      const centre = [width / 2, (PAD.top + bottom) / 2];
      picture.setAttribute("aria-label", `${title}: no answers yet`);
      picture.replaceChildren(label("chart__empty", ...centre, "No answers yet", "middle"));
      clear();
      return;
    }

    const values = valued.map((at) => points[at].value);
    const high = Math.max(...values, mean ?? -Infinity);
    let low = Math.min(...values, mean ?? Infinity);
    // A series that reaches most of the way down to zero is shown from zero.
    if (low > 0 && low < high - low) low = 0;
    const { marks, digits } = ticks(low, high);
    const [floor, ceiling] = [marks[0], marks.at(-1)];
    const stride = (right - PAD.left) / Math.max(points.length - 1, 1);
    const x = (at) => tenth(points.length > 1 ? PAD.left + at * stride : (PAD.left + right) / 2);
    const rise = (value) => ((value - floor) / (ceiling - floor)) * (bottom - PAD.top);
    const y = (value) => tenth(bottom - rise(value));
    const across = (cls, value) => {
      const level = y(value);
      return svg("line", cls, { x1: PAD.left, x2: right, y1: level, y2: level });
    };
    const dot = (at) => svg("circle", "chart__dot", { cx: x(at), cy: y(points[at].value), r: 4 });

    const plain = { minimumFractionDigits: digits, maximumFractionDigits: digits };
    const scale = ceiling >= 10000 ? COMPACT : new Intl.NumberFormat("en", plain);
    const parts = [];
    for (const mark of marks) {
      parts.push(across(mark === floor ? "chart__axis" : "chart__grid", mark));
      parts.push(label("chart__tick", PAD.left - 8, y(mark), scale.format(mark), "end"));
    }
    if (mean !== null) parts.push(across("chart__reference", mean));
    // Neighbouring points with values join into a line; a point between gaps stands as a dot.
    const runs = [];
    for (const at of valued) {
      if (runs.at(-1)?.at(-1) === at - 1) runs.at(-1).push(at);
      else runs.push([at]);
    }
    const end = valued.at(-1);
    for (const run of runs) {
      const place = (at, nth) => `${nth ? "L" : "M"}${x(at)} ${y(points[at].value)}`;
      if (run.length > 1) parts.push(svg("path", "chart__line", { d: run.map(place).join("") }));
      else if (run[0] !== end) parts.push(dot(run[0]));
    }
    parts.push(dot(end));
    const under = HEIGHT - 9;
    if (points.length > 1) {
      parts.push(label("chart__tick", PAD.left, under, points[0].when, "start"));
      parts.push(label("chart__tick", right, under, points.at(-1).when, "end"));
    } else {
      parts.push(label("chart__tick", x(0), under, points[0].when, "middle"));
    }
    const cross = svg("line", "chart__cross", { y1: PAD.top, y2: bottom });
    const mark = svg("circle", "chart__dot", { r: 5 });
    picture.replaceChildren(...parts, cross, mark);
    const answers = valued.length === 1 ? "1 answer" : `${valued.length} answers`;
    picture.setAttribute("aria-label", `${title}: ${answers}, latest ${format(newest.value)} ${unit}`);
    shown = { points, valued, width, x, y, cross, mark };
    if (over === null) clear();
    else point(Math.min(over, points.length - 1));
  }

  // A row of the table for a point.
  function row({ value, when, detail }) {
    const line = html("tr");
    for (const text of [when, detail, value === null ? "–" : format(value)]) {
      line.append(html("td", "", text));
    }
    return line;
  }

  // Shows the point with a value nearest to the `at`-th.
  function point(at) {
    const { points, valued, width, x, y, cross, mark } = shown;
    if (!valued.length) return;
    const nearer = (best, next) => (Math.abs(next - at) < Math.abs(best - at) ? next : best);
    over = valued.reduce(nearer);
    const { value, when, detail } = points[over];
    cross.setAttribute("x1", x(over));
    cross.setAttribute("x2", x(over));
    mark.setAttribute("cx", x(over));
    mark.setAttribute("cy", y(value));
    for (const part of [cross, mark]) part.setAttribute("visibility", "visible");
    tipValue.textContent = `${format(value)} ${unit}`;
    tipLabel.textContent = `${detail} · ${when}`;
    tip.hidden = false;
    // The readout stands on the side of the point that has the room.
    const late = x(over) > width / 2;
    tip.style.left = late ? "auto" : `${x(over) + 12}px`;
    tip.style.right = late ? `${width - x(over) + 12}px` : "auto";
  }

  function clear() {
    over = null;
    tip.hidden = true;
    for (const part of [shown.cross, shown.mark]) part?.setAttribute("visibility", "hidden");
  }

  // Shows the point under the pointer.
  function hover(event) {
    const { points, width } = shown;
    const from = picture.getBoundingClientRect().left + PAD.left;
    const along = (event.clientX - from) / (width - PAD.left - PAD.right);
    point(Math.round(along * (points.length - 1)));
  }

  picture.addEventListener("pointermove", hover);
  picture.addEventListener("pointerdown", hover);
  picture.addEventListener("pointerleave", clear);
  picture.addEventListener("focus", () => {
    if (picture.matches(":focus-visible")) point(shown.points.length - 1);
  });
  picture.addEventListener("blur", clear);
  picture.addEventListener("keydown", (event) => {
    const by = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!by) return;
    event.preventDefault();
    const { valued } = shown;
    const next = over === null ? valued.at(-1) : valued[valued.indexOf(over) + by];
    if (next !== undefined) point(next);
  });
  return draw;
}

// A meter with `share` of its track filled, 0 to 1, that reads as `name`.
export function meter(share, name) {
  const filled = `${(Math.min(Math.max(share, 0), 1) * 100).toFixed(1)}%`;
  const picture = svg("svg", "meter", { role: "img", "aria-label": name, height: 8 });
  const track = svg("rect", "meter__track", { width: "100%", height: 8, rx: 4 });
  picture.append(track, svg("rect", "meter__fill", { width: filled, height: 8, rx: 4 }));
  return picture;
}
