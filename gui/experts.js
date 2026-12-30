// The experts' heatmap: each layer's experts by the fastest place that holds them, hottest
// first, drawn as SVG with a table of the same figures under it.
import { fill, html, label, svg } from "./charts.js";

// A cell's height and the step from one layer's row to the next, in pixels.
const TALL = 9;
const PITCH = 11;
// The room above the rows for the sections' names, and left of them for the layers' numbers.
const HEAD = 56;
// The height of the line at the foot of a lent expert's cell.
const LINE = 2;
const LEFT = 40;
// The room between two sections, the least width of a section, which its name needs, and the
// thinnest and the widest a cell is drawn.
const GAP = 18;
const LEAST = 132;
const THINNEST = 1;
const WIDEST = 12;
// What each heat is taken from, and the name of its button.
const HEATS = {
  profile: "the placing profile",
  session: "this session's picks",
  steps: "this session's picks in steps, as decoding takes",
  passes: "this session's picks in longer passes, as prompts take",
};
const BUTTONS = { profile: "Profile", session: "Session", steps: "Steps", passes: "Passes" };

const hundredth = (length) => Math.round(length * 100) / 100;
const whole = (value) => value.toLocaleString("en");
// A share of parts of a million as a percentage: an expert's to three digits that tell, a
// section's to a tenth.
const percent = (ppm) => `${(ppm / 1e4).toLocaleString("en", { maximumSignificantDigits: 3 })}%`;
const tenths = (ppm) => `${(ppm / 1e4).toFixed(1)}%`;

// Where `count` sections lie across `wide` pixels: side by side, each as wide as its most
// experts in a layer of `layers` at one width a cell, and no narrower than its name. They take
// more than `wide` where a cell would be thinner than the thinnest.
function lay(layers, count, wide) {
  const widest = (at) => Math.max(0, ...layers.map((layer) => layer[at].experts.length));
  const most = Array.from({ length: count }, (_, at) => widest(at));
  const around = LEFT + GAP * (count - 1) + 1;
  const least = most.reduce((sum, experts) => sum + Math.max(LEAST, experts * THINNEST), around);
  const width = Math.max(wide, least);
  // A section narrower than its name takes the least width, which leaves the others less.
  const narrow = new Set();
  let cell = WIDEST;
  for (;;) {
    const cells = most.reduce((sum, experts, at) => (narrow.has(at) ? sum : sum + experts), 0);
    if (!cells) break;
    cell = Math.min(WIDEST, (width - around - LEAST * narrow.size) / cells);
    const next = most.findIndex((experts, at) => !narrow.has(at) && experts * cell < LEAST);
    if (next < 0) break;
    narrow.add(next);
  }
  const starts = [];
  let left = LEFT;
  for (const experts of most) {
    starts.push(hundredth(left));
    left += Math.max(LEAST, experts * cell) + GAP;
  }
  return { cell, starts, width };
}

// The stretches of equal `values` side by side, each with its value, its start and its end.
function stretches(values) {
  const found = [];
  for (let from = 0, to = 0; from < values.length; from = to) {
    while (to < values.length && values[to] === values[from]) to += 1;
    found.push([values[from], from, to]);
  }
  return found;
}

// Draws in `legend` the steps of the server's `scale`, each a swatch beside what it stands for, and the line under
// lent experts where there are `cards`.
function explain(legend, scale, cards) {
  legend.replaceChildren(html("span", "", "Picks against an even share of the layer's"));
  const add = (name, ...drawn) => {
    const swatch = svg("svg", "heat__swatch", { width: 12, height: 12, "aria-hidden": "true" });
    swatch.append(...drawn);
    const key = html("span", "heat__key");
    key.append(swatch, html("span", "", name));
    legend.append(key);
  };
  scale.forEach((name, step) => {
    add(name, svg("rect", `heat__step--${step}`, { width: 12, height: 12, rx: 3 }));
  });
  if (cards) add("in memory lent to the GPU", svg("rect", "heat__lent", { y: 10, width: 12, height: LINE }));
}

// A heatmap in `figure` of the experts the server gives. Gives the function that draws them;
// `choose` is told the heat that is asked for with a button.
export function heatmap(figure, choose) {
  const subtitle = html("span", "chart__subtitle");
  const buttons = html("span", "heat__heats");
  const head = html("figcaption", "chart__head");
  head.append(html("span", "chart__title", "Experts"), subtitle, buttons);
  const picture = svg("svg", "chart__svg", { role: "img", tabindex: "0" });
  const tip = html("div", "tooltip");
  const tipValue = html("strong", "tooltip__value");
  const tipLabel = html("span", "tooltip__label");
  tip.hidden = true;
  tip.append(tipValue, tipLabel);
  // The picture scrolls sideways where it is wider than its plot, under the readout.
  const scroller = html("div", "heat__scroll");
  scroller.append(picture);
  const plot = html("div", "chart__plot");
  plot.append(scroller, tip);
  const names = html("thead");
  const rows = html("tbody");
  const grid = html("table");
  grid.append(names, rows);
  const folded = html("details", "chart__table");
  folded.append(html("summary", "", "Table"), grid);
  const legend = html("div", "heat__legend");
  figure.replaceChildren(head, legend, plot, folded);

  // What the last draw placed, the cell the pointer or the keyboard is at, the heats the buttons
  // stand for, and the scale the legend explains.
  let shown = { layers: [] };
  let over = null;
  let offered = "";
  let explained = "";

  // Draws `experts`, or that there are none yet.
  function draw(experts) {
    const { places = [], layers: every = [], heats = [], heat, scale = [] } = experts ?? {};
    // The disk, the last place, is drawn while it alone holds experts.
    const last = places.at(-1);
    const count = places.length - (last?.kind === "disk" && !last.experts ? 1 : 0);
    const sections = places.slice(0, count);
    const layers = every.map((layer) => layer.slice(0, count));
    const { cell, starts, width } = lay(layers, sections.length, plot.clientWidth);
    const height = HEAD + Math.max(layers.length * PITCH, 60) + 4;
    picture.setAttribute("width", width);
    picture.setAttribute("height", height);
    picture.setAttribute("viewBox", `0 0 ${width} ${height}`);
    press(heats, heat);
    tabulate(sections, layers);
    const cards = sections.some(({ kind }) => kind === "card");
    const keys = [...scale, cards].join();
    if (explained !== keys) {
      explained = keys;
      explain(legend, scale, cards);
    }
    if (!layers.length) {
      subtitle.textContent = "by layer and by the fastest place that holds them";
      picture.setAttribute("aria-label", "Experts: none yet");
      const middle = [width / 2, height / 2];
      picture.replaceChildren(label("chart__empty", ...middle, "No experts yet", "middle"));
      shown = { layers };
      clear();
      return;
    }

    subtitle.textContent =
      `by layer and by the fastest place that holds them, hottest first by ${HEATS[heat]}`;
    // Experts of one step side by side are one mark, and all marks of a step one path.
    const marks = scale.map(() => []);
    const lines = [];
    layers.forEach((layer, row) => {
      const foot = HEAD + row * PITCH + TALL;
      layer.forEach(({ steps, experts, lent }, at) => {
        const box = (from, to, tall) => {
          const [left, right] = [from, to].map((nth) => hundredth(starts[at] + nth * cell));
          return `M${left} ${foot - tall}H${right}V${foot}H${left}Z`;
        };
        for (const [step, from, to] of stretches(steps)) marks[step].push(box(from, to, TALL));
        const onLoan = new Set(lent);
        for (const [lies, from, to] of stretches(experts.map((id) => onLoan.has(id)))) {
          if (lies) lines.push(box(from, to, LINE));
        }
      });
    });
    const parts = marks.flatMap((drawn, step) =>
      drawn.length ? [svg("path", `heat__cells heat__step--${step}`, { d: drawn.join("") })] : [],
    );
    if (lines.length) parts.push(svg("path", "heat__cells heat__lent", { d: lines.join("") }));
    const held = ({ experts, lent }) =>
      `${whole(experts)} experts${lent?.experts ? `, ${whole(lent.experts)} lent` : ""}`;
    sections.forEach((section, at) => {
      parts.push(label("heat__name", starts[at], 9, section.name, "start"));
      parts.push(label("chart__tick", starts[at], 25, held(section), "start"));
      const picks = `${tenths(section.share_ppm)} of picks`;
      parts.push(label("chart__tick", starts[at], 39, picks, "start"));
    });
    parts.push(label("chart__tick", LEFT - 8, 39, "layer", "end"));
    for (let row = 0; row < layers.length; row += 5) {
      parts.push(label("chart__tick", LEFT - 8, HEAD + row * PITCH + TALL / 2, row, "end"));
    }
    const mark = svg("rect", "heat__mark", { height: TALL + 2, visibility: "hidden" });
    picture.replaceChildren(...parts, mark);
    const told = sections.map(
      (section) =>
        `${section.name} ${held(section)} with ` +
        `${tenths(section.share_ppm)} of picks`,
    );
    const by = `Experts by place and by ${HEATS[heat]}`;
    picture.setAttribute("aria-label", `${by}: ${told.join("; ")}`);
    shown = { sections, layers, cell, starts, mark };
    const still = over && layers[over.row]?.[over.section]?.experts.length > over.index;
    if (still) point(over);
    else clear();
  }

  // Shows a button for each of `heats` when there is a choice, the one of `heat` pressed.
  function press(heats, heat) {
    if (offered !== heats.join()) {
      offered = heats.join();
      const made = (heats.length > 1 ? heats : []).map((name) => {
        const button = html("button", "heat__heat", BUTTONS[name]);
        button.type = "button";
        button.value = name;
        button.addEventListener("click", () => choose(name));
        return button;
      });
      buttons.replaceChildren(...(made.length ? [html("span", "", "Heat by"), ...made] : []));
    }
    for (const button of buttons.children) {
      if (button.value) button.setAttribute("aria-pressed", String(button.value === heat));
    }
  }

  // Fills the table: a row for all layers together, then one for each layer.
  function tabulate(sections, layers) {
    const line = (kind, texts) => {
      const made = html("tr");
      made.append(...texts.map((text) => html(kind, "", text)));
      return made;
    };
    const cell = (experts, share) => `${whole(experts)} · ${tenths(share)}`;
    fill(names, line("th", ["Layer", ...sections.map(({ name }) => name)]));
    const all = sections.map((section) => cell(section.experts, section.share_ppm));
    const each = layers.map((layer, row) =>
      line("td", [row, ...layer.map((held) => cell(held.experts.length, held.share_ppm))]),
    );
    fill(rows, ...(layers.length ? [line("td", ["All", ...all]), ...each] : []));
  }

  // Shows the expert at `at`: its row, its section and its place in the row there.
  function point(at) {
    const { sections, layers, cell, starts, mark } = shown;
    over = at;
    const { experts, shares_ppm: shares, lent } = layers[at.row][at.section];
    const left = starts[at.section] + at.index * cell;
    const top = HEAD + at.row * PITCH;
    const wide = Math.max(cell, 3);
    mark.setAttribute("x", hundredth(left + cell / 2 - wide / 2));
    mark.setAttribute("y", top - 1);
    mark.setAttribute("width", hundredth(wide));
    mark.setAttribute("visibility", "visible");
    tipValue.textContent = `${percent(shares[at.index])} of the layer's picks`;
    const where = `${at.index + 1} of ${whole(experts.length)} in ${sections[at.section].name}`;
    const loan = lent.includes(experts[at.index]) ? " · in lent memory" : "";
    tipLabel.textContent = `layer ${at.row} · expert ${experts[at.index]} · ${where}${loan}`;
    tip.hidden = false;
    // The readout stands on the side of the cell that has the room, under its row or over it.
    const x = left - scroller.scrollLeft;
    const late = x > plot.clientWidth / 2;
    const low = at.row >= layers.length / 2;
    tip.style.left = `${hundredth(late ? x - 12 : x + 12)}px`;
    tip.style.top = `${low ? top - 6 : top + PITCH + 6}px`;
    tip.style.transform = `translate(${late ? "-100%" : "0"}, ${low ? "-100%" : "0"})`;
  }

  function clear() {
    over = null;
    tip.hidden = true;
    shown.mark?.setAttribute("visibility", "hidden");
  }

  // Shows the expert under the pointer.
  function hover(event) {
    const { layers, cell, starts } = shown;
    if (!layers.length) return;
    const box = picture.getBoundingClientRect();
    const [x, y] = [event.clientX - box.left, event.clientY - box.top];
    const row = Math.floor((y - HEAD) / PITCH);
    const section = starts.findLastIndex((start) => x >= start);
    const index = section < 0 ? -1 : Math.floor((x - starts[section]) / cell);
    const held = layers[row]?.[section]?.experts.length ?? 0;
    if (index >= 0 && index < held) point({ row, section, index });
    else clear();
  }

  // The expert at `nth` of a row's experts, counted through its sections in turn.
  function cellAt(row, nth) {
    let index = nth;
    for (const [section, held] of shown.layers[row].entries()) {
      if (index < held.experts.length) return index < 0 ? null : { row, section, index };
      index -= held.experts.length;
    }
    return null;
  }

  // The expert a key leads to from the one shown: `by` experts along its row, through the row's
  // sections in turn, or `rows` rows down in the same section, or the nearest that holds experts
  // there.
  function moved(by, rows) {
    const { layers } = shown;
    if (!over) return cellAt(0, 0);
    if (rows) {
      const row = Math.min(Math.max(over.row + rows, 0), layers.length - 1);
      const far = (at) => Math.abs(at - over.section);
      const filled = layers[row].flatMap((held, at) => (held.experts.length ? [at] : []));
      const section = filled.sort((a, b) => far(a) - far(b))[0];
      const last = layers[row][section].experts.length - 1;
      return { row, section, index: Math.min(over.index, last) };
    }
    const before = layers[over.row].slice(0, over.section);
    const passed = before.reduce((sum, held) => sum + held.experts.length, 0);
    return cellAt(over.row, passed + over.index + by);
  }

  picture.addEventListener("pointermove", hover);
  picture.addEventListener("pointerdown", hover);
  picture.addEventListener("pointerleave", clear);
  // The readout follows its expert as the picture scrolls.
  scroller.addEventListener("scroll", () => {
    if (over) point(over);
  });
  picture.addEventListener("focus", () => {
    if (shown.layers.length && picture.matches(":focus-visible")) point(cellAt(0, 0));
  });
  picture.addEventListener("blur", clear);
  picture.addEventListener("keydown", (event) => {
    const steps = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
    if (!steps[event.key] || !shown.layers.length) return;
    event.preventDefault();
    const next = moved(...steps[event.key]);
    if (!next) return;
    point(next);
    shown.mark.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  return draw;
}
