// GLADOS's drawing of the machine at work. Where each part, link and label goes and what they say comes from the
// server's scene; the page only draws.
import { fill, tell as say } from "./charts.js";

// How long a move's dot takes along its link, in milliseconds.
const RUN = 1000;
const NS = "http://www.w3.org/2000/svg";

const notice = document.getElementById("glados-notice");
const drawing = document.getElementById("glados-drawing");
const summary = document.getElementById("glados-summary");
const legend = document.getElementById("glados-legend");
const map = document.getElementById("glados-map");
const panel = document.getElementById("glados-panel");

// The colours of the GUI, taken from its style sheet so that the drawing stands on its own.
const style = getComputedStyle(document.documentElement);
const colour = (name) => style.getPropertyValue(name).trim();
const INK = colour("--ink");
const INK_2 = colour("--ink-2");
const PLANE = colour("--plane");
const SURFACE = colour("--surface");
const RAISED = colour("--raised");
const BORDER = colour("--border");
const ACCENT = colour("--accent-ink");
const MONO = colour("--mono");
// Each shade of saturation by the heat colours, the brightest for 100% and up, then that of weights a load brings.
const SHADE = ["--heat-0", "--heat-1", "--heat-2", "--heat-3", "--heat-4", "--heat-6", "--accent"].map(colour);
const GOLD = "#c9a646";
const METAL = "#9aa0aa";
const DARK = "#16171b";

function element(name, attributes = {}, parent = null) {
  const made = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attributes)) made.setAttribute(key, value);
  if (parent) parent.append(made);
  return made;
}

const rect = (parent, x, y, width, height, fill, more = {}) =>
  element("rect", { x, y, width, height, fill, ...more }, parent);

// Gold contacts along an edge: `count` bars from `x`, `y`, each `width` by `height`, `step` apart.
function contacts(group, x, y, count, width, height, step, across = true) {
  for (let at = 0; at < count; at++) {
    const [dx, dy] = across ? [at * step, 0] : [0, at * step];
    rect(group, x + dx, y + dy, width, height, GOLD);
  }
}

// An M.2 drive: the board coloured by its saturation, its controller and flash chips, its contacts.
function drive(group, w, h, body) {
  const y = h * 0.22;
  const tall = h * 0.5;
  rect(group, 8, y, w - 8, tall, body, { rx: 4, stroke: BORDER });
  contacts(group, 0, y + 4, 6, 10, 3, tall / 6 - 0.5, false);
  element("circle", { cx: w - 10, cy: y + tall / 2, r: 5, fill: PLANE, stroke: METAL }, group);
  rect(group, 26, y + 8, tall - 16, tall - 16, DARK, { rx: 2, stroke: METAL, "stroke-width": 0.6 });
  for (const x of [w * 0.38, w * 0.62]) rect(group, x, y + 6, w * 0.2, tall - 12, DARK, { rx: 2 });
}

// Memory sticks, each coloured by the saturation, with their chips and contacts.
function dimms(group, w, h, body) {
  const sticks = 3;
  const tall = (h - 8) / sticks - 4;
  for (let stick = 0; stick < sticks; stick++) {
    const y = stick * (tall + 4);
    rect(group, 0, y, w, tall, body, { rx: 2, stroke: BORDER });
    for (let chip = 0; chip < 8; chip++) rect(group, 10 + chip * ((w - 20) / 8), y + 3, (w - 20) / 8 - 5, tall - 9, DARK, { rx: 1 });
    contacts(group, 4, y + tall - 4, Math.floor((w - 8) / 4), 2, 3, 4);
    rect(group, w * 0.58, y + tall - 5, 4, 6, PLANE);
  }
}

// The memory chips of a graphics card, coloured by the saturation.
function chips(group, w, h, body) {
  const [wide, tall] = [(w - 24) / 4, (h - 8) / 2];
  for (let row = 0; row < 2; row++) {
    for (let at = 0; at < 4; at++) {
      const [x, y] = [at * (wide + 8), row * (tall + 8)];
      rect(group, x, y, wide, tall, body, { rx: 2, stroke: DARK, "stroke-width": 1.5 });
      rect(group, x + 5, y + 5, wide - 10, tall - 10, "none", { stroke: DARK, "stroke-width": 0.6 });
    }
  }
}

// A processor package: its substrate with contacts round it, the heat spreader coloured by the saturation.
function package_(group, w, h, body) {
  const side = h - 14;
  const x = 6;
  rect(group, x, 0, side, side, "#4c5a3a", { rx: 4, stroke: BORDER });
  for (let at = 0; at < 9; at++) {
    const step = (side - 16) / 8;
    for (const [cx, cy] of [[x + 8 + at * step, 3], [x + 8 + at * step, side - 3], [x + 3, 8 + at * step], [x + side - 3, 8 + at * step]]) {
      element("circle", { cx, cy, r: 1.2, fill: GOLD }, group);
    }
  }
  rect(group, x + 10, 10, side - 20, side - 20, body, { rx: 6, stroke: METAL });
  element("path", { d: `M${x + 4},${side - 4} l8,0 l-8,-8 z`, fill: GOLD }, group);
}

// The chip of a graphics card, its die coloured by the saturation.
function die(group, w, h, body) {
  const side = h - 6;
  const x = (w - side) / 2;
  rect(group, x, 0, side, side, DARK, { rx: 3, stroke: METAL });
  rect(group, x + side * 0.2, side * 0.2, side * 0.6, side * 0.6, body, { rx: 2 });
}

// A graphics card's board, with its contacts where the link to it arrives.
function drawCard(layer, { x, y, width, height }) {
  rect(layer, x, y, width, height, RAISED, { rx: 6, stroke: BORDER });
  contacts(layer, x - 6, y + 28, 9, 10, 3, 6, false);
}

const PICTURES = { drive, dimms, chips, package: package_, die };

// The bar under a part's picture on a track as long as 100%; past its end where above that.
function meter(group, w, h, { share, shade }) {
  rect(group, 0, h - 5, w, 5, BORDER, { rx: 2 });
  rect(group, 0, h - 5, Math.min(share, 1) * w, 5, SHADE[shade], { rx: 2 });
  if (share > 1) rect(group, w - 4, h - 8, 4, 11, ACCENT);
}

// What each part and link's hover panel says, by its key, as of the latest scene.
let says = new Map();
// The key of what the pointer is over, and where the pointer is.
let pointed = null;
let pointer = { x: 0, y: 0 };

// Shows the panel of what the pointer is over beside it, on the side of it where it fits.
function tell() {
  const lines = says.get(pointed);
  panel.hidden = !lines;
  if (!lines) return;
  panel.textContent = lines.join("\n");
  const { width, height } = panel.getBoundingClientRect();
  const left = pointer.x + 14 + width > innerWidth ? pointer.x - 14 - width : pointer.x + 14;
  const top = pointer.y + 14 + height > innerHeight ? pointer.y - 14 - height : pointer.y + 14;
  panel.style.left = `${Math.max(left, 0)}px`;
  panel.style.top = `${Math.max(top, 0)}px`;
}

map.addEventListener("pointermove", (event) => {
  pointed = event.target.closest("[data-hover]")?.getAttribute("data-hover") ?? null;
  pointer = { x: event.clientX, y: event.clientY };
  tell();
});
map.addEventListener("pointerleave", () => {
  pointed = null;
  tell();
});

function drawPart(layer, part, key) {
  const { x, y, width, height } = part.picture;
  const group = element("g", { transform: `translate(${x},${y})`, "data-hover": key }, layer);
  PICTURES[part.look](group, width, height - 8, SHADE[part.shade]);
  if (part.bar) meter(group, width, height, part.bar);
}

// The label's lines in the scene's lettering, on a plate.
function drawLabel(layer, label, lettering, key) {
  const { x, y, width, height } = label.frame;
  const group = element("g", { "data-hover": key }, layer);
  rect(group, x, y, width, height, SURFACE, { rx: 3, stroke: BORDER, "fill-opacity": 0.94 });
  const pad = (height - label.lines.length * lettering.line) / 2;
  label.lines.forEach((line, row) => {
    const base = y + pad + row * lettering.line + (lettering.line + 0.7 * lettering.size) / 2;
    const attributes = { x: x + pad, y: base, fill: row === 0 ? INK : INK_2, "font-family": MONO, "font-size": lettering.size };
    element("text", attributes, group).textContent = line;
  });
}

// The share of a round by which places taken in turn lie apart evenly, however many are taken.
const GOLDEN = 0.618;

const curve = ([a, b, c, d]) => `M${a.x},${a.y} C${b.x},${b.y} ${c.x},${c.y} ${d.x},${d.y}`;

// Dots `width` wide that run along the link, one of each of `colours`, forwards where they go as it is drawn, each in a
// place of its own however many there are. A group for them alone keeps each dot's run as others come and go.
function drawDots(layer, id, colours, forward, width) {
  const group = element("g", {}, layer);
  colours.forEach((fill, at) => {
    const dot = element("circle", { r: width / 2, fill, stroke: DARK }, group);
    const motion = element("animateMotion", {
      dur: `${RUN}ms`,
      begin: `-${Math.round(((at * GOLDEN) % 1) * RUN)}ms`,
      repeatCount: "indefinite",
      keyPoints: forward ? "0;1" : "1;0",
      keyTimes: "0;1",
      calcMode: "linear",
    }, dot);
    element("mpath", { href: `#${id}` }, motion);
  });
}

function drawLink(lines, moving, link, key, dot) {
  const id = `glados-${key}`;
  const d = curve(link.curve);
  const body = SHADE[link.shade];
  if (link.what.kind === "runs") {
    element("path", { id, d, fill: "none", stroke: body, "stroke-width": 4, "stroke-linecap": "round" }, lines);
  } else {
    element("path", { d, fill: "none", stroke: DARK, "stroke-width": 14, "stroke-linecap": "round" }, lines);
    element("path", { id, d, fill: "none", stroke: body, "stroke-width": 10, "stroke-linecap": "round" }, lines);
    element("path", { d, fill: "none", stroke: DARK, "stroke-width": 1.5, "stroke-dasharray": "6 4" }, lines);
    // A queue's curve runs from its first end to its second.
    for (const way of link.what.ways ?? []) {
      const colours = way.recent.map((move) => (move.by === "plan" ? INK : ACCENT));
      drawDots(moving, id, colours, way.from === link.ends[0], dot);
    }
    if (link.what.kind === "weights") drawDots(moving, id, Array(link.what.dots).fill(INK), true, dot);
  }
  element("path", { d, fill: "none", stroke: "transparent", "stroke-width": 18, "data-hover": key }, lines);
}

// Changes `shown` to what `made` is, but for what is the same, so that what stays can glide.
function morph(shown, made) {
  for (const { name } of [...shown.attributes]) if (!made.hasAttribute(name)) shown.removeAttribute(name);
  for (const { name, value } of made.attributes) if (shown.getAttribute(name) !== value) shown.setAttribute(name, value);
  const old = [...shown.childNodes];
  const next = [...made.childNodes];
  next.forEach((child, at) => {
    const its = old[at];
    if (!its) shown.append(child);
    else if (its.nodeName !== child.nodeName) its.replaceWith(child);
    else if (child.nodeType !== Node.TEXT_NODE) morph(its, child);
    else if (its.data !== child.data) its.data = child.data;
  });
  for (const gone of old.slice(next.length)) gone.remove();
}

function draw(scene) {
  say(summary, scene.summary);
  map.setAttribute("aria-label", scene.about);
  fill(
    legend,
    ...scene.shades.map((name, shade) => {
      const swatch = element("svg", { class: "heat__swatch", width: 12, height: 12, "aria-hidden": "true" });
      rect(swatch, 0, 0, 12, 12, SHADE[shade], { rx: 3 });
      const key = document.createElement("span");
      key.className = "heat__key";
      key.append(swatch, name);
      return key;
    }),
  );
  const { x: width, y: height } = scene.size;
  map.setAttribute("viewBox", `0 0 ${width} ${height}`);
  map.setAttribute("width", width);
  map.setAttribute("height", height);
  const ground = element("rect", { width, height, fill: PLANE });
  const [cards, lines, parts, moving, labels] = [0, 1, 2, 3, 4].map(() => element("g"));
  moving.setAttribute("pointer-events", "none");
  const whole = element("g");
  whole.append(ground, cards, lines, parts, moving, labels);
  for (const frame of scene.cards) drawCard(cards, frame);
  scene.links.forEach((link, at) => {
    const key = `link-${at}`;
    says.set(key, link.hover);
    drawLink(lines, moving, link, key, scene.dot);
    if (link.label) drawLabel(labels, link.label, scene.lettering, key);
  });
  scene.components.forEach((part, at) => {
    const key = `part-${at}`;
    says.set(key, part.hover);
    drawPart(parts, part, key);
    drawLabel(labels, part.label, scene.lettering, key);
  });
  if (map.firstChild) morph(map.firstChild, whole);
  else map.append(whole);
}

// Shows the scene when there is one, else `text` alone in its place.
export function show(scene, text) {
  says = new Map();
  if (scene) draw(scene);
  else map.replaceChildren();
  drawing.hidden = !scene;
  notice.textContent = text;
  notice.hidden = !text;
  tell();
}
