// The stats: asks the server what it has counted and measured and where its experts are, and
// draws it while it is shown.
import { lineChart, meter } from "./charts.js";
import { heatmap } from "./experts.js";
import { KEY, Refused, Server } from "./server.js";

// The pause between two looks at the stats, in milliseconds.
const EVERY = 2000;

const view = document.getElementById("stats");
const notice = document.getElementById("stats-notice");
const tiles = document.getElementById("tiles");
const memory = document.getElementById("memory");

const server = new Server(location.origin, () => localStorage.getItem(KEY));

const COMPACT = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const count = (value) => COMPACT.format(value);
const whole = (value) => Math.round(value).toLocaleString("en");
const fixed = (value, digits = 1) =>
  value.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const gib = (bytes) => fixed(bytes / 2 ** 30);
// The parts of a note that there are, joined.
const notes = (...parts) => parts.filter(Boolean).join(" · ");

// The time of day at `ms` on the clock, with the day when that is another one than today.
function clock(ms) {
  const time = new Date(ms);
  const today = time.toDateString() === new Date().toDateString();
  const day = today ? {} : { day: "numeric", month: "short" };
  const parts = { ...day, hour: "2-digit", minute: "2-digit", second: "2-digit" };
  return time.toLocaleString("en-GB", parts);
}

// A length of time in its two largest units.
function span(seconds) {
  const units = [["d", 86400], ["h", 3600], ["min", 60], ["s", 1]];
  const at = units.findIndex(([, size]) => seconds >= size);
  if (at < 0) return "0 s";
  const [[name, size], next] = [units[at], units[at + 1]];
  const first = Math.floor(seconds / size);
  const rest = next ? Math.floor((seconds - first * size) / next[1]) : 0;
  return rest ? `${first} ${name} ${rest} ${next[0]}` : `${first} ${name}`;
}

// An element `name` of class `cls` that reads `text`.
function element(name, cls, text = "") {
  const made = document.createElement(name);
  made.className = cls;
  made.textContent = text;
  return made;
}

// Adds a tile named `label` to the row: where its value, its meter and the note under it go.
function tile(label) {
  const box = element("div", "tile");
  const value = element("div", "tile__value", "–");
  const bar = element("div", "tile__meter");
  const note = element("div", "tile__note");
  box.append(element("div", "tile__label", label), value, bar, note);
  tiles.append(box);
  return { value, bar, note };
}

// A row of a meter list: `name`, a meter filled to `part` of `all`, and `figure`.
function row(name, part, all, figure) {
  const line = element("div", "meters__row");
  const filled = meter(all ? part / all : 0, `${name}: ${figure}`);
  const told = element("span", "meters__figure", figure);
  line.append(element("span", "meters__name", name), filled, told);
  return line;
}

const memoryTitle = element("h2", "card__title", "Memory");
memory.append(memoryTitle);
const decodeTile = tile("Decode, last answer");
const promptTile = tile("Prompt, last read");
const answersTile = tile("Answers");
const tokensTile = tile("Answer tokens");
const keptTile = tile("Prompt tokens kept");
const upTile = tile("Up for");
const drawDecode = lineChart(document.getElementById("decode"), {
  title: "Decode",
  subtitle: "tokens per second, by answer",
  unit: "tok/s",
  format: (pace) => fixed(pace),
});
const drawPrompt = lineChart(document.getElementById("prompt"), {
  title: "Prompt",
  subtitle: "tokens per second, by answer",
  unit: "tok/s",
  format: whole,
});

const drawExperts = heatmap(document.getElementById("experts"), choose);

// The stats drawn last, and the answers and width the charts were drawn for.
let last = null;
let charted = "";
// The heat the experts are asked by, none until one is chosen; the telling and heat they were
// asked for last, the experts that gave, and the experts and width the heatmap was drawn for.
let heat = null;
let asked = "";
let experts = null;
let placed = "";

// Draws what the server has counted and measured.
function draw(stats) {
  const { answers, tokens, recent } = stats;
  last = stats;

  const pace = stats.decode_tokens_per_second;
  const decoded = recent.findLast((answer) => answer.decode_tokens_per_second !== null);
  decodeTile.value.textContent = decoded ? `${fixed(decoded.decode_tokens_per_second)} tok/s` : "–";
  decodeTile.note.textContent =
    notes(
      decoded && `${whole(decoded.decoded)} tokens`,
      pace !== null && `mean ${fixed(pace)} tok/s`,
    ) || "no answer yet";
  const speed = stats.prompt_tokens_per_second;
  const read = recent.findLast((answer) => answer.prompt_tokens_per_second !== null);
  promptTile.value.textContent = read ? `${whole(read.prompt_tokens_per_second)} tok/s` : "–";
  promptTile.note.textContent =
    notes(
      read && `${whole(read.read)} tokens`,
      speed !== null && `mean ${whole(speed)} tok/s`,
    ) || "no prompt read yet";
  answersTile.value.textContent = whole(answers.finished + answers.cut);
  answersTile.note.textContent =
    notes(
      answers.in_flight && `${whole(answers.in_flight)} in flight`,
      answers.cut && `${whole(answers.cut)} cut short`,
      answers.turned_away && `${whole(answers.turned_away)} turned away`,
    ) || "none in flight";
  tokensTile.value.textContent = count(tokens.answer);
  tokensTile.note.textContent = `after ${count(tokens.prompt)} prompt tokens`;
  const share = tokens.prompt ? tokens.kept / tokens.prompt : 0;
  const held = `${count(tokens.kept)} of ${count(tokens.prompt)}`;
  keptTile.value.textContent = tokens.prompt ? `${fixed(100 * share, 0)}%` : "–";
  keptTile.bar.replaceChildren(meter(share, `Prompt tokens kept: ${held}`));
  keptTile.note.textContent = `${held} tokens`;
  upTile.value.textContent = span(stats.uptime_seconds);

  const mark = `${recent.length} ${recent.at(-1)?.ended_unix_ms} ${view.clientWidth}`;
  if (mark !== charted) {
    charted = mark;
    const decodes = recent.map((answer) => ({
      value: answer.decode_tokens_per_second,
      when: clock(answer.ended_unix_ms),
      detail: `${whole(answer.decoded)} tokens`,
    }));
    drawDecode(decodes, pace);
    const reads = recent.map((answer) => ({
      value: answer.prompt_tokens_per_second,
      when: clock(answer.ended_unix_ms),
      detail: `${whole(answer.read)} tokens read`,
    }));
    drawPrompt(reads, speed);
  }

  const sizes = (used, total) => `${gib(used)} of ${gib(total)} GiB`;
  const rows = stats.gpus.map((gpu) => {
    const name = `GPU ${gpu.ordinal} · ${gpu.name}`;
    return row(name, gpu.used_bytes, gpu.total_bytes, sizes(gpu.used_bytes, gpu.total_bytes));
  });
  if (stats.host) {
    const { resident_bytes: resident, total_bytes: all } = stats.host;
    rows.push(row("Host · this process", resident, all, sizes(resident, all)));
  }
  memory.replaceChildren(memoryTitle, ...rows);
}

// Draws the experts when they or the view's width are new.
function place() {
  const mark = `${experts?.version} ${experts?.heat} ${view.clientWidth}`;
  if (mark === placed) return;
  placed = mark;
  drawExperts(experts);
}

function say(text) {
  notice.textContent = text;
  notice.hidden = !text;
}

// The timer of the next look, and whether a look is under way.
let next = null;
let looking = false;

// Looks at the stats while the view is shown, and again after a pause.
async function look() {
  next = null;
  if (looking || view.hidden || document.visibilityState !== "visible") return;
  looking = true;
  try {
    const stats = await server.stats();
    draw(stats);
    // The experts are asked for when the engine has told of them anew, or by another heat.
    const told = `${stats.experts_version} ${heat}`;
    if (told !== asked) {
      experts = await server.experts(heat);
      asked = told;
    }
    place();
    say("");
  } catch (error) {
    const unkeyed = error instanceof Refused && error.status === 401;
    say(unkeyed ? "This server asks for an API key: give it in the chat." : error.message);
  }
  looking = false;
  next = setTimeout(look, EVERY);
}

function wake() {
  if (next === null) look();
}

// Asks for the experts by `chosen` at once; a look under way is followed by one that does.
function choose(chosen) {
  heat = chosen;
  if (looking) return;
  clearTimeout(next);
  look();
}

addEventListener("hashchange", wake);
document.addEventListener("visibilitychange", wake);
// The view's width is known once it is shown: the charts are drawn for it then, and anew
// whenever it changes.
new ResizeObserver(() => {
  if (view.hidden) return;
  if (last) draw(last);
  else for (const blank of [drawDecode, drawPrompt]) blank([], null);
  place();
}).observe(view);
wake();
