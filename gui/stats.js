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
const lanes = document.getElementById("lanes");
const plan = document.getElementById("plan");

const server = new Server(location.origin, () => localStorage.getItem(KEY));

const COMPACT = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const count = (value) => COMPACT.format(value);
const whole = (value) => Math.round(value).toLocaleString("en");
const fixed = (value, digits = 1) =>
  value.toLocaleString("en", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const gib = (bytes) => fixed(bytes / 2 ** 30);
const speed = (bytes) => `${fixed(bytes / 1e9, 2)} GB/s`;
const size = (bytes) =>
  bytes < 2 ** 20 ? `${whole(bytes / 2 ** 10)} KiB` : `${whole(bytes / 2 ** 20)} MiB`;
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
const lanesTitle = element("h2", "card__title", "Lanes");
const planTitle = element("h2", "card__title", "Plan");
const planNote = element("span", "chart__subtitle");
const everyStep = folded("Moves of every step");
const once = folded("Moves that led to the plan");
const answersTile = tile("Answers");
const tokensTile = tile("Answer tokens");
const keptTile = tile("Prompt tokens kept");
const upTile = tile("Up for");
const drawDecode = lineChart(document.getElementById("decode"), {
  title: "Decode",
  subtitle: "the last answer, and those before it",
  unit: "tok/s",
  format: (pace) => fixed(pace),
});
const drawPrompt = lineChart(document.getElementById("prompt"), {
  title: "Prompt",
  subtitle: "the last one read, and those before it",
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
    drawDecode(decodes, stats.decode_tokens_per_second);
    const reads = recent.map((answer) => ({
      value: answer.prompt_tokens_per_second,
      when: clock(answer.ended_unix_ms),
      detail: `${whole(answer.read)} tokens read`,
    }));
    drawPrompt(reads, stats.prompt_tokens_per_second);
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
  // The conversations kept between answers: on the GPUs of all their memory, and in host memory of
  // the room they have there.
  const kept = stats.conversations;
  if (kept.on_gpu || kept.saved) {
    const cards = stats.gpus.reduce((sum, gpu) => sum + gpu.total_bytes, 0);
    const { gpu_bytes: held, host_bytes: saved, host_room_bytes: room } = kept;
    const [onGpu, shelved] = [kept.on_gpu, kept.saved].map(whole);
    rows.push(row(`Conversations · ${onGpu} on the GPU`, held, cards, `${gib(held)} GiB`));
    rows.push(row(`Conversations · ${shelved} saved`, saved, room, sizes(saved, room)));
  }
  memory.replaceChildren(memoryTitle, ...rows);
  measured(stats);
  planned(stats.plan);
}

// A row for each number of tokens that `times` of a part of a step were taken with.
function around(name, times) {
  return times.map(({ tokens, milliseconds: ms, age_seconds: age }) =>
    row(`${name}, steps of ${whole(tokens)}`, ms, ms, `${fixed(ms, 3)} ms · ${span(age)} ago`));
}

// A row for each number of tokens that layers were timed with: what a layer takes besides its experts
// on average, against the slowest layer, and how old the oldest time of it is.
function besides(layers) {
  const by = Map.groupBy(layers, (layer) => layer.tokens);
  return [...by].map(([tokens, timed]) => {
    const took = timed.map((layer) => layer.milliseconds);
    const mean = took.reduce((sum, ms) => sum + ms, 0) / took.length;
    const age = Math.max(...timed.map((layer) => layer.age_seconds));
    const name = `A layer besides its experts, steps of ${whole(tokens)}`;
    return row(name, mean, Math.max(...took), `${fixed(mean, 3)} ms · ${span(age)} ago`);
  });
}

// A row for each place's room for experts as it stands, against the largest, and how many copies or
// reads of experts go at once there.
function rooms(cards, host) {
  const places = cards.map((card) => {
    const { room_bytes: room, lent_bytes: lent, copies_at_once: copies } = card;
    const also = lent ? ` and ${gib(lent)} lent` : "";
    const text = `${gib(room)}${also} GiB · copies at once: ${whole(copies)}`;
    return [`GPU ${card.ordinal} · room for experts`, room + lent, text];
  });
  if (host.room_bytes) {
    const reads = host.reads_at_once;
    const text = notes(`${gib(host.room_bytes)} GiB`, reads && `reads at once: ${whole(reads)}`);
    places.push(["Host · room for experts", host.room_bytes, text]);
  }
  const largest = Math.max(0, ...places.map(([, bytes]) => bytes));
  return places.map(([name, bytes, text]) => row(name, bytes, largest, text));
}

// Draws how fast yas has measured the ways experts go and the places that run them, each against
// the fastest, and how old each speed is, after the room of each place; runs at the largest size of
// work timed. Hidden while nothing is measured.
function measured(stats) {
  const told = [];
  for (const read of stats.disk_reads) {
    told.push([`Disk · ${whole(read.readers)} at once, at the load`, read]);
  }
  const { cards = [], host = {} } = stats.lanes ?? {};
  for (const read of host.from_disk ?? []) {
    const { experts } = read;
    const many = experts === 1 ? "an expert" : `${whole(experts)} experts and up at once`;
    told.push([`Host · reads ${many} from disk`, read]);
  }
  for (const { ordinal, from_host: up = [], to_host: down = [], passes = [], steps = [] } of cards) {
    for (const copied of up) {
      told.push([`GPU ${ordinal} · copies from host, ${size(copied.bytes)} and up`, copied]);
    }
    for (const copied of down) {
      told.push([`GPU ${ordinal} · copies to host, ${size(copied.bytes)} and up`, copied]);
    }
    told.push([`GPU ${ordinal} · runs experts in passes`, passes.at(-1)]);
    told.push([`GPU ${ordinal} · runs experts in steps`, steps.at(-1)]);
  }
  told.push(["Host · runs experts in passes", host.passes?.at(-1)]);
  told.push(["Host · runs experts in steps", host.steps?.at(-1)]);
  const known = told.filter(([, timed]) => timed);
  const fastest = Math.max(0, ...known.map(([, timed]) => timed.bytes_per_second));
  const rows = known.map(([name, { bytes_per_second: bytes, age_seconds: age }]) =>
    row(name, bytes, fastest, `${speed(bytes)} · ${span(age)} ago`));
  for (const { ordinal, table_update: took } of cards) {
    if (!took) continue;
    const { milliseconds: ms, age_seconds: age } = took;
    rows.push(row(`GPU ${ordinal} · updates a layer's table`, ms, ms, `${fixed(ms, 3)} ms · ${span(age)} ago`));
  }
  rows.unshift(...rooms(cards, host));
  rows.push(...around("Before the first layer", stats.lanes?.begins ?? []));
  rows.push(...besides(stats.lanes?.layers ?? []));
  rows.push(...around("After the last layer", stats.lanes?.heads ?? []));
  if (stats.sampling) {
    const { milliseconds: ms, age_seconds: age } = stats.sampling;
    rows.push(row("Sampling a token", ms, ms, `${fixed(ms, 3)} ms · ${span(age)} ago`));
  }
  lanes.hidden = !rows.length;
  lanes.replaceChildren(lanesTitle, ...rows);
}

// A table of moves that `name` unfolds.
function folded(name) {
  const box = element("details", "chart__table");
  const summary = element("summary", "");
  const grid = document.createElement("table");
  box.append(summary, grid);
  return { name, box, summary, grid };
}

// The part of a step that the plan calls `part`.
function partName(part) {
  if (part === "begin") return "the step";
  return part === "head" || part === "sampling" ? part : `layer ${part.layer}`;
}

// Where `move` takes its expert or takes it from.
function goes({ way, gpu }) {
  return `${way} ${gpu === null ? "memory" : `GPU ${gpu}`}`;
}

// Draws `moves` in `table`, hidden where there are none.
function tabulate({ name, box, summary, grid }, moves) {
  box.hidden = !moves.length;
  summary.textContent = `${name}: ${whole(moves.length)}`;
  const line = (cell, texts) => {
    const made = element("tr", "");
    made.append(...texts.map((text) => element(cell, "", text)));
    return made;
  };
  const edge = ({ item, edge: end }) => `${partName(item)}'s ${end}`;
  const rows = moves.map((move) => {
    const { row: layer, expert, after, by } = move;
    const due = `${edge(by.moment)}${by.cycles ? ", next step" : ""}`;
    return line("td", [`${layer}`, `${expert}`, goes(move), edge(after), due]);
  });
  grid.replaceChildren(line("th", ["Layer", "Expert", "Goes", "Not before", "Due by"]), ...rows);
}

// Draws the plan that the last answer's steps went by, and what each part of a step waited for, against
// the longest. Hidden where they went by none.
function planned(told) {
  plan.hidden = !told;
  if (!told) return;
  const { steps, plans, waits } = told;
  const longest = Math.max(0, ...waits.map((wait) => wait.milliseconds));
  const rows = waits.map(({ part, steps: waited, milliseconds: ms, for: move }) => {
    const last = move && `last for expert ${move.expert} of layer ${move.row} ${goes(move)}`;
    const text = notes(`${fixed(ms / steps, 3)} ms a step`, `${whole(waited)} steps waited`, last);
    return row(`Before ${partName(part)}`, ms, longest, text);
  });
  const count = `the last answer's ${whole(steps)} steps went by ${whole(plans)} plans`;
  planNote.textContent = notes(count, waits.length ? "" : "no step waited for a move");
  tabulate(everyStep, told.every_step);
  tabulate(once, told.once);
  plan.replaceChildren(planTitle, planNote, ...rows, everyStep.box, once.box);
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
