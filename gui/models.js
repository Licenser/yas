// The models page: which model answers, and the installed ones by their families, each to be loaded with
// the LoRAs ticked for its family.
import { html } from "./charts.js";

const header = document.getElementById("model");
const line = document.getElementById("models-now");
const failure = document.getElementById("models-failure");
const list = document.getElementById("families");

const SIZE = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const COUNT = new Intl.NumberFormat("en");

// The installed models as last told, and the families drawn from them by name.
let models = [];
let drawn = "";
const families = new Map();
// The families that stand open, and the LoRAs a reader ticked for a family since a model was loaded.
const open = new Set();
const ticked = new Map();
// The name of the model being loaded, if one is.
let busy = null;
// What loads a model with LoRAs.
let load = () => {};

const family = (model) => model.family ?? model.id;
const active = (model) => (model.loras ?? []).filter((lora) => lora.active).map((lora) => lora.id);
const current = () => models.find((model) => (busy ? model.id === busy : model.loaded));

// `model` in words: its family, its version and the LoRAs it answers with.
export function words(model) {
  const loras = active(model);
  const parts = [family(model), model.about?.version, loras.length && `with ${loras.join(", ")}`];
  return parts.filter(Boolean).join(", ");
}

// The LoRAs ticked for the family `name`: as the reader left them, or those its model answers with.
function ticks(name) {
  const running = current();
  const own = running && family(running) === name ? active(running) : [];
  return ticked.get(name) ?? new Set(own);
}

// Whether `model` is loaded with other LoRAs than those ticked.
function changed(model) {
  const now = ticks(family(model));
  const has = active(model);
  return now.size !== has.length || has.some((id) => !now.has(id));
}

// Loads `model` with the LoRAs ticked, or those it was installed with where none were ever chosen.
function start(model) {
  const name = family(model);
  const running = current();
  const chosen = ticked.has(name) || (running && family(running) === name);
  const loras = (model.loras ?? []).filter((lora) => ticks(name).has(lora.id));
  load(model.id, chosen ? loras.map(({ id, scale }) => ({ id, scale })) : undefined);
}

// The row of `model`, whose last cell loads it or tells that it runs.
function row(model) {
  const { made_by, bytes, version } = about(model);
  const line = html("div", "version");
  const by = html("span", "version__by", made_by ?? "");
  by.title = made_by ?? "";
  const button = html("button", "version__load");
  button.type = "button";
  button.addEventListener("click", () => start(model));
  const state = html("span", "version__state");
  const action = html("span", "version__action");
  action.append(button, state);
  const size = bytes ? `${SIZE.format(bytes / 1e9)} GB` : "";
  line.append(html("span", "version__name", version ?? model.id), by, html("span", "version__size", size), action);
  return { model, line, button, state };
}

// What is told of `model`, by the names the page uses.
function about({ about = {} }) {
  return { ...about, made_by: about["made-by"], trained_by: about["trained-by"] };
}

// What holds for the whole family of `versions`.
function facts(versions) {
  const { trained_by, context, license } = about(versions[0]);
  const parts = [trained_by, context && `context up to ${COUNT.format(context)} tokens`, license];
  return parts.filter(Boolean).join(" · ");
}

// The section of the family `name` with its `versions`.
function section(name, versions) {
  const whole = html("details", "family");
  whole.open = open.has(name);
  whole.addEventListener("toggle", () => (whole.open ? open.add(name) : open.delete(name)));
  const head = html("summary", "family__head");
  head.append(html("h2", "family__name", name));
  const body = html("div", "family__body");
  body.append(html("p", "family__facts", facts(versions)));
  const ids = [...new Set(versions.flatMap((model) => (model.loras ?? []).map((lora) => lora.id)))];
  const boxes = ids.map((id) => {
    const box = document.createElement("input");
    box.type = "checkbox";
    box.addEventListener("change", () => {
      const now = new Set(ticks(name));
      if (box.checked) now.add(id);
      else now.delete(id);
      ticked.set(name, now);
      update();
    });
    const label = html("label", "family__lora");
    label.append(box, id);
    return { id, box, label };
  });
  if (boxes.length) {
    const loras = html("div", "family__loras");
    loras.append(html("span", "family__label", "LoRAs"), ...boxes.map(({ label }) => label));
    body.append(loras);
  }
  const rows = versions.map(row);
  body.append(...rows.map(({ line }) => line));
  whole.append(head, body);
  return { whole, rows, boxes };
}

// Tells in the rows what runs or is being loaded; `progress` says how far a load has come.
function update(progress = "") {
  const running = current();
  const named = running ? words(running) : busy;
  if (busy) line.textContent = [`Loading: ${named}`, progress].filter(Boolean).join(" – ");
  else line.textContent = running ? `Running: ${named}` : "No model is running.";
  header.textContent = busy ? `loading ${named}` : (named ?? "no model loaded");
  for (const [name, { rows, boxes }] of families) {
    const now = ticks(name);
    for (const { id, box } of boxes) {
      box.checked = now.has(id);
      box.disabled = busy !== null;
    }
    for (const { model, button, state } of rows) {
      const its = model.id === running?.id;
      const reload = its && !busy && changed(model);
      state.textContent = its && !reload ? (busy ? "loading" : "running") : "";
      button.hidden = its && !reload;
      button.textContent = reload ? "Reload" : "Load";
      button.disabled = busy !== null;
    }
  }
}

// Draws the families of the server's models `told`, unless they are as they were.
function draw(told) {
  const text = JSON.stringify(told);
  if (text === drawn) return;
  const first = !drawn;
  drawn = text;
  models = told;
  if (first && current()) open.add(family(current()));
  const names = [...new Set(models.map(family))].sort((a, b) => a.localeCompare(b));
  if (names.length === 1) open.add(names[0]);
  families.clear();
  for (const name of names) {
    const versions = models.filter((model) => family(model) === name);
    families.set(name, section(name, versions.sort((a, b) => about(a).bytes - about(b).bytes)));
  }
  list.replaceChildren(...[...families.values()].map(({ whole }) => whole));
}

// Shows the server's models `told`, of which one answers or none.
export function show(told) {
  if (busy) ticked.clear();
  busy = null;
  draw(told);
  update();
}

// Shows that `id` of the models `told` is being loaded, `progress` far.
export function loading(id, told, progress) {
  busy = id ?? "a model";
  draw(told ?? models);
  update(progress);
}

// Tells why a model was not loaded, or clears that.
export function fail(text) {
  failure.textContent = text;
  failure.hidden = !text;
}

// Has `change` load the model a reader chooses, given its name and LoRAs.
export function onLoad(change) {
  load = change;
}
