// The catalog page: what can be downloaded, by its families, and how far each download is.
import { fill, html, tell } from "./charts.js";
import { row, rowButton, section } from "./families.js";
import { KEY, Refused, Server } from "./server.js";

// The pause between two looks at the catalog, in milliseconds.
const EVERY = 1000;
// How long a button rests once pressed, so that a double click does not also press what it says next.
const REST = 600;
// What the button says for each action the server offers.
const SAID = { download: "Download", continue: "Continue", stop: "Stop" };

// What of an offer tells how it stands, while the rest is as its catalog has it.
const PASSING = new Set(["told", "action", "failure"]);

const view = document.getElementById("catalog");
const place = document.getElementById("catalog-place");
const noted = document.getElementById("catalog-notes");
const failure = document.getElementById("catalog-failure");
const list = document.getElementById("catalog-families");

const server = new Server(location.origin, () => localStorage.getItem(KEY));
// The families that stand open, the rows by what they offer, and the families that they were drawn for.
const open = new Set();
const rows = new Map();
let drawn = "";
// How often the server was asked: an answer that a later one has overtaken is not drawn.
let asked = 0;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function fail(text) {
  tell(failure, text);
  failure.hidden = !text;
}

// The row of `offer`, and what tells in it how the offer stands.
function add(offer) {
  const its = { action: null };
  its.told = html("span", "offer__told");
  its.button = rowButton(() => press(offer.id));
  its.failure = html("p", "offer__failure");
  const last = html("span", "offer__last");
  last.append(its.told, its.button);
  const name = `${offer.version}${offer.lora ? " (LoRA)" : ""}${offer.from ? ` · from ${offer.from}` : ""}`;
  const line = row(name, offer["made-by"], offer.bytes, last);
  line.classList.add("offer");
  rows.set(offer.id, its);
  return [line, its.failure];
}

// Draws the sections of `families`. Those with a download begun stand open, or all where there is none.
function build(families) {
  const begun = families.filter(({ offers }) =>
    offers.some(({ action, failure }) => failure || action === "stop" || action === "continue"));
  if (!drawn) for (const { family } of begun.length ? begun : families) open.add(family);
  rows.clear();
  list.replaceChildren(...families.map((its) => {
    const { whole, body } = section(its.family, its, open);
    body.append(...its.offers.flatMap(add));
    return whole;
  }));
}

// Draws the catalogs as told.
function draw({ folder, free, notes, families }) {
  tell(place, `Downloads go to ${folder}${free ? `, ${free} free` : ""}`);
  fill(noted, ...notes.map((note) => html("p", "", note)));
  const offers = families.flatMap((family) => family.offers);
  const lasting = JSON.stringify(families, (key, value) => (PASSING.has(key) ? undefined : value));
  if (lasting !== drawn) build(families);
  drawn = lasting;
  for (const { id, told, action, failure } of offers) {
    const its = rows.get(id);
    its.action = action;
    tell(its.told, told);
    its.button.hidden = !action;
    its.button.textContent = SAID[action] ?? "";
    tell(its.failure, failure ?? "");
    its.failure.hidden = !failure;
  }
}

// Draws what `request` gives.
async function ask(request) {
  asked += 1;
  const mine = asked;
  const told = await request;
  if (mine === asked) draw(told);
}

// Has the server do what the button of `id` says.
async function press(id) {
  const { action, button } = rows.get(id);
  button.disabled = true;
  fail("");
  const done = ask(server.order(id, action)).catch((error) => fail(error.message));
  await Promise.all([done, sleep(REST)]);
  button.disabled = false;
}

// The timer of the next look, and whether a look is under way.
let next = null;
let looking = false;
// Whether the last look failed, the reason for which is shown until one does not.
let lost = false;

// Looks at the catalog while the view is shown, and again after a pause.
async function look() {
  next = null;
  if (looking || view.hidden || document.visibilityState !== "visible") return;
  looking = true;
  try {
    await ask(server.catalog());
    if (lost) fail("");
    lost = false;
  } catch (error) {
    const unkeyed = error instanceof Refused && error.status === 401;
    fail(unkeyed ? "This server asks for an API key: give it in the chat." : error.message);
    lost = true;
  }
  looking = false;
  next = setTimeout(look, EVERY);
}

function wake() {
  if (next === null) look();
}

addEventListener("hashchange", wake);
document.addEventListener("visibilitychange", wake);
wake();
