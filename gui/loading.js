// The model's load: the step it is at and the share placed on each side, until the model is ready.
import { html, meter } from "./charts.js";
import { Refused } from "./server.js";

// The pause between two looks at the load, in milliseconds.
const PAUSE = 500;

const card = document.getElementById("loading");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// A row of the card: `name`, a meter filled to the side's fraction, and its text.
function row(name, side) {
  const line = html("div", "meters__row");
  const filled = meter(side.fraction, `${name}: ${side.text}`);
  line.append(html("span", "meters__name", name), filled, html("span", "meters__figure", side.text));
  return line;
}

function draw(load) {
  const sides = [
    ["Memory", load.memory],
    ["VRAM", load.gpus],
  ];
  const rows = sides.filter(([, side]) => side).map(([name, side]) => row(name, side));
  card.replaceChildren(html("h2", "card__title", load.step), ...rows);
  card.hidden = false;
}

// How far `load` has come, in one line.
export function progress({ step, memory, gpus }) {
  const sides = [memory && `memory ${memory.text}`, gpus && `VRAM ${gpus.text}`];
  return [step, ...sides].filter(Boolean).join(", ");
}

// Draws the load of the model `server` answers with, and hands `each` of its steps on, until the model is
// ready, has failed, or there is none. Gives whether it `waited` for that, and the `failure` for which the model last asked for is not
// the one that answers, if so.
export async function loaded(server, each) {
  let waited = false;
  for (;;) {
    let load;
    try {
      load = await server.loading();
    } catch (error) {
      card.hidden = true;
      // The server answers 503 here only when it has no model to load.
      if (error instanceof Refused && error.status === 503) return { waited };
      throw error;
    }
    if (load.phase === "ready") {
      card.hidden = true;
      return { waited, failure: load.failure };
    }
    draw(load);
    if (load.phase === "failed") return { waited, failure: load.failure };
    waited = true;
    await each(load);
    await sleep(PAUSE);
  }
}
