// The GLADOS page as it happens: the server tells what changes for as long as the page is shown.
import { show as showScene } from "./glados.js";
import { KEY, Refused, Server } from "./server.js";
import { show as showStats } from "./stats.js";

// How long to wait after the server was lost, in milliseconds.
const AGAIN = 1000;

const view = document.getElementById("glados");
const server = new Server(location.origin, () => localStorage.getItem(KEY));
// What ends the telling under way.
let telling = null;

const watched = () => !view.hidden && document.visibilityState === "visible";

// Shows only why there is nothing to show.
function away(text) {
  showScene(null, text);
  showStats(null);
}

// Shows what the server tells while the view is shown, and tries again where it stops.
async function follow() {
  if (telling || !watched()) return;
  telling = new AbortController();
  const { signal } = telling;
  try {
    for await (const { scene, stats, load, away: reason } of server.live(signal)) {
      if (scene !== undefined) showScene(scene, scene ? "" : "GLADOS has no machine to show yet.");
      if (stats) showStats(stats);
      if (load) {
        showScene(load, "");
        showStats(null);
      }
      if (reason) away(reason);
    }
  } catch (error) {
    const unkeyed = error instanceof Refused && error.status === 401;
    if (!signal.aborted) away(unkeyed ? "This server asks for an API key: give it in the chat." : error.message);
  }
  telling = null;
  setTimeout(follow, signal.aborted ? 0 : AGAIN);
}

function turn() {
  if (watched()) follow();
  else telling?.abort();
}

addEventListener("hashchange", turn);
document.addEventListener("visibilitychange", turn);
follow();
