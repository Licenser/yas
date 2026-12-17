// Types a text that is still growing: word by word, at the pace it comes in.
import { html } from "./charts.js";

// How far the typing stays behind the text, how fast it takes up a new pace, and how long a word
// keeps each colour of its glow, in milliseconds.
const BEHIND = 350;
const EASE = 120;
const GLOW = 90;
// The slowest typing, in letters a millisecond.
const SLOWEST = 0.06;
// The glow's colours in the style sheet, newest first.
const GLOWS = ["typed-1", "typed-2", "typed-3"];

// The blocks of `markup`, which the server wrote; text that stands in none is one of its own.
export function parsed(markup) {
  const template = document.createElement("template");
  template.innerHTML = markup;
  const nodes = [...template.content.childNodes];
  const told = nodes.filter((node) => node instanceof Element || node.data?.trim());
  return told.map((node) => (node instanceof Element ? node : html("span", "", node.data)));
}

// A block for each line of a plain `text`.
export const lines = (text) => text.split(/(?<=\n)/).map((line) => html("div", "", line));

const letters = (node) => node.textContent.length;

// The start of `block` as far as `count` letters reach, and on to the end of the word they end in.
// A table's row comes whole, so that its columns hold still.
function start(block, count) {
  const texts = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
  let text = texts.nextNode();
  while (text.length < count) {
    count -= text.length;
    text = texts.nextNode();
  }
  const range = document.createRange();
  range.selectNodeContents(block);
  const row = text.parentElement?.closest("tr");
  if (row) range.setEndAfter(row);
  else range.setEnd(text, count + text.data.slice(count).match(/^\S{0,16}/u)[0].length);
  const part = block.cloneNode(false);
  part.append(range.cloneContents());
  return part;
}

// The innermost element that the last letter of `node` stands in.
function innermost(node) {
  for (;;) {
    let last = node.lastChild;
    while (last instanceof Text && !last.data.trim()) last = last.previousSibling;
    if (!last || last instanceof Text) return node;
    node = last;
  }
}

// Types into `place`. Gives the function that takes the blocks of the text as far as it has come,
// and the one that waits until all of them are typed.
export function typing(place) {
  const cursor = html("span", "cursor");
  let blocks = [];
  let size = 0;
  // The blocks that stand whole, the letters in them, and the letters in the place.
  let whole = 0;
  let before = 0;
  let shown = 0;
  // The letters typed by now, and the typing's speed in letters a millisecond.
  let at = 0;
  let speed = 0;
  // When the last frame was, while there are any, and who waits for the typing's end.
  let last = null;
  let ended = null;
  // When the latest words were typed, and the letters that stood before each.
  let fresh = [];

  function give(next) {
    cursor.remove();
    let same = 0;
    before = 0;
    while (same < whole && next[same] && place.childNodes[same].isEqualNode(next[same])) {
      before += letters(next[same]);
      same += 1;
    }
    whole = same;
    blocks = next;
    size = blocks.reduce((sum, block) => sum + letters(block), 0);
    at = Math.min(at, size);
    show();
    if (last !== null) return;
    last = performance.now();
    requestAnimationFrame(step);
  }

  // Puts the letters typed by now into the place, and the cursor after them.
  function show() {
    cursor.remove();
    while (place.childNodes.length > whole) place.lastChild.remove();
    while (whole < blocks.length && before + letters(blocks[whole]) <= at) {
      before += letters(blocks[whole]);
      place.append(document.importNode(blocks[whole], true));
      whole += 1;
    }
    shown = before;
    if (whole < blocks.length && at > before) {
      const part = start(blocks[whole], Math.ceil(at - before));
      shown += letters(part);
      place.append(part);
    }
    if (shown) innermost(place).append(cursor);
  }

  function step(now) {
    const passed = Math.max(now - last, 0);
    last = now;
    // Once the text is whole the typing does not slow down towards its end.
    const pace = Math.max((size - at) / BEHIND, SLOWEST, ended ? speed : 0);
    speed += (pace - speed) * Math.min(passed / EASE, 1);
    at = Math.min(at + speed * passed, size);
    if (at > shown) {
      fresh.push({ now, from: shown });
      show();
    }
    glow(now);
    if (at < size || fresh.length) {
      requestAnimationFrame(step);
      return;
    }
    last = null;
    ended?.();
  }

  // Colours the latest words by the time since they were typed.
  function glow(now) {
    if (!CSS.highlights) {
      fresh = [];
      return;
    }
    fresh = fresh.filter((word) => now - word.now < GLOW * GLOWS.length);
    const ranges = GLOWS.map(() => []);
    const texts = document.createTreeWalker(place, NodeFilter.SHOW_TEXT);
    let end = shown;
    for (let text = fresh.length ? texts.lastChild() : null; text; text = texts.previousNode()) {
      const first = end - text.length;
      fresh.forEach((word, nth) => {
        const from = Math.max(word.from, first);
        const to = Math.min(fresh[nth + 1]?.from ?? shown, end);
        if (from >= to) return;
        const range = new StaticRange({
          startContainer: text,
          startOffset: from - first,
          endContainer: text,
          endOffset: to - first,
        });
        ranges[Math.floor((now - word.now) / GLOW)].push(range);
      });
      end = first;
      if (end <= fresh[0].from) break;
    }
    GLOWS.forEach((name, nth) => CSS.highlights.set(name, new Highlight(...ranges[nth])));
  }

  // Waits until every block is typed, and takes the cursor away.
  async function typed() {
    if (last !== null) await new Promise((resolve) => (ended = resolve));
    cursor.remove();
  }

  return { give, typed };
}
