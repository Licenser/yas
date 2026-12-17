// The chat: sends the conversation and shows each answer as the server writes it.
import { html } from "./charts.js";
import { copyButton } from "./copy.js";
import { loaded } from "./loading.js";
import { KEY, Refused, Server } from "./server.js";

// The pause between two translations of an answer that is still being written, in milliseconds.
const PAUSE = 150;
// Where the browser keeps the thinking budget between visits.
const BUDGET = "yas-thinking-budget";

const list = document.getElementById("messages");
const notice = document.getElementById("notice");
const model = document.getElementById("model");
const hello = document.getElementById("hello");
const keyForm = document.getElementById("key");
const keyText = document.getElementById("key-text");
const composer = document.getElementById("composer");
const entry = document.getElementById("entry");
const budget = document.getElementById("budget");
const send = document.getElementById("send");
const stop = document.getElementById("stop");
const fresh = document.getElementById("new");

const server = new Server(location.origin, () => localStorage.getItem(KEY));
// The conversation on the screen, as the server takes it.
let messages = [];
// Ends the answer being written, while there is one.
let end = null;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function say(text) {
  notice.textContent = text;
  notice.hidden = !text;
}

// Shows why the server refused, and asks for the key when that is what it lacks.
function refused(error) {
  const unkeyed = error instanceof Refused && error.status === 401;
  keyForm.hidden = !unkeyed;
  say(unkeyed ? "This server asks for an API key." : error.message);
  if (unkeyed) keyText.focus();
}

// Names the model once its load is done, which is drawn until then, and lights the sign when there
// is one.
async function greet() {
  try {
    await loaded(server);
    const name = await server.model();
    model.textContent = name ?? "no model loaded";
    hello.textContent = name ? `${name} is ready.` : "No model is loaded.";
    document.documentElement.classList.toggle("lit", Boolean(name));
  } catch (error) {
    refused(error);
  }
}

// Adds a message of `role` to the list: the message, and where its reasoning, its text and its
// figures go.
function add(role) {
  const message = document.createElement("article");
  message.className = `message message--${role}`;
  const thinking = document.createElement("details");
  thinking.className = "thinking";
  thinking.hidden = true;
  const title = document.createElement("summary");
  title.textContent = "Thinking";
  const thought = document.createElement("div");
  thought.className = "thinking__text";
  thinking.append(title, thought);
  const text = document.createElement("div");
  text.className = role === "assistant" ? "message__text answer" : "message__text";
  const meta = document.createElement("footer");
  meta.className = "message__meta";
  message.append(thinking, text, meta);
  list.append(message);
  return { message, thinking, thought, text, meta };
}

// Makes `change`, then keeps the list at its end if it was there before.
function following(change) {
  const atEnd = list.scrollHeight - list.scrollTop - list.clientHeight < 48;
  change();
  if (atEnd) list.scrollTop = list.scrollHeight;
}

// Shows `answer` in the parts of its message, its reasoning as it is and its text as the server's
// HTML, again whenever one has grown, until it is whole. The reasoning folds once the text begins.
async function draw(answer, { thinking, thought, text }) {
  let shown = "";
  let reasoned = "";
  while (!answer.whole || shown !== answer.content || reasoned !== answer.thought) {
    if (reasoned !== answer.thought) {
      const first = !reasoned;
      reasoned = answer.thought;
      following(() => {
        if (first) thinking.open = true;
        thinking.hidden = false;
        thought.textContent = reasoned;
      });
    }
    if (!shown && answer.content) thinking.open = false;
    if (shown !== answer.content) {
      const content = answer.content;
      const translated = await server.html(content).catch(() => null);
      following(() => {
        text.classList.toggle("answer--plain", translated === null);
        if (translated === null) text.textContent = content;
        else text.innerHTML = translated;
      });
      shown = content;
    }
    if (!answer.whole) await sleep(PAUSE);
  }
}

// What an answer took and how it ended, for the line under it: each figure with its name in front
// and what it counts behind it.
function figures(usage, timings, finish) {
  const count = (tokens) => tokens.toLocaleString("en");
  const parts = [];
  const figure = (name, value, unit) => {
    const part = html("span", "figure", `${name} `);
    part.append(html("strong", "figure__value", value), ` ${unit}`);
    parts.push(part);
  };
  const pace = (name, speed) => {
    if (speed === undefined) return;
    const digits = { maximumFractionDigits: speed < 100 ? 1 : 0 };
    figure(name, speed.toLocaleString("en", digits), "tok/s");
  };
  if (usage) {
    const kept = usage.prompt_tokens_details?.cached_tokens ?? 0;
    pace("decode", timings?.predicted_per_second);
    pace("prefill", timings?.prompt_per_second);
    figure("answer", count(usage.completion_tokens), "tokens");
    figure("prompt", count(usage.prompt_tokens), `tokens, ${count(kept)} kept`);
  }
  const ended = finish === "length" ? "cut at the token limit" : finish;
  if (ended && ended !== "stop") parts.push(html("span", "figure figure--ended", ended));
  return parts;
}

// Puts a button on each code block of the answer in `text` that copies it.
function copyable(text) {
  for (const code of text.querySelectorAll("pre")) {
    const box = html("div", "code");
    code.replaceWith(box);
    box.append(code, copyButton("this code", () => code.textContent.trimEnd()));
  }
}

function grow() {
  entry.style.height = "auto";
  entry.style.height = `${entry.scrollHeight}px`;
}

function busy(on) {
  send.hidden = on;
  stop.hidden = !on;
}

// Sends the conversation with the entry as its next message, and shows the answer.
async function ask() {
  const content = entry.value.trim();
  if (!content || end) return;
  const talk = messages;
  talk.push({ role: "user", content });
  const asked = add("user");
  asked.text.textContent = content;
  const answered = add("assistant");
  answered.message.classList.add("message--live");
  list.scrollTop = list.scrollHeight;
  entry.value = "";
  grow();
  say("");

  const answer = { thought: "", content: "", whole: false };
  const control = new AbortController();
  end = () => control.abort();
  busy(true);
  const drawing = draw(answer, answered);
  let usage = null;
  let timings = null;
  let finish = null;
  try {
    for await (const event of server.answer(talk, Number(budget.value), control.signal)) {
      if (event.thought) answer.thought += event.thought;
      if (event.text) answer.content += event.text;
      if (event.finish) finish = event.finish;
      if (event.usage) ({ usage, timings } = event);
    }
  } catch (error) {
    if (control.signal.aborted) finish = "stopped";
    else refused(error);
  }
  answer.whole = true;
  await drawing;
  answered.message.classList.remove("message--live");
  end = null;
  busy(false);

  if (answer.content) {
    talk.push({ role: "assistant", content: answer.content });
    const whole = copyButton("this answer", () => answer.content);
    following(() => {
      copyable(answered.text);
      answered.meta.replaceChildren(...figures(usage, timings, finish), whole);
    });
  } else {
    // An unanswered message goes back to the entry, so the conversation holds what was answered.
    talk.pop();
    asked.message.remove();
    answered.message.remove();
    if (talk === messages && !entry.value) entry.value = content;
    grow();
  }
  entry.focus();
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
entry.addEventListener("input", grow);
entry.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
});
budget.value = localStorage.getItem(BUDGET) ?? "";
// A kept budget the menu does not offer selects nothing.
if (budget.selectedIndex === -1) budget.value = "";
budget.addEventListener("change", () => localStorage.setItem(BUDGET, budget.value));
stop.addEventListener("click", () => end?.());
fresh.addEventListener("click", () => {
  end?.();
  messages = [];
  list.replaceChildren();
  say("");
  entry.focus();
});
keyForm.addEventListener("submit", (event) => {
  event.preventDefault();
  localStorage.setItem(KEY, keyText.value);
  keyText.value = "";
  keyForm.hidden = true;
  say("");
  greet();
});
greet();
