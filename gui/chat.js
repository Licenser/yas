// The chat: sends the conversation and shows each answer as the server writes it.
import { html } from "./charts.js";
import { blank, chatList, keep, open, picturesOf, shown as lastShown } from "./chats.js";
import { copyButton } from "./copy.js";
import { offer, wanted } from "./effort.js";
import { loaded, progress } from "./loading.js";
import { fail, loading, onLoad, show as showModels, words } from "./models.js";
import { forget, keepPictures, view, withFiles } from "./pictures.js";
import { KEY, Refused, Server } from "./server.js";
import { filled, offerPictures, onRefusal, putBack, takeAll } from "./tray.js";
import { lines, parsed, typing } from "./typing.js";

// The pause between two translations of an answer that is still being written, in milliseconds.
const PAUSE = 150;
// The pause between two looks at the models while their page is shown, in milliseconds.
const RENEW = 5000;
// The share of the way to its end that the list glides in a frame, where the reader's system does
// not ask for less motion.
const GLIDE = 0.16;
const STILL = matchMedia("(prefers-reduced-motion: reduce)");

const list = document.getElementById("messages");
const notice = document.getElementById("notice");
const hello = document.getElementById("hello");
const keyForm = document.getElementById("key");
const keyText = document.getElementById("key-text");
const composer = document.getElementById("composer");
const entry = document.getElementById("entry");
const send = document.getElementById("send");
const stop = document.getElementById("stop");
const fresh = document.getElementById("new");
const chats = document.getElementById("chats");

const server = new Server(location.origin, () => localStorage.getItem(KEY));
// The chat on the screen, and when its kept messages stand there.
let chat = blank();
let drawn = Promise.resolve();
// The answer being written in that chat, while there is one: how to end it, and how to keep it as
// far as it has come.
let live = null;
// Whether the list stays at its end, where it was scrolled to last, and the next frame of that.
let pinned = true;
let top = 0;
let gliding = 0;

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
    let told = null;
    const { waited, failure } = await loaded(server, async (load) => {
      told ??= await server.models();
      loading(load.model, told, progress(load));
    });
    const models = await server.models();
    const answering = models.find((model) => model.loaded);
    if (answering) offer(answering.thinking);
    offerPictures(Boolean(answering?.pictures));
    showModels(models);
    if (waited || failure) {
      say(failure ?? "");
      fail(failure ?? "");
    }
    hello.textContent = answering ? `${words(answering)} is ready.` : "No model is loaded.";
    document.documentElement.classList.toggle("lit", Boolean(answering));
  } catch (error) {
    refused(error);
    fail(error.message);
  }
}

// The look at the server's models that is under way, if one is.
let looking = null;

// Looks at the server's models, once at a time.
function look() {
  looking ??= greet().finally(() => (looking = null));
  return looking;
}

// Has the installed model `name` answer with `loras`, and draws its load.
async function change(name, loras) {
  await looking;
  say("");
  fail("");
  hello.textContent = "";
  document.documentElement.classList.remove("lit");
  loading(name);
  const error = await server.switchTo(name, loras).then(() => null, (error) => error);
  await look();
  if (error) fail(`${name} was not loaded: ${error.message}`);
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

// Keeps the list at its end as it grows, gliding there, until the reader scrolls up.
function follow() {
  const ahead = list.scrollHeight - list.clientHeight - list.scrollTop;
  if (pinned && ahead > 0) {
    const jump = STILL.matches || ahead > list.clientHeight;
    list.scrollTop += jump ? ahead : Math.ceil(ahead * GLIDE);
  }
  top = list.scrollTop;
  if (live || (pinned && ahead > 1)) gliding = requestAnimationFrame(follow);
}

// The blocks of an answer's `content` from the server's HTML, or its lines without that.
async function blocks(content, text) {
  const markup = await server.html(content).catch(() => null);
  text.classList.toggle("answer--plain", markup === null);
  return markup === null ? lines(content) : parsed(markup);
}

// Types `answer` into the parts of its message until it is whole, its reasoning as it is and its
// text as the server's HTML. The reasoning folds once the text begins.
async function draw(answer, { thinking, thought, text }) {
  const reasoning = typing(thought);
  const writing = typing(text);
  let shown = "";
  let reasoned = "";
  while (!answer.whole || shown !== answer.content || reasoned !== answer.thought) {
    if (reasoned !== answer.thought) {
      if (!reasoned) thinking.open = true;
      thinking.hidden = false;
      reasoned = answer.thought;
      reasoning.give(lines(reasoned));
    }
    if (!shown && answer.content) {
      await reasoning.typed();
      thinking.open = false;
    }
    if (shown !== answer.content) {
      const content = answer.content;
      writing.give(await blocks(content, text));
      shown = content;
    }
    if (!answer.whole) await sleep(PAUSE);
  }
  await reasoning.typed();
  await writing.typed();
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

// Puts under an answer what it took and how it ended, and the buttons that copy it and its code.
function sign({ text, meta }, { content, usage, timings, finish }) {
  copyable(text);
  const whole = copyButton("this answer", () => content);
  meta.replaceChildren(...figures(usage, timings, finish), whole);
}

// Shows what the user wrote in the parts of their message, under the pictures that go with it.
async function drawAsked({ text }, { content, pictures = [] }) {
  text.textContent = content;
  text.hidden = !content;
  if (!pictures.length) return;
  const row = html("div", "message__pictures");
  text.before(row);
  row.append(...(await Promise.all(pictures.map(view))));
}

// Puts the kept `messages` on the screen.
async function drawKept(messages) {
  const answers = messages.map(async (message) => {
    const parts = add(message.role);
    if (message.role === "user") {
      await drawAsked(parts, message);
      return;
    }
    if (message.thought) {
      parts.thinking.hidden = false;
      parts.thought.append(...lines(message.thought));
    }
    parts.text.replaceChildren(...(await blocks(message.content, parts.text)));
    sign(parts, message);
  });
  await Promise.all(answers);
}

// Ends the answer being written, and shows `next` in place of the chat on the screen.
function show(next) {
  live?.end();
  live = null;
  busy(false);
  chat = next;
  list.replaceChildren();
  say("");
  drawList(chat.id);
  drawn = drawKept(chat.messages).then(() => {
    if (chat !== next) return;
    list.scrollTop = list.scrollHeight;
    top = list.scrollTop;
  });
  if (chats.matches(":popover-open")) chats.hidePopover();
}

// Keeps `kept` among the browser's chats, unless it was deleted.
function store(kept) {
  if (kept.deleted) {
    forget(picturesOf(kept.messages));
    return;
  }
  if (!keep(kept)) say("The browser has no room to keep this chat.");
  drawList();
}

function grow() {
  entry.style.height = "auto";
  entry.style.height = `${entry.scrollHeight}px`;
}

function busy(on) {
  send.hidden = on;
  stop.hidden = !on;
}

// Sends the chat with the entry as its next message, and shows the answer.
async function ask() {
  await drawn;
  const content = entry.value.trim();
  if ((!content && !filled()) || live) return;
  const talk = chat;
  const pictures = takeAll();
  const message = pictures.length ? { role: "user", content, pictures } : { role: "user", content };
  talk.messages.push(message);
  const asked = add("user");
  drawAsked(asked, message);
  const answered = add("assistant");
  answered.message.classList.add("message--live");
  entry.value = "";
  grow();
  say("");
  keepPictures(pictures).then((kept) => {
    if (!kept) say("The browser has no room to keep these pictures.");
  });

  const answer = { thought: "", content: "", whole: false };
  const reply = { role: "assistant", content: "", thought: "", finish: "stopped" };
  const control = new AbortController();
  const mine = {
    end: () => control.abort(),
    keep: () => {
      Object.assign(reply, { content: answer.content, thought: answer.thought });
      if (reply.content) store({ ...talk, messages: [...talk.messages, reply] });
      else forget(pictures);
    },
  };
  live = mine;
  busy(true);
  pinned = true;
  cancelAnimationFrame(gliding);
  follow();
  const drawing = draw(answer, answered);
  try {
    const asking = wanted();
    const messages = await withFiles(talk.messages);
    for await (const event of server.answer(messages, asking, control.signal)) {
      if (event.thought) answer.thought += event.thought;
      if (event.text) answer.content += event.text;
      if (event.finish) reply.finish = event.finish;
      if (event.usage) Object.assign(reply, { usage: event.usage, timings: event.timings });
    }
  } catch (error) {
    if (!control.signal.aborted) refused(error);
    // The model may be giving way to another that someone else chose.
    if (error instanceof Refused && error.status === 503) look();
  }
  answer.whole = true;
  mine.keep();
  // An unanswered message goes back to the entry, so the chat holds what was answered.
  if (reply.content) talk.messages.push(reply);
  else talk.messages.pop();
  if (live !== mine) return;

  await drawing;
  if (live !== mine) return;
  live = null;
  busy(false);
  answered.message.classList.remove("message--live");
  if (reply.content) {
    sign(answered, reply);
  } else {
    asked.message.remove();
    answered.message.remove();
    if (!entry.value) entry.value = content;
    putBack(pictures);
    grow();
  }
  entry.focus();
}

const drawList = chatList(document.getElementById("kept"), {
  choose: (id) => {
    if (id !== chat.id) show(open(id));
  },
  dropped: (id) => {
    if (id !== chat.id) {
      drawList();
      return;
    }
    chat.deleted = true;
    show(blank());
  },
});

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  ask();
});
list.addEventListener("scroll", () => {
  const ahead = list.scrollHeight - list.clientHeight - list.scrollTop;
  if (list.scrollTop < top) pinned = ahead < 2;
  else if (list.scrollTop > top && ahead < 48) pinned = true;
  top = list.scrollTop;
});
entry.addEventListener("input", grow);
entry.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
});
stop.addEventListener("click", () => live?.end());
fresh.addEventListener("click", () => {
  show(blank());
  entry.focus();
});
// A page that is closed keeps the answer as far as it has come.
addEventListener("pagehide", () => live?.keep());
keyForm.addEventListener("submit", (event) => {
  event.preventDefault();
  localStorage.setItem(KEY, keyText.value);
  keyText.value = "";
  keyForm.hidden = true;
  show(chat);
  look();
});
// Another reader may have had another model loaded since, or a download may have ended.
function renew() {
  if (location.hash === "#models" && document.visibilityState === "visible") look();
}
addEventListener("hashchange", renew);
setInterval(renew, RENEW);
onLoad(change);
onRefusal(say);
show(lastShown());
look();
