// The chats this browser keeps, and the list that opens and deletes them.
import { html } from "./charts.js";
import { forget, unique } from "./pictures.js";

// Where the browser keeps the list of its chats, the messages of each, and the chat a tab shows.
const LIST = "yas-chats";
const CHAT = "yas-chat-";
const SHOWN = "yas-shown-chat";
// The most letters of a chat's first line that name it.
const NAME = 80;
// How long a chat asks whether to delete it, in milliseconds.
const ASKED = 3000;

// The kept chats as {id, name, when}, the latest first.
const kept = () => JSON.parse(localStorage.getItem(LIST)) ?? [];
const size = (id) => localStorage.getItem(CHAT + id)?.length ?? 0;

// A chat without messages.
export function blank() {
  return { id: unique(), messages: [] };
}

// Keeps `chat`, in the room of the oldest chats where the browser has none left, and tells whether
// there was enough.
export function keep({ id, messages }) {
  const text = JSON.stringify(messages);
  const name = messages[0].content.trimStart().split("\n")[0].slice(0, NAME);
  const others = kept().filter((chat) => chat.id !== id);
  let room = others.reduce((sum, chat) => sum + size(chat.id), size(id));
  for (;;) {
    try {
      localStorage.setItem(CHAT + id, text);
      localStorage.setItem(LIST, JSON.stringify([{ id, name, when: Date.now() }, ...others]));
      return true;
    } catch (error) {
      if (error.name !== "QuotaExceededError" || !others.length || room < text.length) return false;
      const oldest = others.pop();
      room -= size(oldest.id);
      drop(oldest.id);
    }
  }
}

// The names of the pictures in `messages`.
export const picturesOf = (messages) => messages.flatMap(({ pictures = [] }) => pictures);

function drop(id) {
  forget(picturesOf(open(id).messages));
  localStorage.setItem(LIST, JSON.stringify(kept().filter((chat) => chat.id !== id)));
  localStorage.removeItem(CHAT + id);
}

// The kept chat `id`, or a blank one where there is none.
export function open(id) {
  const messages = JSON.parse(localStorage.getItem(CHAT + id));
  return messages ? { id, messages } : blank();
}

// The chat this tab showed last, which a reload brings back.
export const shown = () => open(sessionStorage.getItem(SHOWN));

// The day of `ms` on the clock, or its time when that is today.
function day(ms) {
  const time = new Date(ms);
  const today = time.toDateString() === new Date().toDateString();
  const parts = today ? { hour: "2-digit", minute: "2-digit" } : { day: "numeric", month: "short" };
  return time.toLocaleString("en-GB", parts);
}

// The list of the kept chats in `place`, which tells `choose` of a chat to show and `dropped` of
// one it deleted. Gives the function that draws it with the chat `id` as the one on the screen.
export function chatList(place, { choose, dropped }) {
  let current = null;

  function row({ id, name, when }) {
    const line = html("li", "kept");
    const chat = html("button", "kept__open");
    chat.append(html("span", "kept__name", name || "Untitled"), html("time", "kept__when", day(when)));
    chat.title = name;
    if (id === current) chat.setAttribute("aria-current", "true");
    chat.addEventListener("click", () => choose(id));
    const button = html("button", "kept__delete", "×");
    button.title = "Delete this chat";
    button.setAttribute("aria-label", `Delete the chat ${name}`);
    button.addEventListener("click", () => {
      if (line.classList.contains("kept--asked")) {
        drop(id);
        dropped(id);
        return;
      }
      line.classList.add("kept--asked");
      button.textContent = "Delete?";
      setTimeout(() => {
        line.classList.remove("kept--asked");
        button.textContent = "×";
      }, ASKED);
    });
    line.append(chat, button);
    return line;
  }

  function draw(id = current) {
    if (id !== current) sessionStorage.setItem(SHOWN, id);
    current = id;
    place.replaceChildren(...kept().map(row));
  }

  // Another tab keeps and deletes chats in the same list.
  addEventListener("storage", ({ key }) => {
    if (key === LIST) draw();
  });
  return draw;
}
