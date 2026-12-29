// The pictures of the chats, which the browser keeps beside them, each under a name of its own.
import { html } from "./charts.js";

// The media types of the pictures that the server reads.
export const KINDS = ["image/png", "image/jpeg", "image/webp", "image/gif"];
// Where the browser keeps them.
const DATABASE = "yas-pictures";
const STORE = "pictures";
// The most pixels of the page that a picture is drawn wide and high.
const WIDE = 480;
const HIGH = 160;

// The files of the pictures seen since the page was opened, by their names.
const seen = new Map();
let opening = null;

// A name that no other chat or picture in this browser has.
export const unique = () =>
  `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

function database() {
  opening ??= new Promise((resolve, reject) => {
    const asked = indexedDB.open(DATABASE, 1);
    asked.onupgradeneeded = () => asked.result.createObjectStore(STORE);
    asked.onsuccess = () => resolve(asked.result);
    asked.onerror = () => reject(asked.error);
  });
  return opening;
}

// Has `work` ask something of the kept pictures, and gives the answer once it is done.
async function among(mode, work) {
  const step = (await database()).transaction(STORE, mode);
  const asked = work(step.objectStore(STORE));
  return new Promise((resolve, reject) => {
    step.oncomplete = () => resolve(asked?.result);
    step.onabort = () => reject(step.error);
  });
}

// Gives `file` a name, by which the page has it until it is closed.
export function hold(file) {
  const given = unique();
  seen.set(given, file);
  return given;
}

// Keeps the pictures `names` for later visits, and tells whether the browser had room.
export async function keepPictures(names) {
  if (!names.length) return true;
  const put = (store) => names.forEach((name) => store.put(seen.get(name), name));
  return among("readwrite", put).then(() => true, () => false);
}

// Has the browser keep the pictures `names` no longer.
export function forget(names) {
  if (!names.length) return;
  among("readwrite", (store) => names.forEach((name) => store.delete(name))).catch(() => {});
}

// The file of the picture `name`, or nothing where it is not kept.
async function find(name) {
  if (!seen.has(name)) {
    const kept = await among("readonly", (store) => store.get(name)).catch(() => null);
    if (!kept) return null;
    seen.set(name, kept);
  }
  return seen.get(name);
}

// The picture `name` drawn small, or words in its place where it is not kept. It is drawn on a canvas, as the page's
// policy lets images come from the server alone.
export async function view(name) {
  const file = await find(name);
  if (!file) return html("span", "picture picture--gone", "This picture is no longer kept.");
  const whole = await createImageBitmap(file);
  const sharp = devicePixelRatio;
  const scale = Math.min(1, (WIDE * sharp) / whole.width, (HIGH * sharp) / whole.height);
  const small = html("canvas", "picture");
  small.width = Math.max(1, Math.round(whole.width * scale));
  small.height = Math.max(1, Math.round(whole.height * scale));
  small.setAttribute("role", "img");
  small.setAttribute("aria-label", "Picture");
  const pen = small.getContext("2d");
  pen.imageSmoothingQuality = "high";
  pen.drawImage(whole, 0, 0, small.width, small.height);
  whole.close();
  return small;
}

function dataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

// `messages` with the files of their pictures as `data:` URLs in place of the names, less those not kept.
export function withFiles(messages) {
  return Promise.all(messages.map(async ({ pictures = [], ...message }) => {
    const files = (await Promise.all(pictures.map(find))).filter(Boolean);
    return { ...message, pictures: await Promise.all(files.map(dataUrl)) };
  }));
}
