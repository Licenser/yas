// The pictures to go with the next message: picked, pasted or dropped, and shown over the entry until it is sent.
import { html } from "./charts.js";
import { KINDS, hold, view } from "./pictures.js";

const talk = document.getElementById("chat");
const entry = document.getElementById("entry");
const place = document.getElementById("tray");
const attach = document.getElementById("attach");
const files = document.getElementById("files");

// The box of each picture in the tray, by the picture's name.
const boxes = new Map();
// Whether the model that answers can be shown pictures.
let sighted = false;
// Tells the reader why a picture was not taken.
let say = () => {};

function draw() {
  place.replaceChildren(...boxes.values());
  place.hidden = !boxes.size;
  // Pictures can go without a word.
  entry.required = !boxes.size;
}

function remove(name) {
  boxes.delete(name);
  draw();
}

// Puts the picture `name` in the tray, or tells that the browser cannot read it.
async function put(name) {
  const box = html("div", "tray__picture");
  const button = html("button", "tray__remove", "×");
  button.type = "button";
  button.title = "Leave this picture out";
  button.setAttribute("aria-label", button.title);
  button.addEventListener("click", () => remove(name));
  box.append(button);
  boxes.set(name, box);
  draw();
  try {
    box.prepend(await view(name));
  } catch {
    remove(name);
    say("The browser cannot read this picture.");
  }
}

// Takes the pictures among `given`, where the model can be shown some.
function add(given) {
  const pictures = given.filter((file) => KINDS.includes(file.type));
  if (!sighted) {
    say("The model that is loaded cannot be shown pictures.");
    return;
  }
  say(pictures.length < given.length ? "A picture must be a PNG, JPEG, WebP or GIF file." : "");
  for (const file of pictures) put(hold(file));
}

// Whether there are pictures in the tray.
export const filled = () => boxes.size > 0;

// Empties the tray, and gives the names of the pictures that were in it.
export function takeAll() {
  const names = [...boxes.keys()];
  boxes.clear();
  draw();
  return names;
}

// Puts the pictures `names` back in the tray.
export function putBack(names) {
  names.forEach(put);
}

// Offers to attach pictures if the model `sees` them.
export function offerPictures(sees) {
  sighted = sees;
  attach.hidden = !sees;
}

// Has `tell` say why a picture was not taken.
export function onRefusal(tell) {
  say = tell;
}

attach.addEventListener("click", () => files.click());
files.addEventListener("change", () => {
  add([...files.files]);
  files.value = "";
  entry.focus();
});
entry.addEventListener("paste", (event) => {
  const { files, types } = event.clipboardData;
  // Office programs copy a picture of the text beside the text itself.
  const written = types.includes("text/plain") && types.includes("text/html");
  if (!files.length || written) return;
  event.preventDefault();
  add([...files]);
});
talk.addEventListener("dragover", (event) => {
  if (event.dataTransfer.types.includes("Files")) event.preventDefault();
});
talk.addEventListener("drop", (event) => {
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  add([...event.dataTransfer.files]);
  entry.focus();
});
