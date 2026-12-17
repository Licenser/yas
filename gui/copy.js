// Buttons that copy a text to the clipboard.
import { html } from "./charts.js";

// How long a button says what came of it, in milliseconds.
const SAID = 1500;

// Copies `text`, and tells whether the browser did. Browsers keep the clipboard from a page that
// came over plain HTTP, where a selected field is copied in its place.
async function copy(text) {
  if (navigator.clipboard) {
    return navigator.clipboard.writeText(text).then(() => true, () => false);
  }
  const field = html("textarea", "unseen");
  field.value = text;
  const focused = document.activeElement;
  document.body.append(field);
  field.select();
  const copied = document.execCommand("copy");
  field.remove();
  focused?.focus();
  return copied;
}

// A button that copies what `text` gives when it is pressed; `what` names that to a screen reader.
export function copyButton(what, text) {
  const button = html("button", "copy", "Copy");
  button.type = "button";
  button.title = `Copy ${what}`;
  let timer;
  button.addEventListener("click", async () => {
    button.textContent = (await copy(text())) ? "Copied" : "Not copied";
    clearTimeout(timer);
    timer = setTimeout(() => (button.textContent = "Copy"), SAID);
  });
  return button;
}
