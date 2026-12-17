// How much the model is asked to think: one button for each effort it tells apart, and one for none.
import { html } from "./charts.js";

// Where the browser keeps the effort between visits.
const EFFORT = "yas-effort";
// Every effort a model may know, from the least up, with the name of its button.
const NAMES = {
  minimal: "Minimal",
  low: "Low",
  medium: "Medium",
  high: "High",
  xhigh: "Extra",
  max: "Max",
};
const ORDER = Object.keys(NAMES);

const group = document.getElementById("effort");
const budget = document.getElementById("budget");

// The effort that is chosen, empty for no thinking.
export const effort = () => group.querySelector("input:checked")?.value ?? "";

// Offers the `efforts` the model tells apart, or thinking on and off where it tells none.
export function offer(efforts) {
  const known = ORDER.filter((name) => efforts.includes(name));
  const offered = known.length ? known : ["high"];
  // The model reads an effort it does not tell apart as the next one up, else as its highest.
  const kept = ORDER.indexOf(localStorage.getItem(EFFORT));
  const above = offered.find((name) => ORDER.indexOf(name) >= kept) ?? offered.at(-1);
  const chosen = kept < 0 ? "" : above;
  const buttons = ["", ...offered].map((value) => {
    const button = html("label", "effort__level");
    const input = html("input", "unseen");
    Object.assign(input, { type: "radio", name: "effort", value, checked: value === chosen });
    const on = known.length ? NAMES[value] : "On";
    button.append(input, value ? on : "Off");
    return button;
  });
  const title = html("span", "effort__title", "Thinking");
  group.replaceChildren(group.querySelector("legend"), title, ...buttons);
  budget.hidden = !chosen;
}

group.addEventListener("change", () => {
  localStorage.setItem(EFFORT, effort());
  budget.hidden = !effort();
});
offer([]);
