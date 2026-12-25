// How much the model is asked to think: one button for each level the server offers, and the most
// tokens it may take.
import { html } from "./charts.js";

// Where the browser keeps the effort and the limit between visits.
const EFFORT = "yas-effort";
const BUDGET = "yas-thinking-budget";

const group = document.getElementById("effort");
const budget = document.getElementById("budget");
// The effort that asks for no thinking.
const OFF = "none";

// What a request asks of the model's thinking: the effort that is chosen, and the most tokens to
// think for, 0 for any number.
export function wanted() {
  const effort = group.querySelector("input:checked")?.value;
  return { effort, budget: effort === OFF ? 0 : Number(budget.value) };
}

// Shows the limits where there are any and the model may think.
function limit() {
  budget.hidden = budget.options.length < 2 || wanted().effort === OFF;
}

// Offers the `levels` and the `budgets` of the server's menu, and chooses the ones kept, else the
// model's own level.
export function offer({ levels, budgets, default: own }) {
  const named = (effort) => levels.find((level) => level.reads.includes(effort));
  const chosen = named(localStorage.getItem(EFFORT)) ?? named(own);
  const buttons = levels.map((level) => {
    const button = html("label", "effort__level");
    const input = html("input", "unseen");
    const [value, checked] = [level.effort, level === chosen];
    Object.assign(input, { type: "radio", name: "effort", value, checked });
    button.append(input, level.name);
    return button;
  });
  const title = html("span", "effort__title", "Thinking");
  group.replaceChildren(group.querySelector("legend"), title, ...buttons);
  group.hidden = !levels.length;
  const limits = budgets.map((most) => new Option(`Up to ${most / 1024}k`, most));
  budget.replaceChildren(new Option("No limit", ""), ...limits);
  budget.value = localStorage.getItem(BUDGET) ?? "";
  // A kept limit the menu does not offer selects nothing.
  if (budget.selectedIndex === -1) budget.value = "";
  limit();
}

group.addEventListener("change", () => {
  localStorage.setItem(EFFORT, wanted().effort);
  limit();
});
budget.addEventListener("change", () => localStorage.setItem(BUDGET, budget.value));
offer({ levels: [], budgets: [] });
