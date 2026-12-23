// The header's model: its name, or a menu of the installed models where there are others to switch to.
const NONE = "no model loaded";

const name = document.getElementById("model");
const menu = document.getElementById("models");

// Shows the server's `models`, the one that answers chosen.
export function pick(models) {
  const answering = models.find((model) => model.loaded);
  const options = models.map(({ id }) => new Option(id, id));
  if (!answering) {
    const none = new Option(NONE, "");
    none.disabled = true;
    options.unshift(none);
  }
  menu.replaceChildren(...options);
  menu.value = answering?.id ?? "";
  name.textContent = answering?.id ?? NONE;
  menu.hidden = models.every((model) => model.loaded);
  name.hidden = !menu.hidden;
}

// Has `change` switch to the model a reader chooses, the menu closed to them until it is done.
export function onPick(change) {
  menu.addEventListener("change", async () => {
    menu.disabled = true;
    await change(menu.value);
    menu.disabled = false;
  });
}
