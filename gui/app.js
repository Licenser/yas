// The page's shell: shows the view its address names, the chat when it names none.
const views = [...document.querySelectorAll(".view")];
const tabs = [...document.querySelectorAll(".tab")];

function show() {
  const named = views.find((view) => `#${view.id}` === location.hash);
  const shown = named ?? views[0];
  for (const view of views) view.hidden = view !== shown;
  for (const tab of tabs) {
    if (tab.hash === `#${shown.id}`) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
}

addEventListener("hashchange", show);
show();
