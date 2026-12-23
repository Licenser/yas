// The page's shell: shows the view that its address names or names a part of, the chat when it names none.
const views = [...document.querySelectorAll(".view")];
const tabs = [...document.querySelectorAll(".tab")];

function show() {
  const named = document.getElementById(location.hash.slice(1))?.closest(".view");
  const shown = named ?? views[0];
  for (const view of views) view.hidden = view !== shown;
  for (const tab of tabs) {
    if (tab.hash === `#${shown.id}`) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  }
}

addEventListener("hashchange", show);
show();
