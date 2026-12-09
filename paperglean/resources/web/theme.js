"use strict";

const cycleTheme = (() => {
  const key = "paperglean-theme";
  const themes = ["system", "light", "sage", "warm", "dark"];
  const names = ["Auto", "Light", "Sage", "Warm", "Dark"];
  const descriptions = [
    "Auto (follows system)", "Light (soft daylight)", "Sage (soft green paper)",
    "Warm (linen paper, low glare)", "Dark (soft night)",
  ];
  const toggle = document.getElementById("theme-toggle");
  let index;

  function apply(mode) {
    index = Math.max(0, themes.indexOf(mode));
    if (index === 0) delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = themes[index];
    const next = names[(index + 1) % themes.length];
    document.getElementById("theme-label").textContent = names[index];
    toggle.setAttribute("aria-label", `Theme: ${descriptions[index]}. Switch to ${next}`);
    toggle.title = `Theme: ${descriptions[index]} · Click or press t for ${next}`;
    themes.forEach((name, i) => {
      toggle.querySelector(`.icon-${name}`).hidden = i !== index;
    });
  }

  let saved;
  try { saved = localStorage.getItem(key); } catch {}
  apply(saved);
  function cycle() {
    const next = themes[(index + 1) % themes.length];
    apply(next);
    try { localStorage.setItem(key, next); } catch {}
  }
  toggle.addEventListener("click", cycle);
  window.addEventListener("storage", event => {
    if (event.key === key || event.key === null) apply(event.newValue);
  });
  return cycle;
})();
