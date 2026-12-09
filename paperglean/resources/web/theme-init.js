"use strict";

// Apply the saved theme before the first paint, so the Cards and Map pages never flash another one.
// theme.js, loaded later, wires the toggle and keeps every open page in step.
try {
  const theme = localStorage.getItem("paperglean-theme");
  if (theme && theme !== "system") document.documentElement.dataset.theme = theme;
} catch {}
