"use strict";

const token = document.querySelector('meta[name="paperflow-token"]').content;
const $ = id => document.getElementById(id);
const elements = {
  previous: $("previous"), next: $("next"), viewDate: $("view-date"), viewCount: $("view-count"),
  refresh: $("refresh"), themeToggle: $("theme-toggle"), themeLabel: $("theme-label"),
  shortcutsToggle: $("shortcuts-toggle"), shortcutsDialog: $("shortcuts-dialog"), shortcutsClose: $("shortcuts-close"),
  queue: $("queue"), topic: $("topic"), unread: $("unread"),
  notice: $("notice"), cards: $("cards"), panel: $("panel"), panelFold: $("panel-fold"),
};
const OTHER = "__other__";
const THEME_KEY = "paperflow-theme";
const THEMES = ["system", "light", "warm", "dark"];
const THEME_LABELS = { system: "Auto", light: "Light", warm: "Warm", dark: "Dark" };
const THEME_DESCRIPTIONS = {
  system: "Auto (follows system)",
  light: "Light (soft daylight)",
  warm: "Warm (low-blue-light paper)",
  dark: "Dark (soft night)",
};
const MILESTONES = [10, 25, 50, 100, 250, 500, 1000];
const RATING_HINTS = {
  interest: ["Not relevant", "Low interest", "Neutral", "Interested", "Must read"],
  quality: ["Weak", "Below average", "Solid / neutral", "Strong", "Exceptional"],
};
const initialView = new URLSearchParams(location.search);
const longDate = new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const shortDate = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", timeZone: "UTC" });
const deepDoneDate = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric" });
const timestamp = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const drafts = new Map();
const saves = new Map();
const openReasons = new Set();
let chosenDate = initialView.get("date");
let unread = initialView.get("unread") === "1";
let queue = "";
let topicFilter = "";
let payload = null;
let summary = null;
let dates = [];
let requestNumber = 0;
let saveRevision = 0;
let rendering = false;
let activeRef = null;
let themeMode = "system";

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined && text !== null) element.textContent = text;
  return element;
}

function button(className, text) {
  const element = node("button", className, text);
  element.type = "button";
  return element;
}

function svgIcon(paths, className = "") {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  if (className) svg.setAttribute("class", className);
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("fill", "none");
  svg.setAttribute("aria-hidden", "true");
  for (const attrs of paths) {
    const el = document.createElementNS(ns, attrs.tag || "path");
    for (const [k, v] of Object.entries(attrs)) {
      if (k !== "tag") el.setAttribute(k, v);
    }
    svg.append(el);
  }
  return svg;
}

function externalIcon() {
  return svgIcon([{
    d: "M6.5 3.5h6v6M12.25 3.75 6 10",
    stroke: "currentColor",
    "stroke-width": "1.6",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
  }], "ext-icon");
}

function readIcon(checked) {
  if (checked) {
    return svgIcon([
      { tag: "circle", cx: "8", cy: "8", r: "6.25" },
      { d: "M5.4 8.2 7.2 10l3.5-3.8" },
    ]);
  }
  return svgIcon([{ tag: "circle", cx: "8", cy: "8", r: "6.25" }]);
}

function formatDate(day, formatter = longDate) {
  return formatter.format(new Date(`${day}T00:00:00Z`));
}

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
}

function nextMilestone(count) {
  for (const tier of MILESTONES) {
    if (count < tier) return tier;
  }
  return Math.ceil((count + 1) / 500) * 500;
}

function setNotice(message = "", isError = false) {
  elements.notice.textContent = message;
  elements.notice.hidden = !message;
  elements.notice.classList.toggle("error", isError);
}

async function request(path, options) {
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
  return result;
}

function serverGone(error) {
  return error instanceof TypeError
    ? "The local server stopped answering. Ask the agent to open the page again."
    : error.message;
}

function isRead(card) {
  return Boolean(card.feedback?.read);
}

function topicKey(card) {
  return card.topic_id ?? OTHER;
}

/* Theme management */

function loadTheme() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (THEMES.includes(saved)) return saved;
  } catch {}
  return "system";
}

function applyTheme(mode, persist = false) {
  themeMode = THEMES.includes(mode) ? mode : "system";
  if (themeMode === "system") {
    document.documentElement.removeAttribute("data-theme");
  } else {
    document.documentElement.setAttribute("data-theme", themeMode);
  }
  if (persist) {
    try { localStorage.setItem(THEME_KEY, themeMode); } catch {}
  }
  const next = THEMES[(THEMES.indexOf(themeMode) + 1) % THEMES.length];
  elements.themeLabel.textContent = THEME_LABELS[themeMode];
  elements.themeToggle.setAttribute("aria-label", `Theme: ${THEME_DESCRIPTIONS[themeMode]}. Switch to ${THEME_LABELS[next]}`);
  elements.themeToggle.title = `Theme: ${THEME_DESCRIPTIONS[themeMode]} · Click or press t for ${THEME_LABELS[next]}`;
  for (const name of THEMES) {
    const icon = elements.themeToggle.querySelector(`.icon-${name}`);
    if (icon) icon.hidden = name !== themeMode;
  }
}

function cycleTheme() {
  const next = THEMES[(THEMES.indexOf(themeMode) + 1) % THEMES.length];
  applyTheme(next, true);
}

/* Active card tracking & keyboard navigation */

function cardElements() {
  return [...elements.cards.querySelectorAll(".card")];
}

function setActiveCard(ref, { scroll = false } = {}) {
  activeRef = ref;
  let activeEl = null;
  for (const el of cardElements()) {
    const match = el.dataset.ref === activeRef;
    el.classList.toggle("is-active", match);
    if (match) activeEl = el;
  }
  if (scroll && activeEl) {
    activeEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  return activeEl;
}

function stepActiveCard(delta) {
  const list = cardElements();
  if (!list.length) return;
  const currentIndex = list.findIndex(el => el.dataset.ref === activeRef);
  let nextIndex;
  if (currentIndex === -1) {
    nextIndex = delta > 0 ? 0 : list.length - 1;
  } else {
    nextIndex = Math.max(0, Math.min(list.length - 1, currentIndex + delta));
  }
  setActiveCard(list[nextIndex].dataset.ref, { scroll: true });
}

function activeCardElement() {
  if (!activeRef) return null;
  return cardElements().find(el => el.dataset.ref === activeRef) || null;
}

/* Header and filters */

function updateNavigation() {
  const anchor = chosenDate || payload?.date;
  const previous = dates.find(entry => entry.date < anchor);
  const next = dates.filter(entry => entry.date > anchor).at(-1);
  for (const [control, entry] of [[elements.previous, previous], [elements.next, next]]) {
    control.disabled = unread || !entry;
    control.dataset.date = entry?.date || "";
    control.title = entry ? `${formatDate(entry.date)} · ${entry.read}/${entry.count} read` : "";
  }
  elements.viewDate.textContent = unread ? "All unread cards" : anchor ? formatDate(anchor) : "Cards";
  elements.unread.setAttribute("aria-pressed", String(unread));
  if (payload && payload.status === "done") {
    const readCount = payload.cards.filter(isRead).length;
    elements.viewCount.textContent = unread
      ? plural(payload.cards.length - readCount, "unread card")
      : `${readCount} / ${payload.cards.length} read`;
  } else {
    elements.viewCount.textContent = "";
  }
}

function updateTopicOptions() {
  const options = [new Option("All topics", "")];
  if (summary) {
    for (const topic of summary.topics) options.push(new Option(topic.name, topic.id));
  } else if (payload) {
    const seen = new Map(payload.cards.filter(card => card.topic_id).map(card => [card.topic_id, card.topic]));
    for (const [id, name] of seen) options.push(new Option(name, id));
  }
  options.push(new Option("Other", OTHER));
  elements.topic.replaceChildren(...options);
  if (![...elements.topic.options].some(option => option.value === topicFilter)) topicFilter = "";
  elements.topic.value = topicFilter;
}

function updateQueueButtons() {
  const previous = queue;
  if (summary?.paths[queue] === false) queue = "";
  for (const control of elements.queue.querySelectorAll("button")) {
    control.disabled = summary?.paths[control.dataset.value] === false;
    control.title = control.disabled ? "Turned off in your profile" : "";
    control.setAttribute("aria-pressed", String(control.dataset.value === queue));
  }
  return queue !== previous;
}

function setTopicFilter(value) {
  topicFilter = value;
  elements.topic.value = value;
  renderList();
  renderSummary();
}

/* Data loading */

function viewQuery() {
  if (unread) return new URLSearchParams({ unread: "1" });
  if (chosenDate) return new URLSearchParams({ date: chosenDate });
  return new URLSearchParams();
}

async function refresh() {
  const current = ++requestNumber;
  const query = viewQuery();
  updateNavigation();
  elements.refresh.disabled = true;
  elements.refresh.classList.add("spinning");
  try {
    const revision = saveRevision;
    await Promise.all(saves.values());
    const [cardsPayload, cardDates, profileSummary] = await Promise.all([
      request(`/api/cards?${query}`),
      request("/api/dates"),
      request("/api/summary").catch(() => null),
    ]);
    if (current !== requestNumber) return;
    if (revision !== saveRevision) return refresh();
    payload = cardsPayload;
    dates = cardDates;
    summary = profileSummary;
    updateNavigation();
    updateTopicOptions();
    updateQueueButtons();
    renderList();
    renderSummary();
  } catch (error) {
    if (current !== requestNumber) return;
    setNotice(serverGone(error), true);
  } finally {
    if (current === requestNumber) {
      elements.refresh.disabled = false;
      elements.refresh.classList.remove("spinning");
    }
  }
}

async function refreshSummary() {
  try {
    const [profileSummary, cardDates] = await Promise.all([
      request("/api/summary"),
      request("/api/dates"),
    ]);
    summary = profileSummary;
    dates = cardDates;
    updateNavigation();
    if (updateQueueButtons()) renderList();
    renderSummary();
  } catch {}
}

function updateUrl() {
  const query = viewQuery();
  history.replaceState(null, "", query.size ? `/?${query}` : "/");
}

/* Card list */

function renderList() {
  if (!payload) return;
  const shown = payload.cards.filter(card =>
    (!queue || card.path === queue) && (!topicFilter || topicKey(card) === topicFilter));
  if (payload.status === "pending") {
    setNotice(chosenDate ? `The run for ${formatDate(payload.date)} has not finished yet.` : "Today's run has not finished yet.");
  } else if (!payload.cards.length) {
    setNotice(unread ? "All caught up. Every card has been marked read." : "This run finished with no cards.");
  } else {
    setNotice(shown.length ? "" : "No cards match these filters.");
  }
  const focused = document.activeElement?.closest?.("#cards textarea");
  const selection = focused ? [focused.selectionStart, focused.selectionEnd] : null;
  if (activeRef && !shown.some(card => card.ref === activeRef)) {
    activeRef = null;
  }
  rendering = true;
  elements.cards.replaceChildren(...shown.map(renderCard));
  rendering = false;
  if (focused) {
    const replacement = document.getElementById(focused.id);
    replacement?.focus({ preventScroll: true });
    replacement?.setSelectionRange(...selection);
  }
}

function titleLink(card) {
  const link = node("a", "", card.title);
  try {
    const url = new URL(card.url);
    if (["http:", "https:"].includes(url.protocol)) {
      link.href = url.href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.append(externalIcon());
    }
  } catch {}
  return link;
}

function renderCard(card) {
  const article = node("article", `card ${card.path}`);
  article.dataset.ref = card.ref;
  article.classList.toggle("is-read", isRead(card));
  article.classList.toggle("is-active", card.ref === activeRef);
  article.addEventListener("pointerdown", () => {
    if (activeRef !== card.ref) setActiveCard(card.ref);
  });

  const [runDate, number] = card.ref.split("/");
  const main = node("div", "card-main");

  const top = node("div", "card-top");
  const cardNo = node("span", "card-no", `#${number}`);
  cardNo.title = `Card ${card.ref}`;
  const chips = node("div", "chips");
  if (card.path === "explore") chips.append(node("span", "chip explore", "Explore"));
  chips.append(node("span", card.topic_id ? "chip topic" : "chip other", card.topic));
  chips.append(node("span", "chip", card.classification));

  const scores = node("div", "scores");
  const interest = node("span", "score");
  interest.title = "Interest predicted from your topics and past ratings";
  interest.append("Interest", node("strong", "", card.interest?.toFixed(1) ?? "—"));
  const quality = button("score quality-toggle");
  quality.title = "Show why the screening gave this quality score (r)";
  quality.append("Quality", node("strong", "", String(card.quality)));
  scores.append(interest, quality);
  top.append(cardNo, chips, scores);

  const heading = node("h2");
  heading.append(titleLink(card));

  const meta = node("ul", "meta");
  if (unread) meta.append(node("li", "", `Card from ${formatDate(runDate, shortDate)}`));
  for (const label of [
    card.venue, card.decision, card.rating_mean == null ? null : `Review avg ${card.rating_mean}`,
    card.date ? formatDate(card.date, longDate) : null,
  ]) {
    if (label) meta.append(node("li", "", label));
  }

  main.append(top, heading);
  if (meta.childElementCount) main.append(meta);
  if (card.gist) main.append(node("p", "gist", card.gist));

  const breakdown = node("dl", "breakdown");
  for (const [key, label] of [["problem", "Problem"], ["idea", "Idea"], ["contribution", "Contribution"]]) {
    breakdown.append(node("dt", "", label), node("dd", "", card[key]));
  }
  main.append(breakdown);

  const reason = node("div", "reason");
  reason.id = `reason-${card.paper_id}`;
  reason.append(node("span", "reason-label", `Quality ${card.quality} · Screening rationale`), node("span", "", card.reason));
  reason.hidden = !openReasons.has(card.ref);
  quality.setAttribute("aria-expanded", String(!reason.hidden));
  quality.setAttribute("aria-controls", reason.id);
  quality.addEventListener("click", () => {
    reason.hidden = !reason.hidden;
    if (reason.hidden) openReasons.delete(card.ref); else openReasons.add(card.ref);
    quality.setAttribute("aria-expanded", String(!reason.hidden));
  });
  main.append(reason);

  article.append(main, feedbackControls(card, article));
  return article;
}

function feedbackControls(card, article) {
  const bar = node("div", "feedback");
  const status = node("p", "save-status");
  status.setAttribute("role", "status");
  const ratings = {};
  let statusTimer;
  let pendingNote;

  const readBtn = button("read-toggle");
  const readText = node("span", "", "Mark read");
  const deepBtn = button("deep-toggle");
  const deepText = node("span");
  deepBtn.append(svgIcon([{ d: "M4.5 2.5h7v11l-3.5-2.75-3.5 2.75z" }]), deepText);

  function syncReadButton() {
    const read = isRead(card);
    readBtn.setAttribute("aria-pressed", String(read));
    readBtn.title = read ? "Marked as read · Click or press d to undo" : "Mark as read (d)";
    readText.textContent = read ? "Read" : "Mark read";
    readBtn.replaceChildren(readIcon(read), readText);
    article.classList.toggle("is-read", read);
  }

  function update() {
    syncReadButton();
    const marked = Boolean(card.feedback.deep_marked_at);
    const done = card.feedback.deep_done_at;
    deepBtn.setAttribute("aria-pressed", String(marked));
    deepBtn.classList.toggle("is-done", Boolean(done));
    deepBtn.title = marked ? "Clear deep reading mark (b)" : "Mark for deep reading (b)";
    deepText.textContent = done ? `Deep read · ${deepDoneDate.format(new Date(done))}` : "Deep read";
    for (const [field, buttons] of Object.entries(ratings)) {
      for (const [index, control] of buttons.entries()) {
        const score = index + 1;
        const pressed = card.feedback[field] === score;
        control.setAttribute("aria-pressed", String(pressed));
        control.title = pressed
          ? `${score} · ${RATING_HINTS[field][index]} (click again to clear)`
          : `${score} · ${RATING_HINTS[field][index]}`;
      }
    }
  }

  function save(changes) {
    saveRevision += 1;
    clearTimeout(statusTimer);
    status.classList.remove("error");
    status.textContent = "Saving…";
    const saved = (saves.get(card.ref) || Promise.resolve()).then(async () => {
      try {
        card.feedback = await request("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-PaperFlow-Token": token },
          body: JSON.stringify({ ref: card.ref, ...changes }),
        });
        if ("note" in changes && drafts.get(card.ref) === changes.note) drafts.delete(card.ref);
        update();
        updateNavigation();
        renderReadingProgress();
        status.textContent = "Saved";
        clearTimeout(statusTimer);
        statusTimer = setTimeout(() => { status.textContent = ""; }, 1600);
        refreshSummary();
      } catch (error) {
        status.textContent = error instanceof TypeError
          ? "Could not reach the server. Ask the agent to open the page again."
          : error.message;
        status.classList.add("error");
      }
    });
    saves.set(card.ref, saved);
    saved.then(() => { if (saves.get(card.ref) === saved) saves.delete(card.ref); });
    return saved;
  }

  readBtn.addEventListener("click", () => save({ read: !isRead(card) }));
  deepBtn.addEventListener("click", () => {
    deepBtn.disabled = true;
    save({ deep: !card.feedback.deep_marked_at }).then(() => { deepBtn.disabled = false; });
  });
  const toggles = node("div", "feedback-toggles");
  toggles.append(readBtn, deepBtn);
  bar.append(toggles);

  for (const [field, label] of [["interest", "Interest"], ["quality", "Quality"]]) {
    const group = node("div", "rating");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", `Your ${field} rating`);
    const pips = node("div", "pips");
    ratings[field] = [1, 2, 3, 4, 5].map(score => {
      const control = button("", String(score));
      control.dataset.field = field;
      control.dataset.score = String(score);
      control.setAttribute("aria-label", `Your ${field} ${score} (${RATING_HINTS[field][score - 1]})`);
      control.addEventListener("click", () => save({ [field]: card.feedback[field] === score ? 0 : score }));
      pips.append(control);
      return control;
    });
    group.append(node("span", "rating-label", label), pips);
    bar.append(group);
  }

  const note = node("label", "note");
  const caption = node("span", "visually-hidden", "Note");
  const editor = node("textarea");
  editor.rows = 1;
  editor.id = `note-${card.paper_id}`;
  editor.placeholder = "Add a note…";
  editor.value = drafts.get(card.ref) ?? card.feedback.note ?? "";
  editor.addEventListener("input", () => {
    if (!pendingNote && editor.value === (card.feedback.note ?? "")) drafts.delete(card.ref);
    else drafts.set(card.ref, editor.value);
  });
  function saveNote() {
    const lastValue = pendingNote?.value ?? card.feedback.note ?? "";
    if (rendering || editor.value === lastValue) return;
    const submission = { value: editor.value };
    pendingNote = submission;
    save({ note: submission.value }).then(() => {
      if (pendingNote === submission) pendingNote = undefined;
    });
  }
  editor.addEventListener("blur", saveNote);
  editor.addEventListener("keydown", event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      saveNote();
    } else if (event.key === "Escape") {
      editor.blur();
    }
  });
  note.append(caption, editor);
  bar.append(note, status);
  update();
  return bar;
}

/* Profile panel */

function renderReadingProgress() {
  if (!summary) return;
  const heading = $("reading-heading");
  const badge = $("reading-badge");
  const meterWrap = $("day-read-meter").parentElement;

  let dayRead = 0;
  let dayTotal = 0;
  let badgeLabel = "";
  let isTodayView = true;

  if (!unread && payload && payload.status === "done") {
    dayTotal = payload.cards.length;
    dayRead = payload.cards.filter(isRead).length;
    isTodayView = !chosenDate || (dates[0] && payload.date === dates[0].date);
    badgeLabel = formatDate(payload.date, shortDate);
  } else if (dates.length) {
    const latest = dates[0];
    dayTotal = latest.count;
    dayRead = latest.read;
    isTodayView = true;
    badgeLabel = formatDate(latest.date, shortDate);
  }

  heading.textContent = isTodayView ? "Today's reading" : "Day's reading";
  $("day-read-count").textContent = dayRead;
  $("day-card-total").textContent = dayTotal;

  const allDone = dayTotal > 0 && dayRead === dayTotal;
  meterWrap.classList.toggle("done", allDone);
  $("day-read-meter").style.width = dayTotal ? `${(100 * dayRead) / dayTotal}%` : "0";
  badge.classList.toggle("done", allDone);
  badge.textContent = allDone ? "All caught up" : badgeLabel || "Today";

  const totalRead = summary.reading.read ?? 0;
  const goal = nextMilestone(totalRead);
  $("all-read-count").textContent = totalRead;
  $("milestone-goal").textContent = `${totalRead} / ${goal}`;
  $("milestone-meter").style.width = `${Math.min(100, (100 * totalRead) / goal)}%`;
}

function renderSummary() {
  if (!summary) {
    elements.panel.hidden = true;
    return;
  }
  elements.panel.hidden = false;
  renderReadingProgress();

  const list = $("topic-list");
  const entries = [
    ...summary.topics.map(topic => ({ ...topic, key: topic.id })),
    { ...summary.other, key: OTHER, name: "Other", seeds_missing: null },
  ];
  const hasSeedWarning = summary.topics.some(topic => topic.seeds_missing);
  $("topics-warn-dot").hidden = !hasSeedWarning;
  const topicsMeta = $("topics-meta");
  const activeTopic = topicFilter ? entries.find(entry => entry.key === topicFilter) : null;
  if (activeTopic) {
    topicsMeta.textContent = activeTopic.name;
    topicsMeta.classList.add("is-filtered");
  } else {
    topicsMeta.textContent = `${summary.topics.length} active · ${summary.reading.cards}`;
    topicsMeta.classList.remove("is-filtered");
  }

  list.replaceChildren(...entries.map(topic => {
    const item = node("li", topic.cards ? "" : "empty");
    const control = button("");
    control.setAttribute("aria-pressed", String(topicFilter === topic.key));
    control.title = topicFilter === topic.key ? "Show all topics" : `Show only ${topic.name}`;
    const detail = node("span", "topic-detail");
    const parts = [];
    if (topic.cards) parts.push(`${topic.read ?? 0} read`);
    if (topic.mean_interest != null) parts.push(`avg ${topic.mean_interest.toFixed(1)}`);
    detail.textContent = parts.join(" · ");
    if (topic.seeds_missing) {
      if (parts.length) detail.append(" · ");
      detail.append(node("span", "warn", `${plural(topic.seeds_missing, "seed")} not found`));
    }
    control.append(node("span", "topic-name", topic.name), node("span", "topic-count", String(topic.cards)));
    if (detail.textContent) control.append(detail);
    control.addEventListener("click", () => setTopicFilter(topicFilter === topic.key ? "" : topic.key));
    item.append(control);
    return item;
  }));

  const alignment = summary.quality_alignment;
  const alignCount = $("alignment-count");
  const alignGrid = $("alignment-grid");
  const alignEmpty = $("alignment-empty");
  if (!alignment.count) {
    alignCount.hidden = true;
    alignGrid.hidden = true;
    alignEmpty.hidden = false;
    alignEmpty.textContent = "Rate quality on a few cards to compare your scores with the screening.";
  } else {
    alignCount.hidden = false;
    alignCount.textContent = `${alignment.count} rated`;
    alignGrid.hidden = false;
    alignEmpty.hidden = true;

    const withinPct = Math.round(alignment.within_one * 100);
    const withinEl = $("align-within");
    withinEl.textContent = `${withinPct}%`;
    withinEl.className = `align-value ${withinPct >= 80 ? "is-good" : withinPct >= 60 ? "is-accent" : "is-warn"}`;

    const bias = alignment.mean_difference;
    const biasEl = $("align-bias");
    const biasLabel = $("align-bias-label");
    if (Math.abs(bias) < 0.05) {
      biasEl.textContent = "±0.0";
      biasEl.className = "align-value is-good";
      biasLabel.textContent = "Matches you";
    } else if (bias > 0) {
      biasEl.textContent = `+${bias.toFixed(1)}`;
      biasEl.className = `align-value ${bias >= 0.8 ? "is-warn" : "is-accent"}`;
      biasLabel.textContent = "Screens higher";
    } else {
      biasEl.textContent = `−${Math.abs(bias).toFixed(1)}`;
      biasEl.className = `align-value ${Math.abs(bias) >= 0.8 ? "is-warn" : "is-accent"}`;
      biasLabel.textContent = "Screens lower";
    }
  }

  const preferences = $("preferences");
  const preferCount = summary.preferences.prefer.length;
  const avoidCount = summary.preferences.avoid.length;
  const totalPrefs = preferCount + avoidCount;
  $("pref-count").textContent = totalPrefs ? `${preferCount}+ / ${avoidCount}−` : "None";
  const items = [
    ...summary.preferences.prefer.map(text => node("li", "prefer", text)),
    ...summary.preferences.avoid.map(text => node("li", "avoid", text)),
  ];
  preferences.replaceChildren(...(items.length ? items : [node("li", "", "No preferences in your profile.")]));

  const poolCount = $("pool-count");
  const lastRunEl = $("last-run");
  const statusBadge = $("run-status");
  const statusLabel = $("run-status-label");
  poolCount.textContent = `${summary.pool.papers.toLocaleString("en")} ${summary.pool.papers === 1 ? "paper" : "papers"}`;

  const run = summary.pool.last_run;
  statusBadge.classList.remove("ok", "warn", "error");
  if (!run) {
    lastRunEl.textContent = "No daily run yet";
    statusLabel.textContent = "Idle";
  } else {
    const when = run.finished_at ? timestamp.format(new Date(run.finished_at)) : formatDate(run.date);
    lastRunEl.textContent = run.job === "extra" ? `${when} · extra` : when;
    if (run.status === "succeeded") {
      statusBadge.classList.add("ok");
      statusLabel.textContent = "Healthy";
    } else if (run.status === "running" || run.status === "pending") {
      statusBadge.classList.add("warn");
      statusLabel.textContent = run.status;
    } else {
      statusBadge.classList.add("error");
      statusLabel.textContent = run.status;
    }
  }
}

/* Shortcuts dialog & global keyboard handler */

function toggleShortcutsDialog() {
  if (elements.shortcutsDialog.open) {
    elements.shortcutsDialog.close();
  } else {
    elements.shortcutsDialog.showModal();
  }
}

function isEditableTarget(target) {
  if (!(target instanceof Element)) return false;
  return Boolean(target.closest("input, textarea, select, [contenteditable='true']"));
}

function handleKeydown(event) {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (isEditableTarget(event.target)) return;

  if (event.key === "?") {
    event.preventDefault();
    toggleShortcutsDialog();
    return;
  }

  if (elements.shortcutsDialog.open) return;

  if (event.key === "Escape") {
    if (activeRef) setActiveCard(null);
    return;
  }

  if (event.key === "t") {
    event.preventDefault();
    cycleTheme();
    return;
  }

  if (event.key === "u") {
    event.preventDefault();
    elements.unread.click();
    return;
  }

  if (event.key === "[") {
    if (!elements.previous.disabled) {
      event.preventDefault();
      elements.previous.click();
    }
    return;
  }

  if (event.key === "]") {
    if (!elements.next.disabled) {
      event.preventDefault();
      elements.next.click();
    }
    return;
  }

  if (event.key === "j") {
    event.preventDefault();
    stepActiveCard(1);
    return;
  }

  if (event.key === "k") {
    event.preventDefault();
    stepActiveCard(-1);
    return;
  }

  let current = activeCardElement();
  if (!current && ["d", "b", "o", "r", "n"].includes(event.key)) {
    const first = cardElements()[0];
    if (first) current = setActiveCard(first.dataset.ref, { scroll: true });
  }

  if ((event.key === "d" || event.key === "b") && current) {
    const toggle = current.querySelector(event.key === "d" ? "button.read-toggle" : "button.deep-toggle");
    if (toggle) {
      event.preventDefault();
      toggle.click();
    }
    return;
  }

  if (event.key === "o" && current) {
    const link = current.querySelector("h2 a[href]");
    if (link) {
      event.preventDefault();
      window.open(link.href, "_blank", "noopener,noreferrer");
    }
    return;
  }

  if (event.key === "r" && current) {
    const toggle = current.querySelector("button.quality-toggle");
    if (toggle) {
      event.preventDefault();
      toggle.click();
    }
    return;
  }

  if (event.key === "n" && current) {
    const editor = current.querySelector(".note textarea");
    if (editor) {
      event.preventDefault();
      editor.focus();
    }
    return;
  }

  const digitMatch = /^Digit([1-5])$/.exec(event.code);
  if (digitMatch) {
    if (!current) {
      const first = cardElements()[0];
      if (first) current = setActiveCard(first.dataset.ref, { scroll: true });
    }
    if (current) {
      const field = event.shiftKey ? "quality" : "interest";
      const control = current.querySelector(`.pips button[data-field="${field}"][data-score="${digitMatch[1]}"]`);
      if (control) {
        event.preventDefault();
        control.click();
      }
    }
  }
}

/* Events */

for (const control of [elements.previous, elements.next]) {
  control.addEventListener("click", () => {
    chosenDate = control.dataset.date;
    unread = false;
    activeRef = null;
    updateUrl();
    refresh();
  });
}
elements.unread.addEventListener("click", () => {
  unread = !unread;
  activeRef = null;
  updateUrl();
  refresh();
});
elements.queue.addEventListener("click", event => {
  const control = event.target.closest("button");
  if (!control || control.disabled) return;
  queue = control.dataset.value;
  updateQueueButtons();
  renderList();
});
elements.topic.addEventListener("change", () => setTopicFilter(elements.topic.value));
elements.refresh.addEventListener("click", refresh);
elements.themeToggle.addEventListener("click", cycleTheme);
elements.shortcutsToggle.addEventListener("click", toggleShortcutsDialog);
elements.shortcutsClose.addEventListener("click", () => elements.shortcutsDialog.close());
elements.shortcutsDialog.addEventListener("click", event => {
  if (event.target === elements.shortcutsDialog) elements.shortcutsDialog.close();
});
document.addEventListener("keydown", handleKeydown);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") refresh();
});
const narrow = matchMedia("(max-width: 980px)");
const syncFold = () => { elements.panelFold.open = !narrow.matches; };
narrow.addEventListener("change", syncFold);
syncFold();
applyTheme(loadTheme());
updateQueueButtons();
refresh();
