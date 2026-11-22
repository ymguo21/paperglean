"use strict";

const token = document.querySelector('meta[name="paperflow-token"]').content;
const $ = id => document.getElementById(id);
const elements = {
  previous: $("previous"), next: $("next"), viewDate: $("view-date"), viewCount: $("view-count"),
  refresh: $("refresh"), queue: $("queue"), topic: $("topic"), unrated: $("unrated"),
  notice: $("notice"), cards: $("cards"), panel: $("panel"), panelFold: $("panel-fold"),
};
const OTHER = "__other__";
const initialView = new URLSearchParams(location.search);
const longDate = new Intl.DateTimeFormat("en", { weekday: "short", month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const shortDate = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", timeZone: "UTC" });
const timestamp = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const drafts = new Map();
const saves = new Map();
const openReasons = new Set();
let chosenDate = initialView.get("date");
let unrated = initialView.get("unrated") === "1";
let queue = "";
let topicFilter = "";
let payload = null;
let summary = null;
let dates = [];
let requestNumber = 0;
let saveRevision = 0;
let rendering = false;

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

function formatDate(day, formatter = longDate) {
  return formatter.format(new Date(`${day}T00:00:00Z`));
}

function plural(count, word) {
  return `${count} ${word}${count === 1 ? "" : "s"}`;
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

function isRated(card) {
  const feedback = card.feedback;
  return feedback.interest != null || feedback.quality != null || feedback.note != null;
}

function topicKey(card) {
  return card.topic_id ?? OTHER;
}

/* Header and filters */

function updateNavigation() {
  const anchor = chosenDate || payload?.date;
  const previous = dates.find(entry => entry.date < anchor);
  const next = dates.filter(entry => entry.date > anchor).at(-1);
  for (const [control, entry] of [[elements.previous, previous], [elements.next, next]]) {
    control.disabled = unrated || !entry;
    control.dataset.date = entry?.date || "";
    control.title = entry ? `${formatDate(entry.date)} · ${plural(entry.count, "card")} · ${entry.unrated} unrated` : "";
  }
  elements.viewDate.textContent = unrated ? "All unrated cards" : anchor ? formatDate(anchor) : "Cards";
  elements.unrated.setAttribute("aria-pressed", String(unrated));
  if (payload && payload.status === "done") {
    const waiting = payload.cards.filter(card => !isRated(card)).length;
    elements.viewCount.textContent = unrated
      ? plural(payload.cards.length, "card")
      : `${plural(payload.cards.length, "card")} · ${waiting} unrated`;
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
  for (const control of elements.queue.querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.value === queue));
  }
}

function setTopicFilter(value) {
  topicFilter = value;
  elements.topic.value = value;
  renderList();
  renderSummary();
}

/* Data loading */

async function refresh() {
  const current = ++requestNumber;
  const query = new URLSearchParams(unrated ? { unrated: "1" } : chosenDate ? { date: chosenDate } : {});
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
    summary = await request("/api/summary");
    renderSummary();
  } catch {}
}

function updateUrl() {
  const query = new URLSearchParams(unrated ? { unrated: "1" } : chosenDate ? { date: chosenDate } : {});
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
    setNotice(unrated ? "Every card has feedback. Nothing is waiting." : "This run finished with no cards.");
  } else {
    setNotice(shown.length ? "" : "No cards match these filters.");
  }
  const focused = document.activeElement?.closest?.("#cards textarea");
  const selection = focused ? [focused.selectionStart, focused.selectionEnd] : null;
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
    }
  } catch {}
  return link;
}

function renderCard(card) {
  const article = node("article", `card ${card.path}`);
  article.classList.toggle("rated", isRated(card));
  const [runDate, number] = card.ref.split("/");
  const main = node("div", "card-main");

  const top = node("div", "card-top");
  const cardNo = node("span", "card-no", number);
  cardNo.title = `Card ${card.ref}`;
  const chips = node("div", "chips");
  if (card.path === "explore") chips.append(node("span", "chip explore", "Explore"));
  chips.append(node("span", card.topic_id ? "chip topic" : "chip other", card.topic));
  chips.append(node("span", "chip", card.classification));

  const scores = node("div", "scores");
  const interest = node("span", "score");
  interest.title = "Interest predicted from your topics and past ratings";
  interest.append("Interest", node("strong", "", card.interest.toFixed(1)));
  const quality = button("score");
  quality.title = "Show why the screening gave this quality score";
  quality.append("Quality", node("strong", "", String(card.quality)));
  scores.append(interest, quality);
  top.append(cardNo, chips, scores);

  const heading = node("h2");
  heading.append(titleLink(card));

  const meta = node("ul", "meta");
  if (unrated) meta.append(node("li", "", `Card from ${formatDate(runDate, shortDate)}`));
  for (const label of [
    card.venue, card.decision, card.rating_mean == null ? null : `Review avg ${card.rating_mean}`,
    card.date ? formatDate(card.date, longDate) : null,
  ]) {
    if (label) meta.append(node("li", "", label));
  }

  main.append(top, heading, meta);
  if (card.gist) main.append(node("p", "gist", card.gist));

  const breakdown = node("dl", "breakdown");
  for (const [key, label] of [["problem", "Problem"], ["idea", "Idea"], ["contribution", "Contribution"]]) {
    breakdown.append(node("dt", "", label), node("dd", "", card[key]));
  }
  main.append(breakdown);

  const reason = node("div", "reason");
  reason.id = `reason-${card.paper_id}`;
  reason.append(node("span", "reason-label", `Why quality ${card.quality}`), node("span", "", card.reason));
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

  function update() {
    for (const [field, buttons] of Object.entries(ratings)) {
      for (const [index, control] of buttons.entries()) {
        control.setAttribute("aria-pressed", String(card.feedback[field] === index + 1));
      }
    }
    article.classList.toggle("rated", isRated(card));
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

  for (const [field, label] of [["interest", "Interest"], ["quality", "Quality"]]) {
    const group = node("div", "rating");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", `Your ${field} rating`);
    const pips = node("div", "pips");
    ratings[field] = [1, 2, 3, 4, 5].map(score => {
      const control = button("", String(score));
      control.setAttribute("aria-label", `Your ${field} ${score}`);
      control.title = card.feedback[field] === score ? "Click again to clear" : "";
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
    }
  });
  note.append(caption, editor);
  bar.append(note, status);
  update();
  return bar;
}

/* Profile panel */

function renderSummary() {
  if (!summary) {
    elements.panel.hidden = true;
    return;
  }
  elements.panel.hidden = false;
  const reading = summary.reading;
  $("rated-count").textContent = reading.rated;
  $("card-total").textContent = reading.cards;
  $("week-count").textContent = reading.rated_last_7_days;
  $("unrated-count").textContent = reading.unrated;
  $("rated-meter").style.width = reading.cards ? `${(100 * reading.rated) / reading.cards}%` : "0";

  const list = $("topic-list");
  const entries = [
    ...summary.topics.map(topic => ({ ...topic, key: topic.id })),
    { ...summary.other, key: OTHER, name: "Other", seeds_missing: null },
  ];
  list.replaceChildren(...entries.map(topic => {
    const item = node("li", topic.cards ? "" : "empty");
    const control = button("");
    control.setAttribute("aria-pressed", String(topicFilter === topic.key));
    control.title = topicFilter === topic.key ? "Show all topics" : `Show only ${topic.name}`;
    const detail = node("span", "topic-detail");
    const parts = [];
    if (topic.cards) parts.push(`${topic.rated} rated`);
    if (topic.mean_interest != null) parts.push(`your interest ${topic.mean_interest.toFixed(1)}`);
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
  const alignmentText = $("alignment");
  if (!alignment.count) {
    alignmentText.textContent = "Rate quality on a few cards to compare your scores with the screening.";
  } else {
    const bias = alignment.mean_difference;
    const direction = Math.abs(bias) < 0.05 ? "matches you on average"
      : bias > 0 ? `scores ${bias.toFixed(1)} higher than you on average`
      : `scores ${Math.abs(bias).toFixed(1)} lower than you on average`;
    alignmentText.textContent = `Over ${plural(alignment.count, "card")}, the screening ${direction}; `
      + `${Math.round(alignment.within_one * 100)}% are within one point.`;
  }

  const preferences = $("preferences");
  const items = [
    ...summary.preferences.prefer.map(text => node("li", "prefer", text)),
    ...summary.preferences.avoid.map(text => node("li", "avoid", text)),
  ];
  preferences.replaceChildren(...(items.length ? items : [node("li", "", "No preferences in your profile.")]));

  const pool = $("pool");
  const run = summary.pool.last_run;
  let runText = "No daily run yet.";
  if (run) {
    const when = run.finished_at ? timestamp.format(new Date(run.finished_at)) : formatDate(run.date);
    runText = run.status === "succeeded" ? `Last run ${when}.` : `Last run ${when}: ${run.status}.`;
  }
  pool.textContent = `${summary.pool.papers.toLocaleString("en")} papers in the pool. ${runText}`;
}

/* Events */

for (const control of [elements.previous, elements.next]) {
  control.addEventListener("click", () => {
    chosenDate = control.dataset.date;
    unrated = false;
    updateUrl();
    refresh();
  });
}
elements.unrated.addEventListener("click", () => {
  unrated = !unrated;
  updateUrl();
  refresh();
});
elements.queue.addEventListener("click", event => {
  const control = event.target.closest("button");
  if (!control) return;
  queue = control.dataset.value;
  updateQueueButtons();
  renderList();
});
elements.topic.addEventListener("change", () => setTopicFilter(elements.topic.value));
elements.refresh.addEventListener("click", refresh);
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible") refresh();
});
const narrow = matchMedia("(max-width: 980px)");
const syncFold = () => { elements.panelFold.open = !narrow.matches; };
narrow.addEventListener("change", syncFold);
syncFold();
updateQueueButtons();
refresh();
