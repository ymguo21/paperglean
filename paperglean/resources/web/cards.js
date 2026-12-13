"use strict";

const token = document.querySelector('meta[name="paperglean-token"]').content;
// The profile's output_language; the page's chrome stays English apart from the few labels below.
const language = document.querySelector('meta[name="paperglean-language"]')?.content === "zh" ? "zh" : "en";
const ADJACENT_LABEL = { en: "Adjacent", zh: "相邻" }[language];
const $ = id => document.getElementById(id);
const elements = {
  previous: $("previous"), next: $("next"), viewDate: $("view-date"), viewCount: $("view-count"),
  refresh: $("refresh"),
  shortcutsToggle: $("shortcuts-toggle"), shortcutsDialog: $("shortcuts-dialog"), shortcutsClose: $("shortcuts-close"),
  queue: $("queue"), topic: $("topic"), unread: $("unread"),
  notice: $("notice"), cards: $("cards"), panel: $("panel"), panelFold: $("panel-fold"),
};
const OTHER = "__other__";
const MILESTONES = [10, 25, 50, 100, 250, 500, 1000];
const DEEP_MILESTONES = [5, 10, 25, 50, 100, 250, 500];
const RATING_HINTS = {
  interest: ["Not relevant", "Low interest", "Neutral", "Interested", "Must read"],
  quality: ["Weak", "Below average", "Solid / neutral", "Strong", "Exceptional"],
};
const initialView = new URLSearchParams(location.search);
const longDate = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
const shortDate = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", timeZone: "UTC" });
const actionTimestamp = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric", hour: "numeric", minute: "2-digit" });
const timestamp = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const drafts = new Map();
const saves = new Map();
const openReasons = new Set();
const openWhy = new Set();
let chosenDate = initialView.get("date");
let unread = initialView.get("unread") === "1";
let queue = ["interest", "explore"].includes(initialView.get("queue")) ? initialView.get("queue") : "";
let topicFilter = initialView.get("topic") || "";
let payload = null;
let summary = null;
let dates = [];
let requestNumber = 0;
let saveRevision = 0;
let rendering = false;
let activeRef = null;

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

function interestIcon() {
  return svgIcon([
    { tag: "circle", cx: "8", cy: "8", r: "6.25", stroke: "currentColor", "stroke-width": "1.5" },
    { tag: "circle", cx: "8", cy: "8", r: "3.1", stroke: "currentColor", "stroke-width": "1.4" },
    { tag: "circle", cx: "8", cy: "8", r: "1.05", fill: "currentColor" },
  ], "badge-icon");
}

function exploreIcon() {
  return svgIcon([
    { tag: "circle", cx: "8", cy: "8", r: "6.25", stroke: "currentColor", "stroke-width": "1.5" },
    { d: "M10.8 5.2 9.1 9.1 5.2 10.8 6.9 6.9 10.8 5.2Z", stroke: "currentColor", "stroke-width": "1.4", "stroke-linejoin": "round" },
  ], "badge-icon");
}

function deepIcon(state) {
  if (state === "done") {
    return svgIcon([
      { d: "M4.25 2.5h7.5v11l-3.75-2.6-3.75 2.6z" },
      { d: "M6.1 6.7 7.45 8l2.55-2.6" },
    ]);
  }
  return svgIcon([{ d: "M4.5 2.5h7v11l-3.5-2.75-3.5 2.75z" }]);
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

function nextMilestone(count, tiers = MILESTONES) {
  for (const tier of tiers) {
    if (count < tier) return tier;
  }
  const step = tiers === DEEP_MILESTONES ? 250 : 500;
  return Math.ceil((count + 1) / step) * step;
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
  updateUrl();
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
    updateUrl();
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

// The page's own address: the date or unread view, plus the queue and Topic filters.
function pageQuery() {
  const query = viewQuery();
  if (queue) query.set("queue", queue);
  if (topicFilter) query.set("topic", topicFilter);
  return query;
}

function updateUrl() {
  const query = pageQuery();
  history.replaceState(null, "", query.size ? `/card?${query}` : "/card");
  updateMapLink();
}

// Map opens on the same path or Topic, and remembers this date so its Cards link comes back here.
function updateMapLink() {
  const query = new URLSearchParams();
  if (topicFilter && topicFilter !== OTHER) query.set("path", "interest"), query.set("topic", topicFilter);
  else query.set("path", queue || "interest");
  if (unread) query.set("unread", "1");
  else if (chosenDate) query.set("date", chosenDate);
  $("nav-map").href = `/map?${query}`;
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
  const ribbon = node("span", "deep-ribbon");
  ribbon.setAttribute("aria-hidden", "true");
  article.append(ribbon);
  const main = node("div", "card-main");

  const top = node("div", "card-top");
  const isExplore = card.path === "explore";
  const badge = node("span", `card-badge ${isExplore ? "explore" : "interest"}`);
  badge.title = `Card ${card.ref} · ${isExplore ? "Explore queue" : "Interest queue"}`;
  badge.append(node("span", "badge-no", `#${number}`));
  badge.append(node("span", "badge-sep", "·"));
  badge.append(isExplore ? exploreIcon() : interestIcon());
  badge.append(node("span", "badge-path", isExplore ? "Explore" : "Interest"));

  const divider = node("span", "top-divider");
  divider.setAttribute("aria-hidden", "true");

  const chips = node("div", "chips");
  chips.append(node("span", card.topic_id ? "chip topic" : "chip other", card.topic));
  if (card.why.screening.adjacent) chips.append(adjacentTag(card.why.screening));
  chips.append(node("span", "chip kind", card.classification));
  if (card.why.cluster) {
    const cluster = node("span", "chip cluster", clusterName(card.why.cluster));
    cluster.title = "Research-map cluster this Explore card came from";
    chips.append(cluster);
  }

  const scores = node("div", "scores");
  const interest = button("score interest-toggle");
  interest.title = "Interest: how likely you are to engage with this paper, on 1–5. "
    + "Show why this paper was recommended (i)";
  interest.append("Interest", node("strong", "", card.interest?.toFixed(1) ?? "—"));
  if (card.interest_prior) {
    interest.append(node("span", "score-prior", "prior"));
    interest.title = "Interest rests on its prior: less than one Card’s worth of your feedback is near this paper. "
      + "Show why this paper was recommended (i)";
  }
  const quality = button("score quality-toggle");
  quality.title = "Quality from the screening, on the same 1–5 scale as your Quality rating. Show the rationale (r)";
  quality.append("Quality", node("strong", "", formatQuality(card.quality)));
  scores.append(interest, quality);
  top.append(badge, divider, chips, scores);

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
  if (card.map_url?.startsWith("/map?")) {
    const link = node("a", "card-map-link", "Map");
    link.href = card.map_url;
    link.title = "View this Card on the Research Map";
    const entry = node("li");
    entry.append(link);
    meta.append(entry);
  }

  main.append(top, heading);
  if (meta.childElementCount) main.append(meta);
  if (card.gist) main.append(node("p", "gist", card.gist));

  const breakdown = node("dl", "breakdown");
  for (const [key, label] of [["background", "Background"], ["idea", "Idea"], ["result", "Result"], ["evidence", "Evidence"]]) {
    breakdown.append(node("dt", "", label), node("dd", "", card[key]));
  }
  main.append(breakdown);

  const why = whyPanel(card);
  why.hidden = !openWhy.has(card.ref);
  interest.setAttribute("aria-expanded", String(!why.hidden));
  interest.setAttribute("aria-controls", why.id);
  interest.addEventListener("click", () => {
    why.hidden = !why.hidden;
    if (why.hidden) openWhy.delete(card.ref); else openWhy.add(card.ref);
    interest.setAttribute("aria-expanded", String(!why.hidden));
  });
  main.append(why);

  const reason = node("div", "reason");
  reason.id = `reason-${card.paper_id}`;
  reason.append(node("span", "reason-label", `Quality ${formatQuality(card.quality)} · Screening rationale`));
  const parts = qualityParts(card.quality_scores);
  if (parts) reason.append(node("span", "reason-parts", parts));
  reason.append(node("span", "", card.reason));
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

function adjacentTag(screening) {
  const tag = node("span", "chip adjacent", ADJACENT_LABEL);
  tag.lang = language;
  const placed = screening.topic_id ? `under ${screening.topic}` : "outside your topics";
  tag.title = `From the ${screening.queue_topic} queue; screening placed it ${placed}, `
    + `so it does not count toward ${screening.queue_topic}'s quota`;
  return tag;
}

function clusterName(cluster) {
  return cluster.label || cluster.keywords.slice(0, 3).join(", ") || `Cluster ${cluster.id}`;
}

const QUALITY_PERCENTILE_HINT = "Quality percentile: the paper’s estimated percentile among accepted ICLR, ICML "
  + "and NeurIPS papers (ML conference calibration), from its decision and reviewer ratings within its edition, "
  + "or its venue’s typical value (select.venue_quality).";

function qualityPercentile(value) {
  return `Quality percentile ${Math.round(value * 100)}`;
}

// Interest is recorded as a probability; cards show it on 1–5, marked "prior" under one Card's worth of evidence.
function interestValue(value, evidence) {
  return `${(1 + 4 * value).toFixed(1)}${evidence != null && evidence < 1 ? " (prior)" : ""}`;
}

// Quality is composed from sub-scores in half points; show 4 as "4" and 3.5 as "3.5".
function formatQuality(value) {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

const SOUNDNESS_LABELS = { no_concerns: "no concerns", minor_concerns: "minor concerns", major_concerns: "major concerns" };

// The sub-scores the card's Quality was composed from; null for cards screened before them.
function qualityParts(scores) {
  if (!scores) return null;
  const parts = [
    `Originality ${scores.originality}/5`, `Significance ${scores.significance}/5`,
    `Soundness: ${SOUNDNESS_LABELS[scores.soundness]}`, `Presentation: ${scores.presentation}`,
  ];
  if (scores.preference > 0) parts.push("Matches a preference");
  if (scores.preference < 0) parts.push("Matches an avoid item");
  return parts.join(" · ");
}

function whyPanel(card) {
  const why = card.why;
  const panel = node("div", "reason why");
  panel.id = `why-${card.paper_id}`;
  panel.append(node("span", "reason-label", `${card.path === "explore" ? "Explore" : "Interest"} · Why this card`));
  const grid = node("dl", "why-grid");
  const row = (term, ...content) => {
    const detail = node("dd");
    detail.append(...content);
    grid.append(node("dt", "", term), detail);
    return detail;
  };

  if (why.method === "coverage" && why.coverage.mode) {
    const picked = why.coverage;
    if (picked.path === "interest" && why.topics.length) {
      const [member] = why.topics;
      const topic = row("Topic", node("strong", "", member.name));
      topic.append(node("span", "why-muted", ` · Member at ${member.score.toFixed(2)}`));
    } else if (picked.cluster_kind) {
      row("Cluster kind", picked.cluster_kind);
    }
    const size = picked.tier_size == null ? "" : picked.tier_size === 0 ? " (widened)" : ` (${picked.tier_size} available)`;
    const tier = picked.tier ? `${picked.tier[0].toUpperCase()}${picked.tier.slice(1)} Interest tier${size} · ` : "";
    const score = row("Picked", `${tier}${picked.mode} score ${picked.score.toFixed(2)}`);
    const gainName = picked.fallback ? "Novelty" : "Coverage gain";
    const values = node("span", "why-muted",
      ` · ${gainName} ${picked.diversity.toFixed(2)} · ${qualityPercentile(picked.pre_quality)}`
      + ` · Interest ${interestValue(picked.interest, picked.interest_evidence)}`);
    values.title = `${gainName}: ${picked.fallback
      ? "how unlike your recent Cards the paper is; nothing in the window gained coverage. "
      : "how much of the pool this paper covers that your recent Cards do not, against the largest gain. "}`
      + QUALITY_PERCENTILE_HINT + " Interest: how likely you are to engage with it, on 1–5.";
    score.append(values);
    if (picked.diversity_rank != null && picked.quality_rank != null) {
      const weight = picked.quality_weight ?? 0;
      const rule = row("Score", `(1 − λ) × ${gainName} rank + λ × Quality percentile rank`);
      rule.append(node("span", "why-muted", ` = ${(1 - weight).toFixed(2)} × ${picked.diversity_rank.toFixed(2)}`
        + ` + ${weight.toFixed(2)} × ${picked.quality_rank.toFixed(2)}`));
      rule.title = "Within the drawn window, each candidate is ranked by coverage gain (or novelty) and by Quality "
        + "percentile, as mid-rank percentiles from 0 to 1, and the two ranks are weighted by λ "
        + "(select.quality_weight; 0 in diversity mode, 1 in quality mode)";
    }
    const nearest = picked.nearest_covered;
    const covered = row("Nearest card", nearest ? node("span", "why-title", nearest.title) : "No recent Card with an embedding");
    if (nearest) {
      covered.append(" ", node("span", "why-sim", nearest.similarity.toFixed(2)),
        node("span", "why-muted", ` · of ${picked.covered} recent Card${picked.covered === 1 ? "" : "s"}`));
    }
  } else if (why.method === "coverage" && why.topics.length) {
    const [member] = why.topics;
    const picked = why.coverage;
    const topic = row("Topic", node("strong", "", member.name));
    const membership = node("span", "why-muted", ` · Member at ${member.score.toFixed(2)}`);
    membership.title = "Probability from the topic's Membership Model, trained on its seeds; 0.5 or more is a Member";
    topic.append(membership);
    // A topic's published slot picks from all its listed venues together.
    const pooled = picked.queue === "published" ? "published" : card.venue;
    const unread = `${why.pool} unread ${pooled} Member${why.pool === 1 ? "" : "s"}`;
    const score = row("Picked", picked.tier
      ? node("strong", "", `${picked.tier[0].toUpperCase()}${picked.tier.slice(1)} interest tier`)
      : `Best of ${unread}`);
    if (picked.tier) score.append(` · best of ${unread}`);
    if (picked.tier) {
      score.title = "Your Interest model ranks the topic's unread Members well enough to split them into high, "
        + "medium and low tiers; each pick draws a tier and takes the best-scoring Member in it";
    }
    const parts = node("span", "why-muted", ` · score ${picked.score.toFixed(2)} · `
      + `${picked.fallback ? "Novelty" : "Coverage gain"} ${(picked.fallback
        ? 1 - (picked.nearest_covered?.similarity ?? 0) : picked.coverage_gain).toFixed(2)}`);
    parts.title = (picked.fallback
      ? "Your recent cards already cover this topic, so the pick is the Member least like any of them. "
      : "Coverage gain: how much of the topic, weighted by membership, this paper covers that your recent cards "
        + "in it do not. ")
      + "This Card was picked by an earlier rule. Cards are now scored within the drawn window as "
      + "(1 − λ) × Coverage gain rank + λ × Quality percentile rank";
    score.append(parts);
    const nearest = picked.nearest_covered;
    const covered = row("Nearest card", nearest
      ? node("span", "why-title", nearest.title)
      : "No recent card in this topic yet");
    if (nearest) {
      const similarity = node("span", "why-sim", nearest.similarity.toFixed(2));
      similarity.title = "Similarity to the nearest of the topic's recent cards, measured within the topic (0: unrelated)";
      covered.append(" ", similarity, node("span", "why-muted",
        ` · of ${picked.covered} recent card${picked.covered === 1 ? "" : "s"} in this topic`));
    }
  } else if (why.method === "select" && why.topics.length) {
    const [member] = why.topics;
    const topic = row("Topic", node("strong", "", member.name));
    const membership = node("span", "why-muted", ` · Member at ${member.score.toFixed(2)}`);
    membership.title = "Probability from the topic's Membership Model, trained on its seeds; 0.5 or more is a Member";
    topic.append(membership);
    const picked = why.select;
    const factors = picked.factors;
    const score = row("Selected", `score ${picked.score.toFixed(2)} of ${why.pool} eligible ${card.venue} papers`);
    const parts = node(
      "span", "why-muted",
      ` · Diversity ${factors.diversity.toFixed(2)} × Quality ${factors.quality.toFixed(2)} × Interest ${factors.interest.toFixed(2)}`,
    );
    parts.title = "Diversity halves for each card you already had with this label; Quality maps 1–5 onto 0.5–1; "
      + "Interest maps what you engage with onto 0.9–1";
    score.append(parts);
    if (card.diversity) {
      const label = row("Diversity", card.diversity.label);
      label.append(node("span", "why-muted", card.diversity.earlier
        ? ` · ${card.diversity.earlier} earlier card${card.diversity.earlier === 1 ? "" : "s"} with this label`
        : " · the first card with this label"));
    }
  } else if (why.method === "interest" && why.topics.length) {
    const [first, second] = why.topics;
    const detail = row("Topic", node("strong", "", first.name));
    detail.append(first.rank && why.pool
      ? ` — #${first.rank} of ${why.pool.toLocaleString("en")} ${card.venue} papers`
      : ` — score ${first.score.toFixed(2)}`);
    if (second) {
      detail.append(node("span", "why-muted", ` · next: ${second.name}${second.rank ? ` #${second.rank}` : ""}`));
    }
  } else if (why.cluster) {
    const cluster = why.cluster;
    const detail = row("Cluster", node("strong", "", clusterName(cluster)));
    const near = cluster.near_topics.length ? `near ${cluster.near_topics.join(", ")}` : "near your topics";
    // Cards recorded before kinds came from gate scores have no interest_share (null); passed_over is null
    // unless discovery.passed_over_weight was on when the card was picked.
    const share = cluster.interest_share;
    const far = share == null ? "outside your topics' areas" : "far from your topics";
    // A core cluster (map_kind, null on cards picked before Explore drew core clusters) is recorded with the near
    // draw, kind adjacent; its Members are Interest cards, so an Explore card from it is one of its other papers.
    const core = cluster.map_kind === "core";
    const place = node("span", "why-muted", ` · ${core
      ? (cluster.near_topics.length ? `core to ${cluster.near_topics.join(", ")}` : "core to your topics")
      : cluster.kind === "adjacent" ? near : far}`);
    if (core) {
      place.title = "At least 20% of this cluster's papers fit your topics. While the Interest path is on, its "
        + "Members come as Interest cards and Explore shows its other papers";
    }
    detail.append(place);
    if (share != null) {
      const fits = node("span", "why-muted", ` · ${Math.round(share * 100)}% of its papers fit your topics`);
      fits.title = "Share of the cluster's papers that a topic gate scores at 0.5 or more";
      detail.append(fits);
    }
    if (cluster.label && cluster.keywords.length) detail.append(node("span", "why-keywords", cluster.keywords.join(" · ")));
    // Cards picked before interest tiers have no tier (null).
    if (cluster.tier) {
      const recent = cluster.recent_cards
        ? `${cluster.recent_cards} Explore card${cluster.recent_cards === 1 ? "" : "s"} from this cluster`
        : "no Explore card from this cluster";
      // run_picks is null on cards picked while a cluster gave at most one card a day.
      const earlier = cluster.run_picks
        ? ` · drawn ${cluster.run_picks} time${cluster.run_picks === 1 ? "" : "s"} earlier in this run`
        : "";
      const picked = row(
        "Picked", node("strong", "", `${cluster.tier[0].toUpperCase()}${cluster.tier.slice(1)} interest tier`),
        node("span", "why-muted", ` · ${recent} in the last ${cluster.recent_days} days${earlier}`),
      );
      picked.title = "Explore ranks the clusters it can draw from for this venue by how likely you are to engage "
        + "with their cards, and draws each pick from the high, medium or low tier. Within a tier, a cluster "
        + "is drawn less often for each card it gave recently and each earlier pick in the same run";
    }
    const passed = cluster.passed_over ?? 0;
    // While the Interest path is on, a cluster's own counts are its Explore cards and its Interest cards count apart,
    // capped (see the tooltip). That holds for every cluster on cards picked by interest tier (tier set), and for
    // core clusters on older cards.
    const exploreOnly = core || Boolean(cluster.tier);
    const cards = exploreOnly ? "Explore cards" : "cards";
    const history = row("History", cluster.liked || cluster.disliked || passed
      ? `Earlier ${cards} from this cluster: ${cluster.liked} liked, ${cluster.disliked} rated 1–2`
        + (passed ? `, ${passed} read and passed over` : "")
      : `No feedback on ${cards} from this cluster yet`);
    history.title = "Liked: rated 4–5, or marked for deep reading without a rating. "
      + "Feedback on nearby Explore clusters in the same area also counts a little, at most as much as four cards"
      + (cluster.tier ? ". While the Interest path is on, so does your feedback on this cluster's Interest cards, "
        + "at most as much as four cards" : "");
  } else {
    row("Pick", `Newest ${card.venue} papers (no research map yet)`);
  }

  if (why.neighbors.length) {
    const list = node("ul", "why-neighbors");
    for (const neighbor of why.neighbors) {
      const item = node("li", neighbor.kind === "rated" && neighbor.interest <= 2 ? "negative" : "");
      const tag = neighbor.kind === "seed"
        ? `Seed${neighbor.topic ? ` · ${neighbor.topic}` : ""}`
        : `You rated ${neighbor.interest}`;
      item.append(node("span", "why-tag", tag), node("span", "why-title", neighbor.title));
      if (neighbor.ref) item.append(node("span", "why-muted", neighbor.ref));
      const similarity = node("span", "why-sim", neighbor.similarity.toFixed(2));
      similarity.title = "Cosine similarity of title and abstract embeddings";
      item.append(similarity);
      list.append(item);
    }
    row("Similar to", list);
  }

  const screening = why.screening;
  // A card Screening left outside your topics, moved to a topic when that topic was first activated.
  const moved = screening.relabeled_to ? node("span", "why-muted",
    ` · now under ${screening.relabeled_to}, whose Membership Model took it when the topic was first activated`) : "";
  if (screening.adjacent) {
    const placed = screening.topic_id
      ? ["Placed under ", node("strong", "", screening.topic)]
      : ["Placed outside your topics"];
    const from = node("span", "why-muted", ` · from the ${screening.queue_topic} queue, not counted toward its quota`);
    const detail = row("Screening", adjacentTag(screening), " ", ...placed, from, moved, ` — ${screening.reason}`);
    detail.classList.add("why-adjacent");
  } else {
    row("Screening", node("strong", "", screening.topic), moved, ` — ${screening.reason}`);
  }

  panel.append(grid);
  if (!why.recorded) {
    panel.append(node("p", "why-note", "This card predates recorded reasons; similar papers use your current ratings."));
  }
  return panel;
}

function feedbackControls(card, article) {
  const bar = node("div", "feedback");
  const status = node("p", "save-status");
  status.setAttribute("role", "status");
  const ratings = {};
  let statusTimer;
  let pendingNote;

  const readBtn = button("read-toggle");
  const readOff = node("span", "toggle-state state-off");
  readOff.append(readIcon(false), node("span", "", "Read"));
  const readOn = node("span", "toggle-state state-on");
  readOn.append(readIcon(true), node("span", "", "Read"));
  readBtn.append(readOff, readOn);

  const deepBtn = button("deep-toggle");
  const deepOff = node("span", "toggle-state state-off");
  deepOff.append(deepIcon("off"), node("span", "", "Deep read"));
  const deepOn = node("span", "toggle-state state-on");
  deepOn.append(deepIcon("on"), node("span", "", "Deep read"));
  const deepDone = node("span", "toggle-state state-done");
  deepDone.append(deepIcon("done"), node("span", "", "Deep read"));
  deepBtn.append(deepOff, deepOn, deepDone);

  function syncReadButton() {
    const read = isRead(card);
    const readAt = card.feedback?.read_at;
    readBtn.setAttribute("aria-pressed", String(read));
    readBtn.title = read
      ? readAt
        ? `Read on ${actionTimestamp.format(new Date(readAt))} · Click or press d to undo`
        : "Marked as read · Click or press d to undo"
      : "Mark as read (d)";
    readOff.setAttribute("aria-hidden", String(read));
    readOn.setAttribute("aria-hidden", String(!read));
    article.classList.toggle("is-read", read);
  }

  function update() {
    syncReadButton();
    const marked = Boolean(card.feedback.deep_marked_at);
    const done = card.feedback.deep_done_at;
    const isDone = Boolean(done);
    deepBtn.setAttribute("aria-pressed", String(marked || isDone));
    deepBtn.classList.toggle("is-done", isDone);
    deepBtn.title = isDone
      ? `Deep-read on ${actionTimestamp.format(new Date(done))} · Click or press b to clear`
      : marked
        ? "Queued for deep reading · Click or press b to mark as deep-read"
        : "Mark for deep reading (b)";
    deepOff.setAttribute("aria-hidden", String(marked || isDone));
    deepOn.setAttribute("aria-hidden", String(!marked || isDone));
    deepDone.setAttribute("aria-hidden", String(!isDone));
    article.classList.toggle("is-deep", marked || isDone);
    article.classList.toggle("is-deep-done", isDone);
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
          headers: { "Content-Type": "application/json", "X-PaperGlean-Token": token },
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
    const change = card.feedback.deep_done_at
      ? { deep: false }
      : card.feedback.deep_marked_at
        ? { deep_done: true }
        : { deep: true };
    save(change).then(() => { deepBtn.disabled = false; });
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

  const totalDeep = summary.reading.deep_done ?? 0;
  const deepPending = summary.reading.deep_pending ?? 0;
  const deepGoal = nextMilestone(totalDeep, DEEP_MILESTONES);
  $("all-deep-count").textContent = totalDeep;
  const queuedEl = $("deep-queued");
  queuedEl.hidden = deepPending === 0;
  queuedEl.textContent = deepPending ? ` (${deepPending} queued)` : "";
  $("deep-milestone-goal").textContent = `${totalDeep} / ${deepGoal}`;
  $("deep-milestone-meter").style.width = `${Math.min(100, (100 * totalDeep) / deepGoal)}%`;
}

const RELATIONS = {
  new: () => "new topic",
  part_of_topic: topic => `uncovered part of ${topic}`,
  broaden_topic: topic => `would broaden ${topic}`,
};

function renderDiscovery() {
  const discovery = summary.discovery;
  const list = $("discovery-list");
  const note = $("discovery-note");
  const found = discovery.emerging;
  const other = discovery.other ?? 0;
  const drafted = discovery.source === "llm";
  let meta = "No map yet";
  if (discovery.map) meta = found.length ? `${found.length} ${drafted ? "proposed" : "grouped"}` : "None yet";
  $("discovery-meta").textContent = meta;
  list.replaceChildren(...found.map(entry => {
    const item = node("li");
    const titles = entry.cards.map(card => card.title);
    const name = node("span", "discovery-name", entry.name || titles[0]);
    name.title = entry.reason || titles.join("\n");
    const parts = [`${entry.cards.length} cards`];
    if (entry.relation) parts.push(RELATIONS[entry.relation](entry.related_topic));
    else parts.push("not yet named");
    item.append(name, node("span", "discovery-detail", parts.join(" · ")));
    return item;
  }));
  list.hidden = !found.length;
  if (!discovery.map) {
    note.textContent = "The research map is built on the next daily run once the pool is large enough.";
  } else if (!found.length) {
    note.textContent = other
      ? `${other} card${other === 1 ? "" : "s"} you liked sit outside your topics. Ask your agent to “Find emerging interests”.`
      : "Cards you rate 4–5 or mark for deep reading outside your topics are grouped here into possible topics.";
  } else if (!drafted) {
    note.textContent = "Ask your agent to “Find emerging interests” to name these groups and preview them as topics.";
  } else {
    note.textContent = "Ask your agent to turn one into a topic, e.g. “Find emerging interests”.";
  }
}

function renderSummary() {
  if (!summary) {
    elements.panel.hidden = true;
    return;
  }
  elements.panel.hidden = false;
  if (summary.user_id) {
    $("panel-user-id").textContent = summary.user_id;
    $("panel-avatar").textContent = summary.user_id.charAt(0).toUpperCase();
    elements.panel.setAttribute("aria-label", `${summary.user_id} profile summary`);
    document.title = `PaperGlean · ${summary.user_id}`;
  }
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

  renderDiscovery();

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

  // Preferences are grouped by contribution profile (ml, ai4bio, ...); each group is labelled with its profile.
  const preferences = $("preferences");
  const groups = Object.entries(summary.preferences);
  const preferCount = groups.reduce((sum, [, lists]) => sum + lists.prefer.length, 0);
  const avoidCount = groups.reduce((sum, [, lists]) => sum + lists.avoid.length, 0);
  const totalPrefs = preferCount + avoidCount;
  $("pref-count").textContent = totalPrefs ? `${preferCount}+ / ${avoidCount}−` : "None";
  const items = groups.filter(([, lists]) => lists.prefer.length + lists.avoid.length).flatMap(([profile, lists]) => [
    node("li", "pref-profile", profile),
    ...lists.prefer.map(text => node("li", "prefer", text)),
    ...lists.avoid.map(text => node("li", "avoid", text)),
  ]);
  preferences.replaceChildren(...(items.length ? items : [node("li", "", "No preferences in your profile.")]));

  const poolCount = $("pool-count");
  const lastRunEl = $("last-run");
  const statusBadge = $("run-status");
  const statusLabel = $("run-status-label");
  poolCount.textContent = `${summary.pool.papers.toLocaleString("en")} ${summary.pool.papers === 1 ? "paper" : "papers"}`;

  const run = summary.pool.last_run;
  statusBadge.classList.remove("ok", "warn", "error");
  const feedErrors = Object.values(run?.feed_errors ?? {});
  statusBadge.title = feedErrors.join("\n");
  if (!run) {
    lastRunEl.textContent = "No daily run yet";
    statusLabel.textContent = "Idle";
  } else {
    const when = run.finished_at ? timestamp.format(new Date(run.finished_at)) : formatDate(run.date);
    lastRunEl.textContent = run.job === "extra" ? `${when} · extra` : when;
    if (run.status === "succeeded") {
      statusBadge.classList.add(feedErrors.length ? "warn" : "ok");
      const onlyArxiv = feedErrors.length === 1 && run.feed_errors.arxiv;
      statusLabel.textContent = !feedErrors.length ? "Healthy" : onlyArxiv ? "arXiv fetch failed" : "Feed fetch failed";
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

  if (event.key === "i" && current) {
    const toggle = current.querySelector("button.interest-toggle");
    if (toggle) {
      event.preventDefault();
      toggle.click();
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
  updateUrl();
  renderList();
});
elements.topic.addEventListener("change", () => setTopicFilter(elements.topic.value));
elements.refresh.addEventListener("click", refresh);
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
updateQueueButtons();
updateMapLink();
refresh();
