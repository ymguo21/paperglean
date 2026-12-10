"use strict";

const $ = id => document.getElementById(id);
const names = { interest: "Interest", coverage: "Coverage", quality: "Quality" };
const circle = 2 * Math.PI;
const dialStart = -Math.PI / 2;
const percent = value => `${Math.round(value * 100)}%`;
const number = new Intl.NumberFormat("en");
const exact = value => value.toFixed(2);
const capitalize = text => text[0].toUpperCase() + text.slice(1);
// Interest is a probability; the map shows it on the Cards' 1–5 scale.
const interestText = (value, prior) => value == null ? "—" : `${(1 + 4 * value).toFixed(1)}${prior ? " (prior)" : ""}`;
const qualityText = value => value == null ? "—" : String(Math.round(value * 100));
const plural = (count, word) => `${number.format(count)} ${count === 1 ? word : `${word}s`}`;
const QUALITY_HINT = "Percentile among accepted ICLR, ICML and NeurIPS papers (ML conference calibration)";
const MAP_COLORS = [
  "interest", "coverage", "quality", "interest-ring", "card-read", "card-unread", "line", "seed",
];
// Each progress row's colour, which the Cluster rings take when that row is selected.
const RING_COLORS = { coverage: "coverage", quality: "quality", interest: "interest-ring" };
// The principles plot's High Quality probability axis runs from 0 to this; Clusters above it sit at its edge.
const QUALITY_AXIS = .5;
// Besides Clusters with Interest evidence, label this many of the highest High Quality probabilities.
const LABELED_QUALITY = 8;
// Backbone links between Cards less similar than this are drawn fainter; they still hold the layout together.
// In a Topic, the High Quality and High Interest rows show only the Members with these flags.
const GROUP_FLAGS = { quality: "high_quality", interest: "high_interest" };
const WEAK_BRIDGE = .35;
const PRIOR_HINT = "prior only: too little of your feedback is near it";

function el(tag, className, text) {
  const item = document.createElement(tag);
  if (className) item.className = className;
  if (text != null) item.textContent = text;
  return item;
}

function button(className, text) {
  const item = el("button", className, text);
  item.type = "button";
  return item;
}

function external(url, text = "Open ↗") {
  try {
    const target = new URL(url);
    if (!["http:", "https:"].includes(target.protocol)) return null;
    const link = el("a", "map-link", text);
    link.href = target.href;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    return link;
  } catch {
    return null;
  }
}

// In-page explanations. The Orca browser shows no native title tooltips, so every explanation on this page opens
// in one floating box: on hover, on keyboard focus, and on click or tap (a second click, a click elsewhere or Esc
// closes it). Elements whose click already does something open it on hover and focus only. The text also stays in
// the element as a visually hidden description for screen readers.
const help = { owner: null, pinned: false };
let helpCount = 0;

function attachHelp(element, text, { clickOpens = true, focusable = true } = {}) {
  element.removeAttribute("title");
  element.querySelector(":scope > .help-text")?.remove();
  const described = el("span", "visually-hidden help-text", text);
  described.id = `help-${++helpCount}`;
  element.append(described);
  element.setAttribute("aria-describedby", described.id);
  element.dataset.help = text;
  if (focusable && !element.matches("a, button, input, textarea, select, [tabindex]")) element.tabIndex = 0;
  element.addEventListener("mouseenter", () => { if (!help.pinned) showHelp(element); });
  element.addEventListener("mouseleave", () => { if (!help.pinned && help.owner === element) hideHelp(); });
  element.addEventListener("focus", () => { if (!help.pinned) showHelp(element); });
  element.addEventListener("blur", () => { if (!help.pinned && help.owner === element) hideHelp(); });
  if (clickOpens) {
    element.addEventListener("click", event => {
      event.stopPropagation();
      if (help.pinned && help.owner === element) return hideHelp();
      showHelp(element);
      help.pinned = true;
    });
  }
  return element;
}

function showHelp(element) {
  const box = $("map-help");
  box.textContent = element.dataset.help;
  box.hidden = false;
  help.owner = element;
  help.pinned = false;
  // Below the element, or above it when there is no room; always inside the viewport.
  const anchor = element.getBoundingClientRect();
  const width = Math.min(320, innerWidth - 16);
  box.style.maxWidth = `${width}px`;
  const size = box.getBoundingClientRect();
  const left = Math.min(Math.max(8, anchor.left + anchor.width / 2 - size.width / 2), innerWidth - size.width - 8);
  const below = anchor.bottom + 8;
  const top = below + size.height > innerHeight - 8 ? Math.max(8, anchor.top - size.height - 8) : below;
  box.style.left = `${Math.round(left)}px`;
  box.style.top = `${Math.round(top)}px`;
}

function hideHelp() {
  $("map-help").hidden = true;
  help.owner = null;
  help.pinned = false;
}

document.addEventListener("click", event => {
  if (help.owner && !help.owner.contains(event.target) && !$("map-help").contains(event.target)) hideHelp();
});
document.addEventListener("keydown", event => { if (event.key === "Escape" && help.owner) hideHelp(); });
addEventListener("scroll", () => { if (help.owner) hideHelp(); }, { capture: true, passive: true });

function metric(attribute, { label = names[attribute], scope, value, text, note, title, bar = true }) {
  const row = el("div", `map-metric ${attribute}`);
  row.dataset.attribute = attribute;
  const head = el("div", "map-metric-head");
  head.append(el("span", "map-metric-name", label));
  if (scope) head.append(el("span", "map-metric-scope", scope));
  if (note) head.append(note);
  const amount = el("span", "map-metric-value", text ?? (value == null ? "—" : percent(value)));
  head.append(amount);
  row.append(head);
  if (bar) {
    const meter = el("progress");
    meter.max = 1;
    meter.value = value ?? 0;
    meter.setAttribute("aria-label", [label, scope].filter(Boolean).join(" "));
    meter.setAttribute("aria-valuetext", amount.textContent);
    row.append(meter);
  }
  if (title) attachHelp(row, title);
  return row;
}

// One progress row: how much of a group of papers is covered, as a large percentage, its count and a thick bar.
// Every row is Coverage; its name says which papers. Definitions and settings notes live in the tooltip.
function progressRow(attribute, { name, share, count, tip, help: helpOptions }) {
  const row = el("div", `map-progress-row ${attribute}`);
  row.dataset.attribute = attribute;
  const head = el("div", "map-progress-head");
  head.append(el("span", "map-progress-name", "Coverage"), el("span", "map-progress-scope", name));
  const figures = el("div", "map-progress-figures");
  // Small shares keep a decimal, so 3.6% does not read as 4%.
  const shown = share == null ? "—" : share > 0 && share < .1 ? `${(share * 100).toFixed(1)}%` : percent(share);
  const value = el("span", "map-progress-value", shown);
  figures.append(value, el("span", "map-progress-count", count));
  const meter = el("progress", "map-progress-bar");
  meter.max = 1;
  meter.value = share ?? 0;
  meter.setAttribute("aria-label", `Coverage, ${name}`);
  meter.setAttribute("aria-valuetext", `${value.textContent}, ${count}`);
  row.append(head, figures, meter);
  return attachHelp(row, tip, helpOptions);
}

// Three Coverage rows: all papers, High Quality (Quality percentile in the top 30%) and High Interest (Interest in
// the top 30%), the two top groups named with their cut. The top 30% is a cut by score, per Topic or per venue, so
// papers tied at the cut all count.
// Each row explains itself in one short line: `all` names the first row's papers, `of` whose top 30% the others
// take, `where` narrows them to a Cluster, and `extra` says what a click does, for every row or per row.
function progressRows(progress, meta, {
  unit = "Member", all = "All Members of this Topic", of = "of this Topic", where = "", extra = "",
  help: helpOptions,
} = {}) {
  const top = percent(meta.top_fraction);
  const click = attribute => (typeof extra === "string" ? extra : extra[attribute] ?? "");
  const count = ({ covered, count }) => (count
    ? `${number.format(covered)} / ${number.format(count)} covered` : "None here");
  const { coverage, quality, interest } = progress;
  const ranking = "ranked" in interest ? interest : meta.ranking ?? { ranked: true };
  const off = ranking.ranked ? "" : " Interest ranking is off here.";
  const best = by => `Top ${top} ${of} by ${by}, ties included${where}.`;
  return [
    progressRow("coverage", {
      name: unit === "paper" ? "All papers" : "All Members", share: coverage.share, count: count(coverage),
      tip: `${all}. Covered: a recent Card is close enough.${click("coverage")}`, help: helpOptions,
    }),
    progressRow("quality", {
      name: `High Quality (Top ${top})`, share: quality.share, count: count(quality),
      tip: `${best("Quality percentile")}${click("quality")}`, help: helpOptions,
    }),
    progressRow("interest", {
      name: `High Interest (Top ${top})`, share: interest.share, count: count(interest),
      tip: `${best("Interest")}${off}${click("interest")}`, help: helpOptions,
    }),
  ];
}

function scopeParams() {
  const query = new URLSearchParams(location.search);
  const path = query.get("path") === "explore" ? "explore" : "interest";
  return {
    path, topic: query.get("topic") || "", venue: query.get("venue") || "",
    card: query.get("card") || "", cluster: query.get("cluster") || "",
    // The Cards page's date or unread view, carried so its link brings the reader back there.
    date: query.get("date") || "", unread: query.get("unread") === "1" ? "1" : "",
  };
}

let state = scopeParams();
// Explore: which covered share the arcs show (the selected top row), and how the Clusters are arranged.
let arcMode = "coverage";
// A Topic: which Members the map shows (the selected top row): all of them, or only High Quality or High Interest.
let memberGroup = "coverage";
let arrangement = "map";
let view;
let selection;
let run = 0;
let detailRun = 0;
const requests = new Map();

function mapUrl(scope) {
  const query = new URLSearchParams({ path: scope.path });
  const keys = scope.path === "interest" ? ["topic", "card"] : ["venue", "cluster"];
  for (const key of [...keys, "date", "unread"]) if (scope[key]) query.set(key, scope[key]);
  return `/map?${query}`;
}

// Cards opens on the same filter as the map, at the date the reader came from.
function cardsUrl(scope) {
  const query = new URLSearchParams();
  if (scope.unread) query.set("unread", "1");
  else if (scope.date) query.set("date", scope.date);
  query.set("queue", scope.path);
  if (scope.path === "interest" && scope.topic) query.set("topic", scope.topic);
  return `/card?${query}`;
}

function setScope(changes) {
  state = { ...state, ...changes };
  history.pushState(null, "", mapUrl(state));
  load();
}

function getData(endpoint, params = {}) {
  const query = new URLSearchParams(Object.entries(params).filter(([, value]) => value));
  const url = query.size ? `${endpoint}?${query}` : endpoint;
  if (!requests.has(url)) {
    const request = fetch(url).then(async response => {
      const payload = await response.json();
      if (response.ok) return payload;
      throw Object.assign(new Error(payload.error), { status: response.status });
    });
    requests.set(url, request);
    request.catch(() => { if (requests.get(url) === request) requests.delete(url); });
  }
  return requests.get(url);
}

function status(message) {
  const notice = $("map-notice");
  notice.textContent = message;
  notice.hidden = !message;
}

function scopeButtons(items, selected, pick) {
  const nav = $("map-filters");
  nav.setAttribute("aria-label", state.path === "interest" ? "Topics" : "Explore venues");
  nav.replaceChildren(...items.map(item => {
    const control = button("", item.name);
    control.setAttribute("aria-pressed", String(item.id === selected));
    control.addEventListener("click", () => pick(item.id));
    return control;
  }));
  nav.querySelector('[aria-pressed="true"]')?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

async function load() {
  const revision = ++run;
  ++detailRun;
  const scope = state;
  const explore = scope.path === "explore";
  view = selection = null;
  $("nav-cards").href = cardsUrl(scope);
  for (const control of $("map-path").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.path === scope.path));
  }
  $("map-progress").hidden = true;
  $("map-topics").hidden = true;
  $("map-split").hidden = true;
  status("Loading map…");
  try {
    let overview;
    try {
      overview = await getData("/api/map", { venue: explore ? scope.venue : "" });
    } catch (error) {
      if (!explore || !scope.venue || error.status !== 404) throw error;
      overview = await getData("/api/map");
      if (revision !== run) return;
      scope.venue = "";
      history.replaceState(null, "", mapUrl(scope));
    }
    if (revision !== run) return;
    const meta = overview[scope.path];
    const items = explore
      ? [{ id: "", name: "All Explore" }, ...meta.venues]
      : [{ id: "", name: "All Topics" }, ...meta.topics];
    if (!explore && scope.topic && !meta.topics.some(item => item.id === scope.topic)) {
      scope.topic = scope.card = "";
      history.replaceState(null, "", mapUrl(scope));
    }
    const active = explore ? scope.venue : scope.topic;
    scopeButtons(items, active, id => {
      if (id !== active) setScope(explore ? { venue: id } : { topic: id, card: "" });
    });
    let data = meta;
    if (!explore && scope.topic) data = await getData("/api/map/topic", { id: scope.topic });
    if (revision !== run) return;
    $("map-progress").replaceChildren(...progressRows(data.progress, meta, explore
      ? {
        unit: "paper", all: "All Explore papers", of: "of each venue", help: { clickOpens: false },
        extra: " Click to show it as the rings.",
      }
      : scope.topic ? {
        help: { clickOpens: false },
        extra: {
          coverage: " Click to show every Member.", quality: " Click to show only them on the map.",
          interest: " Click to show only them on the map.",
        },
      } : { all: "All Members of your Topics", of: "of each Topic" }));
    $("map-progress").hidden = false;
    $("map-progress").classList.toggle("selectable", explore || Boolean(scope.topic));
    if (explore) arcSwitch();
    else if (scope.topic) memberSwitch();
    status("");

    if (explore) {
      if (!meta.enabled) return status("Explore is disabled.");
      if (!overview.has_map) return status("The Research Map has not been built yet.");
      if (!meta.clusters.length) return status("No Explore papers have been placed on the Research Map.");
      const points = meta.clusters.map(item => point(item, "cluster", [item.x, item.y]));
      view = { points, edges: [], seedEdges: [], cardEdges: [], data, explore };
      showPlot(points.find(item => String(item.data.id) === scope.cluster && scope.cluster));
    } else if (scope.topic) {
      const points = [
        ...data.members.map(item => point(item, "member")),
        ...data.seeds.map(item => point(item, "seed")),
        ...data.cards.map(item => point(item, "card")),
      ];
      if (!points.length) return status("No papers are available for this Topic.");
      view = { points, edges: data.edges, seedEdges: data.seed_edges, cardEdges: data.card_edges, data, explore };
      showPlot(points.find(item => item.kind === "card" && item.data.ref === scope.card));
    } else {
      renderTopics(meta);
    }
  } catch {
    if (revision === run) status("Could not load the map. Try Refresh.");
  }
}

// The three top rows are one choice, by click or by Enter or Space: `pick` gets the chosen row's attribute.
function rowSwitch(selected, pick) {
  for (const row of $("map-progress").children) {
    const attribute = row.dataset.attribute;
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.setAttribute("aria-pressed", String(attribute === selected));
    const press = () => {
      for (const other of $("map-progress").children) other.setAttribute("aria-pressed", String(other === row));
      pick(attribute);
    };
    row.addEventListener("click", press);
    row.addEventListener("keydown", event => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      press();
    });
  }
}

// The three Explore rows choose which covered share the Cluster arcs show.
function arcSwitch() {
  $("map-explore-key").dataset.ring = arcMode;
  rowSwitch(arcMode, attribute => {
    arcMode = attribute;
    $("map-explore-key").dataset.ring = arcMode;
    graph.schedule();
  });
}

// A Topic's three rows choose which Members the map shows; the layout stays as it is.
function memberSwitch() {
  rowSwitch(memberGroup, attribute => {
    memberGroup = attribute;
    groupKey();
    if (selection && !shown(selection)) choose(null);
    graph.hover(null);
    graph.schedule();
  });
}

// Whether a point is in the chosen row's group: every point under All Members (and on Explore); under High Quality or
// High Interest, the Members and Cards with that group's flag.
function inGroup(item) {
  return view.explore || memberGroup === "coverage" || Boolean(item.data[GROUP_FLAGS[memberGroup]]);
}

// Whether a point is drawn: the group's papers, and every Card, since Cards are what covers. A Card keeps its read or
// unread colour; every paper in the group wears a frame in the row's colour (square on Cards, round on Members), so
// the framed papers add up to the row's count.
function shown(item) {
  return item.kind === "card" || inGroup(item);
}

// The row a Topic map is filtered to (High Quality or High Interest), or null under All Members and on Explore.
function filteredGroup() {
  return view && !view.explore && memberGroup !== "coverage" ? memberGroup : null;
}

// The legend entry for the group frame, shown only while a group is chosen.
function groupKey() {
  const group = filteredGroup();
  const key = $("key-group");
  key.hidden = !group;
  $("key-seed").hidden = Boolean(group);  // Seeds are hidden while a group is chosen.
  $("map-topic-key").dataset.group = group ?? "";
  if (group) {
    const name = group === "quality" ? "High Quality" : "High Interest";
    key.querySelector(".key-group-name").textContent = `${name} (Top ${percent(view.data.top_fraction)})`;
  }
}

function renderTopics(meta) {
  if (!meta.topics.length) return status("No active Topics.");
  $("map-topics").replaceChildren(...meta.topics.map(topic => {
    const target = { topic: topic.id, card: "" };
    const link = el("a", "map-topic");
    link.href = mapUrl({ ...state, ...target });
    const head = el("span", "map-topic-head");
    head.append(el("span", "map-topic-name", topic.name), el("span", "map-topic-count", plural(topic.count, "Member")));
    // A Topic card is a link: its rows explain themselves on hover, and a click opens the Topic.
    link.append(head, ...progressRows(topic.progress, meta, { help: { clickOpens: false, focusable: false } }));
    link.addEventListener("click", event => {
      if (event.button || event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;
      event.preventDefault();
      setScope(target);
    });
    return link;
  }));
  $("map-topics").hidden = false;
}

function point(data, kind, position = data.position) {
  return { data, kind, position, key: `${kind}-${data.id}` };
}

// The Card a Topic paper hangs from in the layout's tree: a Member's nearest Card, a Seed's, or a Card's parent
// in the Cards' spanning tree. Null for the root and for Explore Clusters.
function parentKey(item) {
  const id = item.kind === "member" ? item.data.covering_card : item.data.parent;
  return id == null ? null : `card-${id}`;
}

function showPlot(initial) {
  $("map-topic-key").hidden = view.explore;
  const borrowed = view.points.some(item => item.kind === "card" && item.data.in_topic === false);
  $("key-borrowed").hidden = view.explore || !borrowed;
  groupKey();
  $("map-explore-key").hidden = !view.explore;
  $("map-arrange").hidden = !view.explore;
  $("map-split").hidden = false;
  graph.load();
  choose(initial ?? null, false);
}

function choose(item, updateUrl = true) {
  if (!view) return;
  selection = item;
  if (updateUrl) {
    state.card = item?.kind === "card" ? item.data.ref || "" : "";
    state.cluster = item?.kind === "cluster" ? item.data.id : "";
    history.replaceState(null, "", mapUrl(state));
  }
  const prompt = view.explore
    ? (state.cluster ? "This cluster is unavailable." : "Select a cluster")
    : (state.card ? "This map shows the Cards of the current coverage window."
      : view.data.cards.length ? "Select a paper" : "No Cards in this Topic’s coverage window.");
  $("map-selection").textContent = item?.data.title ?? item?.data.label ?? "";
  renderDetail(item, prompt);
  graph.schedule();
}

function detailHead(title, link) {
  const head = el("div", "map-detail-head");
  head.append(el("h2", "", title));
  if (link) head.append(link);
  return head;
}

function pills(...labels) {
  const row = el("div", "map-pills");
  for (const label of labels.filter(Boolean)) row.append(el("span", "map-pill", label));
  return row;
}

function cardOrigin(data) {
  if (data.in_topic !== false) return null;
  const source = data.source ?? (data.path === "explore" ? "Explore" : "another Topic");
  return `Borrowed from ${source}: it covers a Member here`;
}

function interestMetric(value, prior) {
  return metric("interest", {
    value, text: interestText(value, prior), title: prior ? `Interest on 1–5; ${PRIOR_HINT}` : "Interest on 1–5",
  });
}

function qualityMetric(value, label = "Quality percentile") {
  return metric("quality", { label, value, text: qualityText(value), title: QUALITY_HINT });
}

async function renderDetail(item, prompt) {
  const version = ++detailRun;
  const panel = $("map-detail");
  if (!item) {
    panel.replaceChildren(el("p", "map-note", prompt));
    return;
  }
  const data = item.data;
  if (item.kind === "cluster") {
    panel.replaceChildren(detailHead(data.label));
    try {
      const detail = await getData("/api/map/cluster", { id: data.id, venue: state.venue });
      if (version === detailRun) renderCluster(panel, detail);
    } catch {
      if (version === detailRun) panel.append(el("p", "map-note", "Cluster details are unavailable."));
    }
    return;
  }
  if (item.kind === "card") {
    renderCardPanel(panel, item);
    return;
  }
  panel.replaceChildren(detailHead(data.title, external(data.url)));
  panel.append(item.kind === "seed" ? pills("Seed", data.venue)
    : pills(data.venue, data.tier && `${capitalize(data.tier)} Interest tier`,
      data.interest_prior && "Interest prior"));
  if (item.kind === "seed") return;
  const rows = el("div", "map-detail-metrics");
  rows.append(
    interestMetric(data.interest, data.interest_prior),
    metric("coverage", {
      label: "Coverage gain", value: data.gain, text: exact(data.gain),
      title: "How much coverage this paper would add (1 = the most in the Topic)",
      note: el("span", "map-pill map-covered", `Covered ${percent(data.coverage)}`),
    }),
    qualityMetric(data.quality),
  );
  panel.append(rows);
  const footer = el("div", "map-detail-foot");
  const covering = view.points.find(item => item.kind === "card" && item.data.id === data.covering_card);
  if (covering) {
    const { title, date, reader_interest: rating, read } = covering.data;
    const focus = button("map-link map-focus", "Focus Card");
    focus.addEventListener("click", () => {
      choose(covering);
      graph.reveal(covering);
      graph.canvas.focus();
    });
    footer.append(
      el("p", "map-caption",
        `Nearest Card · ${read ? "read" : "unread"} · ${date}${rating == null ? "" : ` ★${rating}`}`),
      el("p", "map-paper-title", title), focus,
    );
  } else footer.append(el("p", "map-note", "No similar Card in the coverage window"));
  panel.append(footer);
}

const token = document.querySelector('meta[name="paperglean-token"]')?.content ?? "";
const RATING_HINTS = {
  interest: ["Not relevant", "Low interest", "Neutral", "Interested", "Must read"],
  quality: ["Weak", "Below average", "Solid / neutral", "Strong", "Exceptional"],
};

// A Card's panel: its facts, and the reader's Interest, Quality and note, saved as on the Cards page. Where the
// reader has not rated, the model's value shows beside the control with its source; showing it saves nothing.
function renderCardPanel(panel, item) {
  const data = item.data;
  const link = el("a", "map-link", "Cards →");
  link.href = `/card?${new URLSearchParams({ date: data.date })}`;
  panel.replaceChildren(detailHead(data.title, link), pills(
    data.read ? "Read Card" : "Unread Card", cardOrigin(data), data.date, `Covers ${plural(data.covers, "Member")}`,
  ));
  const form = el("div", "map-feedback");
  const status = el("p", "save-status");
  status.setAttribute("role", "status");
  const editable = Boolean(data.ref);
  const fields = [
    ["interest", "Interest", "reader_interest",
      `Interest model · ${interestText(data.model_interest, data.model_interest_prior)}`,
      "The Interest model's estimate, 1–5"
        + (data.model_interest_prior ? `; ${PRIOR_HINT}` : "")],
    ["quality", "Quality", "reader_quality", `LLM screening · ${data.screened_quality}`,
      "The LLM screening's rating, 1–5"],
  ];
  for (const [field, label, key, model, explanation] of fields) {
    const group = el("div", "rating map-rating");
    group.setAttribute("role", "group");
    group.setAttribute("aria-label", `Your ${field} rating`);
    const pips = el("div", "pips");
    for (const score of [1, 2, 3, 4, 5]) {
      const control = button("", String(score));
      const pressed = data[key] === score;
      control.setAttribute("aria-pressed", String(pressed));
      control.setAttribute("aria-label", `Your ${field} ${score} (${RATING_HINTS[field][score - 1]})`);
      control.disabled = !editable;
      control.addEventListener("click", () => save({ [field]: pressed ? 0 : score }));
      pips.append(control);
    }
    group.append(el("span", "rating-label", label), pips);
    const source = data[key] == null
      ? attachHelp(el("span", "map-model-value", model), explanation)
      : el("span", "map-model-value yours", "Your rating");
    group.append(source);
    form.append(group);
  }
  const note = el("label", "note");
  const editor = el("textarea");
  editor.rows = 2;
  editor.placeholder = editable ? "Add a note…" : "This Card has no number yet";
  editor.disabled = !editable;
  editor.value = data.note ?? "";
  const saveNote = () => { if (editor.value !== (data.note ?? "")) save({ note: editor.value }); };
  editor.addEventListener("blur", saveNote);
  editor.addEventListener("keydown", event => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      saveNote();
    }
  });
  note.append(el("span", "visually-hidden", "Note"), editor);
  form.append(note, status);
  panel.append(form);

  async function save(changes) {
    status.classList.remove("error");
    status.textContent = "Saving…";
    try {
      const response = await fetch("/api/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-PaperGlean-Token": token },
        body: JSON.stringify({ ref: data.ref, ...changes }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || `Request failed (${response.status})`);
      // The saved feedback, as the Cards page shows it; the map keeps its layout.
      Object.assign(data, {
        reader_interest: result.interest, reader_quality: result.quality, note: result.note, read: Boolean(result.read),
      });
      requests.clear();
      if (selection === item) renderCardPanel(panel, item);
      $("map-detail").querySelector(".save-status").textContent = "Saved";
      graph.schedule();
    } catch (error) {
      status.textContent = error instanceof TypeError
        ? "Could not reach the server. Ask the agent to open the page again." : error.message;
      status.classList.add("error");
    }
  }
}

function renderCluster(panel, data) {
  const meta = pills(plural(data.count, "paper"), data.kind, data.interest_prior && "Interest prior");
  if (data.emerging) meta.append(el("span", "map-pill map-palette-interest", "✦ Emerging"));
  panel.append(meta);
  const { read, unread } = data.cards;
  const metrics = el("div", "map-detail-metrics");
  metrics.append(metric("coverage", {
    label: "Cards", text: `${number.format(read)} read · ${number.format(unread)} unread`, bar: false,
    title: "Recent Cards in this Cluster, from either path",
  }));
  metrics.append(metric("quality", {
    label: "High Quality probability", value: data.quality_probability, title: qualityProbabilityText(data),
    text: data.quality_probability == null ? "—" : percent(data.quality_probability),
  }));
  if (data.count) metrics.append(interestMetric(data.interest, data.interest_prior));
  panel.append(metrics);
  if (data.count) {
    // The top rows' groups, restricted to this Cluster: the same rows, names and meaning.
    const rows = el("div", "map-progress-list");
    rows.append(...progressRows(data.coverage, data, {
      unit: "paper", all: "This Cluster's Explore papers", of: "of each venue", where: ", in this Cluster",
    }));
    panel.append(rows);
  }
  if (data.recent_cards.length) {
    const list = el("ul", "map-card-list");
    for (const card of data.recent_cards) {
      const entry = el("li", card.read ? "read" : "unread");
      entry.append(el("span", "map-caption", `${card.read ? "Read" : "Unread"} · ${card.date}`),
        el("span", "map-paper-title", card.title));
      list.append(entry);
    }
    const footer = el("div", "map-detail-foot");
    footer.append(el("p", "map-caption", "Recent Cards"), list);
    panel.append(footer);
  }
  if (data.representative) {
    const footer = el("div", "map-detail-foot");
    footer.append(el("p", "map-caption", "Representative paper"), el("p", "map-paper-title", data.representative.title));
    const link = external(data.representative.url);
    if (link) footer.append(link);
    panel.append(footer);
  }
}

// The server declutters Topic layouts with these radii and the Topic padding below (map_view.py: CARD_RADIUS,
// MEMBER_RADIUS, SEED_RADIUS, CANVAS_PADDING); change them together.
function radius(item) {
  const { data, kind } = item;
  // A Cluster's area is proportional to its High Quality probability; one without it takes the smallest size.
  if (kind === "cluster") {
    return data.quality_probability == null ? 4 : Math.max(4, 30 * Math.sqrt(data.quality_probability));
  }
  if (kind === "member") return 3.5 + 7.5 * data.quality;
  if (kind === "card") return data.in_topic === false ? 5 : 6;
  return 5;
}

// A Cluster's High Quality probability: the chance that one of its papers is in the top 30% by Quality percentile,
// as the share of its ICLR, ICML and NeurIPS papers that are.
function qualityProbabilityText(data) {
  const papers = plural(data.quality_papers, "ICLR, ICML or NeurIPS paper");
  return data.quality_probability == null
    ? `Not computed: only ${papers} (needs 20)`
    : `Chance that a paper here is in the top 30% by Quality percentile, from its ${papers}`;
}

function tooltipLines(item) {
  const { data, kind } = item;
  if (kind === "cluster") {
    const share = value => value == null ? "—" : percent(value);
    return [data.label, `Interest ${interestText(data.interest, data.interest_prior)}`,
      `High Quality probability ${data.quality_probability == null ? "—" : percent(data.quality_probability)}`,
      `Coverage: All papers ${share(data.coverage.coverage.share)}`
        + ` · High Quality (Top ${percent(data.top_fraction)}) ${share(data.coverage.quality.share)}`
        + ` · High Interest (Top ${percent(data.top_fraction)}) ${share(data.coverage.interest.share)}`,
      `Cards: ${number.format(data.cards.read)} read · ${number.format(data.cards.unread)} unread`,
      `${plural(data.count, "candidate")} · ${data.kind}`];
  }
  const hanging = data.similarity == null ? null : `Similarity ${exact(data.similarity)} to the Card it hangs from`;
  if (kind === "seed") return [data.title, `Seed · ${data.venue}`, hanging].filter(Boolean);
  if (kind === "card") {
    const rating = data.reader_interest == null ? "" : ` · your Interest ${data.reader_interest}`;
    const label = [data.read ? "Read Card" : "Unread Card", cardOrigin(data), data.date].filter(Boolean).join(" · ");
    return [data.title, label,
      `Quality ${data.screened_quality}${rating} · covers ${plural(data.covers, "Member")}`,
      data.parent == null ? "Root of the Card tree: the Card nearest to all others" : hanging];
  }
  const values = `Interest ${interestText(data.interest, data.interest_prior)}`
    + ` · Quality percentile ${qualityText(data.quality)} · Coverage ${percent(data.coverage)}`;
  return [data.title, values, hanging].filter(Boolean);
}

function crossing(first, second) {
  const ax = first.to.x - first.from.x, ay = first.to.y - first.from.y;
  const bx = second.to.x - second.from.x, by = second.to.y - second.from.y;
  const dx = second.from.x - first.from.x, dy = second.from.y - first.from.y;
  const determinant = ax * by - ay * bx;
  if (Math.abs(determinant) < 1e-5) return null;
  const t = (dx * by - dy * bx) / determinant;
  const u = (dx * ay - dy * ax) / determinant;
  return t > .001 && t < .999 && u > .001 && u < .999 ? t : null;
}

function backboneSegments(edge, earlier) {
  const length = Math.hypot(edge.to.x - edge.from.x, edge.to.y - edge.from.y);
  const gap = Math.min(.15, 4 / length);
  const crossings = earlier.map(other => crossing(edge, other)).filter(value => value !== null).sort((a, b) => a - b);
  // Leave a small gap where projection places two semantic links across one another.
  const segments = [];
  let start = 0;
  for (const position of crossings) {
    if (position - gap > start) segments.push([start, position - gap]);
    start = Math.max(start, position + gap);
  }
  if (start < 1) segments.push([start, 1]);
  return segments;
}

function overlapsBox(a, b, padding = 0) {
  return a.x < b.x + b.w + padding && a.x + a.w + padding > b.x
    && a.y < b.y + b.h + padding && a.y + a.h + padding > b.y;
}

function coversPoint(box, point) {
  const dx = point.x - Math.max(box.x, Math.min(point.x, box.x + box.w));
  const dy = point.y - Math.max(box.y, Math.min(point.y, box.y + box.h));
  return dx * dx + dy * dy < (point.clearance + 3) ** 2;
}

function shortName(label) {
  const first = label.split(" / ")[0];
  return first.length > 26 ? `${first.slice(0, 25)}…` : first;
}

// Ease in and out, as the Explore arrangement switches.
function ease(t) {
  return t < .5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
}

class Scatterplot {
  constructor(canvas) {
    this.canvas = canvas;
    this.pen = canvas.getContext("2d");
    this.layout = [];
    this.labels = [];
    this.frame = 0;
    this.zoom = 1;
    this.x = this.y = 0;
    this.drag = null;
    this.hovered = null;
    this.opacity = new Map();
    this.blend = this.blendTarget = 0;
    this.reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
    canvas.addEventListener("wheel", event => {
      event.preventDefault();
      this.magnify(Math.exp(-Math.max(-300, Math.min(300, event.deltaY * (event.deltaMode ? 16 : 1))) * .002),
        ...this.pointer(event));
    }, { passive: false });
    canvas.addEventListener("pointerdown", event => this.start(event));
    canvas.addEventListener("pointermove", event => this.move(event));
    canvas.addEventListener("pointerup", event => this.end(event));
    canvas.addEventListener("pointercancel", () => this.release());
    canvas.addEventListener("lostpointercapture", () => this.release());
    canvas.addEventListener("pointerleave", () => this.hover(null));
    canvas.addEventListener("dblclick", () => this.reset());
    canvas.addEventListener("keydown", event => this.keydown(event));
    new ResizeObserver(() => this.schedule()).observe(canvas);
    new MutationObserver(() => this.schedule()).observe(document.documentElement, { attributes: true });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.schedule());
  }

  // A new view: the computed layout, the tree its lines form, and each line's length in layout units.
  load() {
    const placed = view.points.filter(item => item.position !== null);
    this.home = new Map(placed.map(item => [item.key, item.position]));
    this.parent = new Map();
    const children = new Map();
    for (const item of placed) {
      const parent = parentKey(item);
      if (!parent || !this.home.has(parent)) continue;
      this.parent.set(item.key, parent);
      if (!children.has(parent)) children.set(parent, []);
      children.get(parent).push(item.key);
    }
    // Breadth-first from each root, so every parent is placed before its children.
    this.order = [...this.home.keys()].filter(key => !this.parent.has(key));
    for (let index = 0; index < this.order.length; index++) this.order.push(...children.get(this.order[index]) ?? []);
    this.children = children;
    this.rods = new Map([...this.parent].map(([key, parent]) => {
      const [x, y] = this.home.get(key), [px, py] = this.home.get(parent);
      return [key, Math.hypot(x - px, y - py)];
    }));
    this.restoreLayout(false);
    this.reset();
  }

  restoreLayout(draw = true) {
    this.live = new Map([...this.home].map(([key, [x, y]]) => [key, [x, y]]));
    this.moving = null;
    this.geometry = null;
    $("map-relayout").hidden = true;
    if (draw) this.schedule();
  }

  subtree(key) {
    const keys = [key];
    for (let index = 0; index < keys.length; index++) keys.push(...this.children.get(keys[index]) ?? []);
    return new Set(keys);
  }

  // Put every child back at its line's length from its parent, in the direction it has now.
  projectRods(pinned) {
    for (const [index, key] of this.order.entries()) {
      const parent = this.parent.get(key);
      if (!parent || key === pinned) continue;
      const [px, py] = this.live.get(parent);
      let [dx, dy] = this.live.get(key);
      dx -= px;
      dy -= py;
      let distance = Math.hypot(dx, dy);
      if (distance < 1e-9) [dx, dy, distance] = [Math.cos(index), Math.sin(index), 1];
      const length = this.rods.get(key);
      this.live.set(key, [px + dx / distance * length, py + dy / distance * length]);
    }
  }

  // The moving branch pushes aside only the glyphs it touches, never the dragged node's own ancestors.
  collide(key, geometry) {
    const clearance = new Map(geometry.nodes.map(point => [point.item.key, point.clearance]));
    const ancestors = new Set();
    for (let parent = this.parent.get(key); parent; parent = this.parent.get(parent)) ancestors.add(parent);
    const moving = [...this.moving.keys];
    for (const [other, [ox, oy]] of this.live) {
      if (this.moving.keys.has(other) || ancestors.has(other)) continue;
      for (const mover of moving) {
        const [mx, my] = this.live.get(mover);
        const dx = ox - mx, dy = oy - my, distance = Math.hypot(dx, dy) || 1e-6;
        const gap = ((clearance.get(mover) ?? 5) + (clearance.get(other) ?? 5) + 2) / geometry.fit - distance;
        if (gap <= 0) continue;
        const [x, y] = this.live.get(other);
        this.live.set(other, [x + dx / distance * gap * .5, y + dy / distance * gap * .5]);
      }
    }
  }

  // A dragged node turns around its parent at its line's length; a dragged root moves its whole tree.
  dragNode(key, x, y) {
    const geometry = this.positions();
    const target = [(x - this.x - geometry.width / 2) / geometry.fit + geometry.cx,
      (y - this.y - geometry.height / 2) / geometry.fit + geometry.cy];
    if (this.moving?.key !== key) this.moving = { key, keys: this.subtree(key) };
    const parent = this.parent.get(key);
    if (parent) {
      const [px, py] = this.live.get(parent);
      const dx = target[0] - px, dy = target[1] - py, distance = Math.hypot(dx, dy) || 1;
      const length = this.rods.get(key);
      this.live.set(key, [px + dx / distance * length, py + dy / distance * length]);
    } else {
      const [kx, ky] = this.live.get(key);
      for (const moved of this.moving.keys) {
        const [mx, my] = this.live.get(moved);
        this.live.set(moved, [mx + target[0] - kx, my + target[1] - ky]);
      }
    }
    this.collide(key, geometry);
    this.projectRods(key);
    this.geometry = null;
    $("map-relayout").hidden = false;
    this.schedule();
  }

  reset() {
    this.zoom = 1;
    this.x = this.y = 0;
    this.bounds = null;
    this.geometry = null;
    this.opacity.clear();
    this.hover(null);
    this.schedule();
  }

  schedule() {
    if (!this.frame) this.frame = requestAnimationFrame(now => {
      this.frame = 0;
      this.draw(now);
    });
  }

  magnify(factor, x = this.width / 2, y = this.height / 2) {
    const zoom = Math.min(12, Math.max(.7, this.zoom * factor));
    const ratio = zoom / this.zoom;
    this.x += (ratio - 1) * (this.x + this.width / 2 - x);
    this.y += (ratio - 1) * (this.y + this.height / 2 - y);
    this.zoom = zoom;
    this.hover(null);
    this.schedule();
  }

  hover(item, x, y) {
    this.showTooltip(item, x, y);
    if (item === this.hovered) return;
    this.hovered = item;
    this.canvas.toggleAttribute("data-hit", Boolean(item));
    this.schedule();
  }

  pointer(event) {
    const box = this.canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  // A drag that starts on a Topic paper moves that paper; one that starts on the background pans.
  start(event) {
    if (event.button !== 0 || this.drag) return;
    const [x, y] = this.pointer(event);
    const target = this.hit(x, y);
    const node = !view.explore && target && this.live.has(target.key) ? target : null;
    this.drag = { id: event.pointerId, x, y, originX: this.x, originY: this.y, moved: false, node };
    this.canvas.setPointerCapture(event.pointerId);
  }

  move(event) {
    const [x, y] = this.pointer(event);
    if (!this.drag) {
      this.hover(this.hit(x, y), x, y);
      return;
    }
    if (event.pointerId !== this.drag.id) return;
    const dx = x - this.drag.x, dy = y - this.drag.y;
    if (!this.drag.moved && Math.hypot(dx, dy) < 4) return;
    this.drag.moved = true;
    this.canvas.dataset.dragging = "";
    this.hover(null);
    if (this.drag.node) {
      this.dragNode(this.drag.node.key, x, y);
      return;
    }
    this.x = this.drag.originX + dx;
    this.y = this.drag.originY + dy;
    this.schedule();
  }

  end(event) {
    if (this.drag?.id !== event.pointerId) return;
    if (!this.drag.moved) choose(this.hit(...this.pointer(event)));
    this.release();
  }

  // A dropped node stays where it is; its lines keep their lengths.
  release() {
    this.drag = null;
    this.moving = null;
    delete this.canvas.dataset.dragging;
  }

  hit(x, y) {
    const label = this.labels.find(box => x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h);
    if (label) return label.point.item;
    let target = null, best = Infinity;
    for (const point of this.layout) {
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance <= Math.max(9, point.clearance + 3) && distance <= best) {
        target = point.item;
        best = distance;
      }
    }
    return target;
  }

  reveal(item) {
    const point = this.layout.find(point => point.item === item);
    if (!point) return;
    if (point.x < 20 || point.x > this.width - 20 || point.y < 20 || point.y > this.height - 20) {
      this.x += this.width / 2 - point.x;
      this.y += this.height / 2 - point.y;
      this.schedule();
    }
  }

  keydown(event) {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Home") this.reset();
    else if (event.key === "+" || event.key === "=") this.magnify(1.25);
    else if (event.key === "-") this.magnify(.8);
    else if (event.key === "Escape") choose(null);
    else {
      const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
      if (!direction) return;
      const origin = this.layout.find(point => point.item === selection);
      let best, cost = Infinity;
      for (const candidate of this.layout) {
        if (candidate === origin) continue;
        const dx = candidate.x - (origin?.x ?? this.width / 2), dy = candidate.y - (origin?.y ?? this.height / 2);
        const along = dx * direction[0] + dy * direction[1];
        if (origin && along <= 0) continue;
        const distance = Math.hypot(dx, dy);
        const score = origin ? distance * distance / along : distance;
        if (score < cost) { best = candidate; cost = score; }
      }
      if (best) { choose(best.item); this.reveal(best.item); }
    }
    this.hover(null);
    event.preventDefault();
  }

  showTooltip(item, x, y) {
    const tip = $("map-tooltip");
    if (!item) {
      tip.hidden = true;
      return;
    }
    const [title, ...lines] = tooltipLines(item);
    tip.replaceChildren(el("strong", "", title), ...lines.map(line => el("span", "", line)));
    tip.hidden = false;
    const box = tip.getBoundingClientRect();
    const left = x + 14 + box.width > this.width ? Math.max(4, x - 14 - box.width) : x + 14;
    const top = y + 14 + box.height > this.height ? Math.max(4, y - 14 - box.height) : y + 14;
    tip.style.transform = `translate(${Math.round(left)}px, ${Math.round(top)}px)`;
  }

  // Positions are the projection's, moved and scaled as one: points are never pushed apart, so their distances
  // keep their meaning. Overlaps are for zoom and hover to resolve.
  positions() {
    if (!this.bounds) {
      const points = view.points.filter(item => item.position !== null);
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const item of points) {
        const [x, y] = item.position;
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
      this.bounds = { minX, minY, maxX, maxY, points };
    }
    const { width, height, zoom } = this;
    if (this.geometry?.width === width && this.geometry.height === height && this.geometry.zoom === zoom
      && this.geometry.blend === this.blend && this.geometry.group === memberGroup) {
      return this.geometry;
    }
    if (view.explore) return this.exploreGeometry();
    const { minX, minY, maxX, maxY, points } = this.bounds;
    const plotPadding = view.explore ? .17 : .12;
    const padX = Math.min(160, width * plotPadding), padY = Math.min(100, height * plotPadding);
    const scale = Math.min(
      maxX > minX ? (width - padX) / (maxX - minX) : Infinity,
      maxY > minY ? (height - padY) / (maxY - minY) : Infinity,
    );
    const fit = Number.isFinite(scale) ? scale * zoom : zoom;
    const cx = (maxX + minX) / 2, cy = (maxY + minY) / 2;
    // The fit uses every point, so the map keeps its scale and place when the chosen row hides some of them.
    const nodes = points.filter(shown).map(item => {
      const r = radius(item);
      const clearance = item.kind === "card" ? r * Math.SQRT2 : r;
      // One scale for every point, so each line keeps its true length relative to the others.
      const [px, py] = this.live?.get(item.key) ?? item.position;
      return { item, r, clearance, x: (px - cx) * fit + width / 2, y: (py - cy) * fit + height / 2 };
    });
    const byKey = new Map(nodes.map(point => [point.item.key, point]));
    // Only covered Members have a visible line, to the Card that covers it. An uncovered Member's line is not
    // drawn, but it still holds the Member at its true distance from its nearest Card in the layout.
    const coverage = view.edges.filter(edge => edge.covered).map(edge => ({
      from: byKey.get(`card-${edge.card}`), to: byKey.get(`member-${edge.member}`),
    })).filter(edge => edge.from && edge.to);
    const seeds = view.seedEdges.map(edge => ({
      from: byKey.get(`card-${edge.card}`), to: byKey.get(`seed-${edge.seed}`),
    })).filter(edge => edge.from && edge.to);
    const backbone = [];
    for (const edge of view.cardEdges) {
      const from = byKey.get(`card-${edge.source}`), to = byKey.get(`card-${edge.target}`);
      if (!from || !to) continue;
      const connection = { from, to, weak: edge.similarity < WEAK_BRIDGE };
      connection.segments = backboneSegments(connection, backbone);
      backbone.push(connection);
    }
    this.geometry = { width, height, zoom, group: memberGroup, fit, cx, cy, nodes, coverage, seeds, backbone };
    return this.geometry;
  }

  // Explore: the stress-MDS map, or the principles plot (x High Quality probability, y Interest), blended during the
  // switch.
  exploreGeometry() {
    const { width, height, zoom, blend } = this;
    const { minX, minY, maxX, maxY, points } = this.bounds;
    const padX = Math.min(160, width * .17), padY = Math.min(100, height * .17);
    const scale = Math.min(
      maxX > minX ? (width - padX) / (maxX - minX) : Infinity,
      maxY > minY ? (height - padY) / (maxY - minY) : Infinity,
    );
    const fit = (Number.isFinite(scale) ? scale : 1) * zoom;
    const cx = (maxX + minX) / 2, cy = (maxY + minY) / 2;
    const axes = this.principlesAxes(points);
    const nodes = points.map(item => {
      const r = radius(item);
      const mapX = (item.position[0] - cx) * fit + width / 2, mapY = (item.position[1] - cy) * fit + height / 2;
      const [plotX, plotY] = axes.place(item.data);
      const t = ease(blend);
      return { item, r, clearance: r + 4, x: mapX + (plotX - mapX) * t, y: mapY + (plotY - mapY) * t };
    });
    this.geometry = {
      width, height, zoom, blend, group: memberGroup, fit, cx, cy, nodes, axes, coverage: [], seeds: [], backbone: [],
    };
    return this.geometry;
  }

  // The principles frame on the canvas, zoomed about its centre like the map.
  principlesAxes(points) {
    const { width, height, zoom } = this;
    const frame = { left: 62, right: width - 34, top: 30, bottom: height - 52 };
    const scores = points.map(item => 1 + 4 * (item.data.interest ?? 0));
    const low = Math.floor(Math.min(...scores) * 2) / 2;
    const high = Math.max(low + .5, Math.ceil(Math.max(...scores) * 2) / 2);
    const zoomed = (x, y) => [(x - width / 2) * zoom + width / 2, (y - height / 2) * zoom + height / 2];
    const at = (share, score) => zoomed(
      frame.left + Math.min(Math.max(share, 0), QUALITY_AXIS) / QUALITY_AXIS * (frame.right - frame.left),
      frame.bottom - (score - low) / (high - low) * (frame.bottom - frame.top),
    );
    return { frame, low, high, at, place: data => at(data.quality_probability ?? 0, 1 + 4 * (data.interest ?? 0)) };
  }

  drawAxes(axes, palette, opacity) {
    const pen = this.pen;
    const { low, high, at } = axes;
    pen.save();
    pen.globalAlpha = opacity;
    pen.strokeStyle = palette["border-strong"];
    pen.fillStyle = palette.muted;
    pen.lineWidth = 1;
    pen.font = "10.5px system-ui";
    for (let share = 0; share <= QUALITY_AXIS + 1e-9; share += .1) {
      const [x, top] = at(share, high), [, bottom] = at(share, low);
      pen.globalAlpha = opacity * .5;
      pen.beginPath(); pen.moveTo(x, top); pen.lineTo(x, bottom); pen.stroke();
      pen.globalAlpha = opacity;
      pen.textAlign = "center"; pen.textBaseline = "top";
      pen.fillText(percent(share), x, bottom + 6);
    }
    for (let score = low; score <= high + 1e-9; score += .5) {
      const [left, y] = at(0, score), [right] = at(QUALITY_AXIS, score);
      pen.globalAlpha = opacity * .5;
      pen.beginPath(); pen.moveTo(left, y); pen.lineTo(right, y); pen.stroke();
      pen.globalAlpha = opacity;
      pen.textAlign = "right"; pen.textBaseline = "middle";
      pen.fillText(score.toFixed(1), left - 8, y);
    }
    const [left, bottom] = at(0, low), [right, top] = at(QUALITY_AXIS, high);
    pen.fillStyle = palette.text;
    pen.font = "600 11.5px system-ui";
    pen.textAlign = "center"; pen.textBaseline = "top";
    pen.fillText("High Quality probability (top 30% by Quality percentile) →", (left + right) / 2, bottom + 22);
    pen.translate(left - 40, (top + bottom) / 2);
    pen.rotate(-Math.PI / 2);
    pen.textBaseline = "bottom";
    pen.fillText("Interest (1–5) →", 0, 0);
    pen.restore();
  }

  // Switch the Explore arrangement with an eased transition of about 800 ms.
  arrange(next) {
    const target = next === "principles" ? 1 : 0;
    const from = this.blend, start = performance.now();
    this.blendTarget = target;
    const step = now => {
      if (this.blendTarget !== target) return;
      const t = this.reducedMotion.matches ? 1 : Math.min(1, (now - start) / 800);
      this.blend = from + (target - from) * t;
      this.schedule();
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  alpha(key, target) {
    const previous = this.opacity.get(key) ?? target;
    const value = Math.abs(target - previous) < .01 ? target : previous + (target - previous) * this.fade;
    this.opacity.set(key, value);
    if (value !== target) this.schedule();
    return value;
  }

  draw(now) {
    if (!view || $("map-split").hidden || !this.pen) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    this.width = width;
    this.height = height;
    const elapsed = Math.min(33, Math.max(16, now - (this.lastDraw ?? now)));
    this.fade = this.reducedMotion.matches ? 1 : 1 - Math.exp(-elapsed / 65);
    this.lastDraw = now;
    const ratio = window.devicePixelRatio || 1;
    const pixels = [Math.round(width * ratio), Math.round(height * ratio)];
    if (this.canvas.width !== pixels[0]) this.canvas.width = pixels[0];
    if (this.canvas.height !== pixels[1]) this.canvas.height = pixels[1];
    const pen = this.pen;
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);
    const style = getComputedStyle(this.canvas);
    // Map colours come from map.css, per theme, so the canvas follows the Cards page palette.
    const palette = Object.fromEntries(MAP_COLORS.map(key => [key, style.getPropertyValue(`--map-${key}`).trim()]));
    for (const key of ["surface", "text", "text-2", "muted", "faint", "border-strong"]) {
      palette[key] = style.getPropertyValue(`--${key}`).trim();
    }
    const { nodes, coverage, seeds, backbone, axes } = this.positions();
    this.layout = nodes.map(point => ({ ...point, x: point.x + this.x, y: point.y + this.y }));
    this.labels = [];
    const focus = [this.hovered, selection].find(item => item?.kind === "card" || item?.kind === "member");
    const neighbors = new Set(focus ? [focus] : []);
    pen.save();
    pen.translate(this.x, this.y);
    if (axes && this.blend > 0) this.drawAxes(axes, palette, ease(this.blend));
    // Lines are straight, so each one's drawn length is its true distance at the map's one scale.
    // A covered Member's line to the Card that covers it.
    for (const edge of coverage) {
      const { from, to } = edge;
      const strong = this.connected(edge, focus, neighbors);
      const opacity = focus ? (strong ? .95 : .03) : .75;
      pen.globalAlpha = this.alpha(`coverage-${from.item.key}-${to.item.key}`, opacity);
      pen.strokeStyle = palette.coverage;
      pen.lineWidth = 2.2;
      pen.beginPath();
      pen.moveTo(from.x, from.y);
      pen.lineTo(to.x, to.y);
      pen.stroke();
    }
    for (const edge of seeds) {
      const { from, to } = edge;
      pen.globalAlpha = this.alpha(`seed-${from.item.key}-${to.item.key}`, focus ? .12 : .35);
      pen.strokeStyle = palette.seed;
      pen.lineWidth = .9;
      pen.save();
      pen.setLineDash([3, 3]);
      pen.beginPath();
      pen.moveTo(from.x, from.y);
      pen.lineTo(to.x, to.y);
      pen.stroke();
      pen.restore();
    }
    // The Cards' minimum spanning tree over their cosine distances.
    for (const edge of backbone) {
      const { from, to, segments, weak } = edge;
      const strong = this.connected(edge, focus, neighbors);
      const opacity = focus && !strong ? .35 : weak ? .5 : .95;
      pen.globalAlpha = this.alpha(`backbone-${from.item.key}-${to.item.key}`, opacity);
      pen.strokeStyle = palette.line;
      pen.lineWidth = 1.8;
      pen.lineCap = "round";
      pen.beginPath();
      for (const [start, end] of segments) {
        pen.moveTo(from.x + (to.x - from.x) * start, from.y + (to.y - from.y) * start);
        pen.lineTo(from.x + (to.x - from.x) * end, from.y + (to.y - from.y) * end);
      }
      pen.stroke();
    }
    const order = { cluster: 0, member: 0, seed: 1, card: 2 };
    // Larger Clusters first, so smaller ones stay visible on top of them.
    for (const point of [...nodes].sort((a, b) => order[a.item.kind] - order[b.item.kind] || b.r - a.r)) {
      const { item } = point;
      const dimCluster = item.kind === "cluster" && item.data.count === 0;
      const opacity = dimCluster ? (item === selection ? .56 : .25)
        : focus && !neighbors.has(item) && item !== selection ? .40 : 1;
      pen.globalAlpha = this.alpha(item.key, opacity);
      this.drawPoint(point, palette);
    }
    pen.restore();
    if (view.explore && (this.blend === 0 || this.blend === 1)) this.drawLabels(palette);
  }

  connected(edge, focus, neighbors) {
    if (edge.from.item !== focus && edge.to.item !== focus) return false;
    neighbors.add(edge.from.item);
    neighbors.add(edge.to.item);
    return true;
  }

  // A pie filled to Interest inside the circle, or a hollow dashed circle while Interest is only its prior.
  drawDial(x, y, r, interest, prior, colors) {
    const pen = this.pen;
    pen.beginPath();
    pen.arc(x, y, r, 0, circle);
    if (prior || interest == null) {
      pen.fillStyle = colors.surface;
      pen.fill();
      pen.save();
      pen.setLineDash([2.5, 2.5]);
      pen.strokeStyle = colors.muted;
      pen.lineWidth = 1.2;
      pen.stroke();
      pen.restore();
      return;
    }
    pen.fillStyle = colors.surface;
    pen.fill();
    pen.strokeStyle = colors.interest;
    pen.lineWidth = 1.2;
    pen.stroke();
    if (interest > 0) {
      pen.beginPath();
      pen.moveTo(x, y);
      pen.arc(x, y, Math.max(.5, r - .6), dialStart, dialStart + circle * Math.min(1, interest));
      pen.closePath();
      pen.fillStyle = colors.interest;
      pen.fill();
    }
  }

  drawCardShape(x, y, r, read, colors) {
    const pen = this.pen;
    pen.beginPath();
    pen.roundRect(x - r, y - r, 2 * r, 2 * r, Math.min(3, r / 2));
    pen.save();
    pen.fillStyle = colors[read ? "card-read" : "card-unread"];
    pen.fill();
    pen.restore();
    pen.strokeStyle = colors.surface;
    pen.lineWidth = 1.2;
    pen.stroke();
  }

  drawPoint(point, colors) {
    const { item, x, y, r } = point;
    const { data, kind } = item;
    const pen = this.pen;
    if (kind === "card") {
      this.drawCardShape(x, y, r, data.read, colors);
      // A Card in the chosen row's group (High Quality or High Interest): a solid frame in that row's colour.
      const group = filteredGroup();
      const framed = Boolean(group && data[GROUP_FLAGS[group]]);
      if (framed) {
        pen.save();
        pen.strokeStyle = colors[RING_COLORS[group]];
        pen.lineWidth = 2.2;
        pen.beginPath();
        pen.roundRect(x - r - 2.6, y - r - 2.6, 2 * r + 5.2, 2 * r + 5.2, 3);
        pen.stroke();
        pen.restore();
      }
      // A Card borrowed from another Topic or Explore, drawn because it covers a Member here: a dashed frame, outside
      // the group frame when it has both.
      if (data.in_topic === false) {
        const gap = framed ? 5.5 : 2.5;
        pen.save();
        pen.setLineDash([2.5, 2]);
        pen.strokeStyle = colors.coverage;
        pen.lineWidth = 1.2;
        pen.beginPath();
        pen.roundRect(x - r - gap, y - r - gap, 2 * (r + gap), 2 * (r + gap), 3);
        pen.stroke();
        pen.restore();
      }
      if (data.reader_interest != null && r >= 6) {
        pen.fillStyle = data.read ? colors.surface : colors.text;
        pen.textAlign = "center";
        pen.textBaseline = "middle";
        pen.font = "600 9px system-ui";
        pen.fillText(data.reader_interest, x, y + .25);
      }
    } else if (kind === "seed") {
      pen.beginPath();
      pen.moveTo(x, y - r); pen.lineTo(x + r, y); pen.lineTo(x, y + r); pen.lineTo(x - r, y);
      pen.closePath();
      pen.fillStyle = colors.surface;
      pen.fill();
      pen.strokeStyle = colors.seed;
      pen.lineWidth = 1.5;
      pen.stroke();
    } else {
      this.drawDial(x, y, r, data.interest, data.interest_prior, colors);
      if (kind === "cluster") {
        this.drawCoverageArc(x, y, r, data.coverage[arcMode].share, colors[RING_COLORS[arcMode]]);
      }
    }
    // A Member in the chosen row's group: a solid round frame in that row's colour, as its Cards wear a square one.
    const group = kind === "member" ? filteredGroup() : null;
    const ringed = Boolean(group && data[GROUP_FLAGS[group]]);
    if (ringed) {
      pen.save();
      pen.strokeStyle = colors[RING_COLORS[group]];
      pen.lineWidth = 2.2;
      pen.beginPath();
      pen.arc(x, y, r + 2.6, 0, circle);
      pen.stroke();
      pen.restore();
    }
    if (item === selection) {
      pen.beginPath();
      pen.arc(x, y, r + (kind === "card" ? 5 : ringed ? 5.5 : 4), 0, circle);
      pen.lineWidth = 1.3;
      pen.strokeStyle = colors.text;
      pen.stroke();
    }
  }

  // The covered share the selected top row counts, as a ring in that row's colour, from twelve o'clock.
  drawCoverageArc(x, y, r, share, color) {
    if (!share) return;
    const pen = this.pen;
    pen.beginPath();
    pen.arc(x, y, r + 2.8, dialStart, dialStart + circle * Math.min(1, share));
    pen.lineWidth = 2.4;
    pen.lineCap = "round";
    pen.strokeStyle = color;
    pen.stroke();
  }

  // Explore labels name Clusters with Interest evidence and the highest High Quality probabilities. A label avoids
  // other labels
  // and pie glyphs; hollow glyphs may sit under it.
  drawLabels(colors) {
    const { width, height, pen } = this;
    const font = "500 11px system-ui";
    const controls = { x: width - 52, y: 0, w: 52, h: 52 };
    const solid = this.layout.filter(point => !point.item.data.interest_prior);
    const free = (box, own) => box.x > 2 && box.y > 2 && box.x + box.w < width - 2 && box.y + box.h < height - 2
      && !overlapsBox(box, controls, 2) && !this.labels.some(label => overlapsBox(box, label, 2))
      && !solid.some(point => point !== own && coversPoint(box, point));
    pen.font = font;
    const chances = this.layout.map(point => point.item.data.quality_probability ?? 0).sort((a, b) => b - a);
    const highQuality = chances[Math.min(chances.length, LABELED_QUALITY) - 1] ?? 1;
    const named = this.layout
      .filter(point => point.item === selection || !point.item.data.interest_prior
        || (point.item.data.quality_probability ?? 0) >= highQuality)
      .sort((a, b) => Number(b.item === selection) - Number(a.item === selection)
        || b.item.data.interest - a.item.data.interest || a.item.data.id - b.item.data.id);
    for (const point of named) {
      const text = shortName(point.item.data.label);
      const w = Math.ceil(pen.measureText(text).width) + 2, h = 14, gap = point.r + 5;
      const { x, y } = point;
      const spots = [[x + gap, y - h / 2], [x - gap - w, y - h / 2], [x - w / 2, y - gap - h], [x - w / 2, y + gap]];
      for (const [left, top] of spots) {
        const box = { x: left, y: top, w, h, point, text };
        if (free(box, point)) {
          this.labels.push(box);
          break;
        }
      }
    }
    pen.textAlign = "left";
    pen.textBaseline = "middle";
    pen.lineJoin = "round";
    pen.lineWidth = 3;
    for (const { x, y, h, text } of this.labels) {
      // A halo in the surface colour keeps the text legible over lines and hollow glyphs.
      pen.strokeStyle = colors.surface;
      pen.strokeText(text, x + 1, y + h / 2);
      pen.fillStyle = colors["text-2"] || colors.muted;
      pen.fillText(text, x + 1, y + h / 2);
    }
  }
}

// Static explanations: the legends' "?" open on click as well; the plot's buttons act on click, so theirs open on
// hover and focus.
for (const node of document.querySelectorAll(".map-key-help")) attachHelp(node, node.dataset.help);
for (const node of document.querySelectorAll(".map-canvas [title]")) {
  attachHelp(node, node.title, { clickOpens: false });
}
const graph = new Scatterplot($("research-map"));
$("map-path").addEventListener("click", event => {
  const path = event.target.closest("button")?.dataset.path;
  if (path && path !== state.path) setScope({ path });
});
$("map-reset").addEventListener("click", () => graph.reset());
$("map-relayout").addEventListener("click", () => graph.restoreLayout());
$("map-arrange").addEventListener("click", event => {
  const next = event.target.closest("button")?.dataset.arrange;
  if (!next || next === arrangement) return;
  arrangement = next;
  for (const control of $("map-arrange").querySelectorAll("button")) {
    control.setAttribute("aria-pressed", String(control.dataset.arrange === arrangement));
  }
  graph.arrange(arrangement);
});
$("map-refresh").addEventListener("click", () => {
  requests.clear();
  load();
});
window.addEventListener("popstate", () => {
  state = scopeParams();
  load();
});
document.addEventListener("keydown", event => {
  if (event.key.toLowerCase() === "t" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.repeat) cycleTheme();
});
load();
