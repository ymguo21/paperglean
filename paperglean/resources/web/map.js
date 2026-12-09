"use strict";

const $ = id => document.getElementById(id);
const attributes = ["coverage", "quality", "interest"];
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
const QUALITY_HINT = "Quality percentile: the paper’s estimated percentile among accepted ICLR, ICML and NeurIPS "
  + "papers (ML conference calibration)";
// Backbone links between Cards less similar than this are drawn fainter; they still hold the layout together.
const WEAK_BRIDGE = .35;
const PRIOR_HINT = "prior: less than one Card’s worth of your feedback is near it, so Interest is the prior";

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

function metric(attribute, { label = names[attribute], scope, value, text, note, glyph, title, footnote, bar = true }) {
  const row = el("div", `map-metric ${attribute}`);
  if (title) row.title = title;
  const head = el("div", "map-metric-head");
  const name = el("span", "map-metric-name", label);
  if (glyph) name.append($(`glyph-${glyph}`).content.cloneNode(true));
  head.append(name);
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
  if (footnote) row.append(el("p", "map-metric-note", footnote));
  return row;
}

// Three covered shares: of all papers, of the top by Quality percentile, and of the top by Interest (or the
// engagement rate on rated Cards while the path does not rank by Interest).
function progressRows(progress, meta, { glyphs = false, unit = "Member", brief = false } = {}) {
  const top = `Top ${percent(meta.top_fraction)}`;
  const counted = ({ covered, count }) => `${number.format(Math.round(covered * 10) / 10)} of ${plural(count, unit)}`
    + " covered: a Card in the coverage window reaches the similarity cap for them";
  return attributes.map(attribute => {
    const glyph = !glyphs ? null : attribute !== "coverage" ? attribute : state.path === "explore" ? "card" : "line";
    const item = progress[attribute];
    if (attribute === "coverage") {
      return metric(attribute, { scope: `All ${unit}s`, value: item.share, glyph, title: counted(item) });
    }
    if (attribute === "quality") {
      return metric(attribute, {
        scope: `${top} by Quality percentile`, value: item.share, glyph,
        title: `${counted(item)}. Papers tied at the cut count in part. ${QUALITY_HINT}.`,
      });
    }
    if (item.ranked) {
      return metric(attribute, { scope: `${top} by Interest`, value: item.share, glyph, title: counted(item) });
    }
    return metric(attribute, {
      scope: "Engaged / rated Cards", value: item.share, glyph,
      text: item.rated ? `${number.format(item.engaged)} / ${number.format(item.rated)}` : "—",
      title: "Cards rated 4–5 or marked for deep reading, out of Cards with feedback the Interest model counts. "
        + `Interest ranking is off. ${item.reason ?? ""}`.trim(),
      footnote: brief ? "Interest ranking is off." : `Interest ranking is off. ${item.reason ?? ""}`.trim(),
    });
  });
}

function scopeParams() {
  const query = new URLSearchParams(location.search);
  const path = query.get("path") === "explore" ? "explore" : "interest";
  return {
    path, topic: query.get("topic") || "", venue: query.get("venue") || "",
    card: query.get("card") || "", cluster: query.get("cluster") || "",
  };
}

let state = scopeParams();
let view;
let selection;
let run = 0;
let detailRun = 0;
const requests = new Map();

function mapUrl(scope) {
  const query = new URLSearchParams({ path: scope.path });
  const keys = scope.path === "interest" ? ["topic", "card"] : ["venue", "cluster"];
  for (const key of keys) if (scope[key]) query.set(key, scope[key]);
  return `/map?${query}`;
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
    $("map-progress").replaceChildren(...progressRows(data.progress, meta, {
      glyphs: true, unit: explore ? "paper" : "Member",
    }));
    $("map-progress").hidden = false;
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

function renderTopics(meta) {
  if (!meta.topics.length) return status("No active Topics.");
  $("map-topics").replaceChildren(...meta.topics.map(topic => {
    const target = { topic: topic.id, card: "" };
    const link = el("a", "map-topic");
    link.href = mapUrl({ ...state, ...target });
    const head = el("span", "map-topic-head");
    head.append(el("span", "map-topic-name", topic.name), el("span", "map-topic-count", plural(topic.count, "Member")));
    link.append(head, ...progressRows(topic.progress, meta, { brief: true }));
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
  $("map-explore-key").hidden = !view.explore;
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
  return data.path === "explore" ? "Explore Card" : "Card from another Topic";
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
    const link = el("a", "map-link", "Cards →");
    link.href = `/?${new URLSearchParams({ date: data.date })}`;
    panel.replaceChildren(detailHead(data.title, link), pills(
      data.read ? "Read Card" : "Unread Card", cardOrigin(data), data.date, `Covers ${plural(data.covers, "Member")}`,
    ));
    const rows = el("div", "map-detail-metrics");
    for (const [attribute, label, value] of [
      ["interest", "Your Interest", data.reader_interest], ["quality", "Quality", data.screened_quality],
    ]) {
      if (value != null) rows.append(metric(attribute, { label, value: value / 5, text: `${value} / 5` }));
    }
    if (rows.childElementCount) panel.append(rows);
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
      title: "How much of the Topic this paper would cover that the Cards of the coverage window do not, "
        + "against the largest gain in the Topic",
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

function renderCluster(panel, data) {
  const meta = pills(plural(data.count, "paper"), data.kind, data.interest_prior && "Interest prior");
  if (data.emerging) meta.append(el("span", "map-pill map-palette-interest", "✦ Emerging"));
  panel.append(meta);
  const { read, unread } = data.cards;
  const metrics = el("div", "map-detail-metrics");
  metrics.append(metric("coverage", {
    label: "Cards", text: `${number.format(read)} read · ${number.format(unread)} unread`, bar: false,
    title: "Cards in this Cluster within the coverage window, from either path",
  }));
  if (data.count) {
    metrics.append(
      interestMetric(data.interest, data.interest_prior),
      qualityMetric(data.quality, "Quality percentile, mean"),
      metric("coverage", {
        label: "Covered", value: data.covered.share,
        title: `${number.format(data.covered.covered)} of ${plural(data.covered.count, "paper")} covered`,
      }),
      metric("coverage", { label: "Coverage gain, mean", value: data.gain, text: exact(data.gain) }),
    );
  }
  panel.append(metrics);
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
  if (kind === "cluster") return 7 + 12 * (data.quality ?? .5);
  if (kind === "member") return 3.5 + 7.5 * data.quality;
  if (kind === "card") return data.in_topic === false ? 5 : 6;
  return 5;
}

function tooltipLines(item) {
  const { data, kind } = item;
  if (kind === "cluster") {
    return [data.label, `${plural(data.count, "paper")} · ${data.kind}`,
      `Interest ${interestText(data.interest, data.interest_prior)} · Quality percentile ${qualityText(data.quality)}`,
      `Cards: ${number.format(data.cards.read)} read · ${number.format(data.cards.unread)} unread`];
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

function shortenLabel(pen, label, width) {
  if (pen.measureText(label).width <= width) return label;
  const characters = Array.from(label);
  while (characters.length > 1 && pen.measureText(`${characters.join("").trimEnd()}…`).width > width) characters.pop();
  return `${characters.join("").trimEnd()}…`;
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
    if (this.geometry?.width === width && this.geometry.height === height && this.geometry.zoom === zoom) {
      return this.geometry;
    }
    const { minX, minY, maxX, maxY, points } = this.bounds;
    const plotPadding = view.explore ? .17 : .12;
    const padX = Math.min(160, width * plotPadding), padY = Math.min(100, height * plotPadding);
    const scale = Math.min(
      maxX > minX ? (width - padX) / (maxX - minX) : Infinity,
      maxY > minY ? (height - padY) / (maxY - minY) : Infinity,
    );
    const fit = Number.isFinite(scale) ? scale * zoom : zoom;
    // Give dense Cluster maps room for labels while retaining relative Quality sizes.
    const areaPerPoint = width * height / Math.max(1, points.length);
    const clusterScale = Math.max(.60, Math.min(1, Math.sqrt(areaPerPoint / 4200)));
    const cx = (maxX + minX) / 2, cy = (maxY + minY) / 2;
    const nodes = points.map(item => {
      const cluster = item.kind === "cluster";
      const r = radius(item) * (cluster ? clusterScale : 1);
      const clearance = item.kind === "card" ? r * Math.SQRT2 : r;
      // One scale for every point, so each line keeps its true length relative to the others.
      const [px, py] = this.live?.get(item.key) ?? item.position;
      return { item, r, clearance, x: (px - cx) * fit + width / 2, y: (py - cy) * fit + height / 2 };
    });
    const byKey = new Map(nodes.map(point => [point.item.key, point]));
    const coverage = view.edges.map(edge => ({
      from: byKey.get(`card-${edge.card}`), to: byKey.get(`member-${edge.member}`), amount: edge.coverage,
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
    this.geometry = { width, height, zoom, fit, cx, cy, nodes, coverage, seeds, backbone };
    return this.geometry;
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
    const palette = Object.fromEntries(attributes.map(key => [key, style.getPropertyValue(`--map-${key}`).trim()]));
    for (const key of ["surface", "text", "muted", "faint", "border-strong"]) {
      palette[key] = style.getPropertyValue(`--${key}`).trim();
    }
    const { nodes, coverage, seeds, backbone } = this.positions();
    this.layout = nodes.map(point => ({ ...point, x: point.x + this.x, y: point.y + this.y }));
    this.labels = [];
    const focus = [this.hovered, selection].find(item => item?.kind === "card" || item?.kind === "member");
    const neighbors = new Set(focus ? [focus] : []);
    pen.save();
    pen.translate(this.x, this.y);
    // Lines are straight, so each one's drawn length is its true distance at the map's one scale.
    // Each Member's line to its nearest Card: opacity and width grow with its coverage, min(1, similarity / tau).
    for (const edge of coverage) {
      const { from, to, amount } = edge;
      const strong = this.connected(edge, focus, neighbors);
      const opacity = focus ? (strong ? .3 + .65 * amount : .03) : .05 + .7 * amount * amount;
      pen.globalAlpha = this.alpha(`coverage-${from.item.key}-${to.item.key}`, opacity);
      pen.strokeStyle = palette.coverage;
      pen.lineWidth = .5 + 1.7 * amount;
      pen.beginPath();
      pen.moveTo(from.x, from.y);
      pen.lineTo(to.x, to.y);
      pen.stroke();
    }
    for (const edge of seeds) {
      const { from, to } = edge;
      pen.globalAlpha = this.alpha(`seed-${from.item.key}-${to.item.key}`, focus ? .12 : .35);
      pen.strokeStyle = palette.quality;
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
      const opacity = focus && !strong ? .25 : weak ? .3 : .62;
      pen.globalAlpha = this.alpha(`backbone-${from.item.key}-${to.item.key}`, opacity);
      pen.strokeStyle = palette.text;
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
    for (const point of [...nodes].sort((a, b) => order[a.item.kind] - order[b.item.kind])) {
      const { item } = point;
      const dimCluster = item.kind === "cluster" && item.data.count === 0;
      const opacity = dimCluster ? (item === selection ? .56 : .25)
        : focus && !neighbors.has(item) && item !== selection ? .40 : 1;
      pen.globalAlpha = this.alpha(item.key, opacity);
      this.drawPoint(point, palette);
    }
    pen.restore();
    if (view.explore) this.drawLabels(palette);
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
    if (!read) pen.globalAlpha *= .45;
    pen.fillStyle = read ? colors.text : colors.muted;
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
      pen.strokeStyle = colors.quality;
      pen.lineWidth = 1.5;
      pen.stroke();
    } else {
      this.drawDial(x, y, r, data.interest, data.interest_prior, colors);
      if (kind === "cluster") this.drawCardCounts(x, y, r, data.cards, colors);
    }
    if (item === selection) {
      pen.beginPath();
      pen.arc(x, y, r + (kind === "card" ? 5 : 4), 0, circle);
      pen.lineWidth = 1.3;
      pen.strokeStyle = colors.text;
      pen.stroke();
    }
  }

  // A Cluster's Cards in the coverage window: a dark square counts the read ones, a light square the unread ones.
  drawCardCounts(x, y, r, cards, colors) {
    const pen = this.pen;
    const size = 11;
    let left = x + r * .62;
    const top = y - r * .62 - size;
    for (const [read, count] of [[true, cards.read], [false, cards.unread]]) {
      if (!count) continue;
      const box = Math.max(size, 5 + 6 * String(count).length);
      const half = box / 2;
      this.drawCardShape(left + half, top + size / 2, half, read, colors);
      pen.fillStyle = read ? colors.surface : colors.text;
      pen.textAlign = "center";
      pen.textBaseline = "middle";
      pen.font = "650 8.5px system-ui";
      pen.fillText(count, left + half, top + size / 2 + .25);
      left += box + 2;
    }
  }

  labelPosition(point, important, controls) {
    const { width, height, pen } = this;
    const { x, y, clearance, item } = point;
    const font = `${important ? 650 : 500} 12px system-ui`;
    pen.font = font;
    const longest = Math.min(162, width * .43);
    const widths = important ? [longest, 116, 92, 68] : [longest, 106];
    const measured = new Map();
    for (const limit of widths) {
      const text = shortenLabel(pen, item.data.label, Math.min(longest, limit));
      measured.set(text, Math.ceil(pen.measureText(text).width) + 14);
    }
    const gap = clearance + 7, h = 22;
    const offsets = important ? [0, 11, 24, 40, 59, 76] : [0, 10, 20];
    for (const offset of offsets) {
      const distance = gap + offset;
      for (const [text, w] of measured) {
        const options = [
          [x + distance, y - h / 2], [x - distance - w, y - h / 2],
          [x - w / 2, y + distance], [x - w / 2, y - distance - h],
          [x + distance * .67, y + distance * .73], [x - distance * .67 - w, y + distance * .73],
          [x + distance * .67, y - distance * .73 - h], [x - distance * .67 - w, y - distance * .73 - h],
        ];
        for (const [left, top] of options) {
          if (left < 8 || top < 8 || left + w > width - 8 || top + h > height - 8) continue;
          const box = { x: left, y: top, w, h, point, text, font };
          if (overlapsBox(box, controls, 4) || this.labels.some(label => overlapsBox(box, label, 8))) continue;
          if (this.layout.some(node => coversPoint(box, node))) continue;
          return box;
        }
      }
    }
    return null;
  }

  drawLabelLeader(box, colors) {
    const { point } = box;
    const x = Math.max(box.x, Math.min(point.x, box.x + box.w));
    const y = Math.max(box.y, Math.min(point.y, box.y + box.h));
    const dx = x - point.x, dy = y - point.y, length = Math.hypot(dx, dy);
    if (length < point.clearance + 18) return;
    const pen = this.pen;
    const start = (point.clearance + 3) / length;
    pen.globalAlpha = .28;
    pen.strokeStyle = point.item.data.emerging ? colors.interest : colors.muted;
    pen.lineWidth = .8;
    pen.beginPath();
    pen.moveTo(point.x + dx * start, point.y + dy * start);
    pen.lineTo(x, y);
    pen.stroke();
    pen.globalAlpha = 1;
  }

  drawLabels(colors) {
    const { width, height, zoom } = this;
    const visible = this.layout.filter(point => point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height);
    const priority = point => point.item === selection ? 2 : Number(point.item.data.emerging);
    const cards = data => data.cards.read + data.cards.unread;
    visible.sort((a, b) => priority(b) - priority(a) || cards(b.item.data) - cards(a.item.data)
      || b.item.data.count - a.item.data.count || a.item.data.id - b.item.data.id);
    const budget = Math.max(5, Math.floor(width * height / 14500 * Math.min(2, Math.sqrt(zoom))));
    const controls = { x: width - 52, y: 0, w: 52, h: 52 };
    for (const point of visible) {
      const important = priority(point) > 0;
      if (!important && (!point.item.data.count || this.labels.length >= budget)) continue;
      const box = this.labelPosition(point, important, controls);
      if (box) this.labels.push(box);
    }
    for (const box of this.labels) this.drawLabelLeader(box, colors);
    const pen = this.pen;
    for (const box of this.labels) {
      const { w, h, point, text, font } = box;
      const { item } = point;
      const { count, emerging } = item.data;
      pen.globalAlpha = count || item === selection ? 1 : .55;
      pen.beginPath();
      pen.roundRect(box.x, box.y, w, h, 5);
      pen.fillStyle = colors.surface;
      pen.fill();
      if (emerging) {
        pen.save();
        pen.globalAlpha *= .10;
        pen.fillStyle = colors.interest;
        pen.fill();
        pen.restore();
        pen.strokeStyle = colors.interest;
        pen.lineWidth = 1;
        pen.stroke();
      }
      pen.fillStyle = emerging ? colors.interest : colors.text;
      pen.font = font;
      pen.textAlign = "left";
      pen.textBaseline = "middle";
      pen.fillText(text, box.x + 7, box.y + h / 2);
    }
    pen.globalAlpha = 1;
  }
}

const graph = new Scatterplot($("research-map"));
$("map-path").addEventListener("click", event => {
  const path = event.target.closest("button")?.dataset.path;
  if (path && path !== state.path) setScope({ path });
});
$("map-reset").addEventListener("click", () => graph.reset());
$("map-relayout").addEventListener("click", () => graph.restoreLayout());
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
