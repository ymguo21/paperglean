"use strict";

const $ = id => document.getElementById(id);
const attributes = ["interest", "coverage", "quality"];
const names = { interest: "Interest", coverage: "Coverage", quality: "Quality" };
const circle = 2 * Math.PI;
const dialStart = -Math.PI / 2;
const percent = value => `${Math.round(value * 100)}%`;
const number = new Intl.NumberFormat("en");
const exact = value => value.toFixed(2);
const capitalize = text => text[0].toUpperCase() + text.slice(1);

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

function metric(attribute, { label = names[attribute], scope, value, text, note, glyph }) {
  const row = el("div", `map-metric ${attribute}`);
  const head = el("div", "map-metric-head");
  const name = el("span", "map-metric-name", label);
  if (glyph) name.append($(`glyph-${glyph}`).content.cloneNode(true));
  head.append(name);
  if (scope) head.append(el("span", "map-metric-scope", scope));
  if (note) head.append(note);
  const amount = el("span", "map-metric-value", text ?? percent(value));
  if (value != null && text == null) amount.title = `${value * 100}%`;
  head.append(amount);
  const bar = el("progress");
  bar.max = 1;
  bar.value = value ?? 0;
  bar.setAttribute("aria-label", [label, scope].filter(Boolean).join(" "));
  bar.setAttribute("aria-valuetext", amount.textContent);
  row.append(head, bar);
  return row;
}

function progressRows(progress, meta, { glyphs = false, means = null } = {}) {
  return attributes.map(attribute => {
    const glyph = attribute === "coverage" ? (state.path === "explore" ? "arc" : "line") : attribute;
    const scope = attribute === "coverage" ? "All" : `Top ${percent(meta.top_fraction)}`;
    const note = means?.[attribute] ? el("span", "map-pill", means[attribute]) : null;
    if (attribute === "interest" && !meta.calibration.validated) {
      const { current, required } = meta.calibration;
      return metric(attribute, {
        scope: "Calibration", value: required ? current / required : 0,
        text: `${Math.min(current, required)} / ${required}`, note, glyph: glyphs ? glyph : null,
      });
    }
    return metric(attribute, { scope, value: progress[attribute], note, glyph: glyphs ? glyph : null });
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
    $("map-progress").replaceChildren(...progressRows(data.progress, meta, { glyphs: true }));
    $("map-progress").hidden = false;
    status("");

    if (explore) {
      if (!meta.enabled) return status("Explore is disabled.");
      if (!overview.has_map) return status("The Research Map has not been built yet.");
      if (!meta.clusters.length) return status("No Explore papers have been placed on the Research Map.");
      const points = meta.clusters.map(item => point(item, "cluster", [item.x, item.y]));
      view = { points, edges: [], data, explore };
      showPlot(points.find(item => String(item.data.id) === scope.cluster && scope.cluster));
    } else if (scope.topic) {
      const points = [
        ...data.members.map(item => point(item, "member")),
        ...data.seeds.map(item => point(item, "seed")),
        ...data.cards.map(item => point(item, "card")),
      ];
      if (!points.length) return status("No papers are available for this Topic.");
      view = { points, edges: data.edges, data, explore };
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
    const count = `${number.format(topic.count)} ${topic.count === 1 ? "Member" : "Members"}`;
    head.append(el("span", "map-topic-name", topic.name), el("span", "map-topic-count", count));
    link.append(head, ...progressRows(topic.progress, meta));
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

function showPlot(initial) {
  $("map-anchor-key").hidden = view.explore;
  $("map-split").hidden = false;
  graph.reset();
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
    : (state.card ? "This Card is unavailable in this Topic’s coverage window." : "Select a paper");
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
    panel.replaceChildren(detailHead(data.title, link), pills("Card", data.date, `Covers ${number.format(data.covers)}`));
    const rows = el("div", "map-detail-metrics");
    for (const [attribute, label, value] of [
      ["interest", "Reader Interest", data.reader_interest], ["quality", "Screened Quality", data.screened_quality],
    ]) {
      if (value != null) rows.append(metric(attribute, { label, value: value / 5, text: `${value} / 5` }));
    }
    if (rows.childElementCount) panel.append(rows);
    return;
  }
  panel.replaceChildren(detailHead(data.title, external(data.url)));
  panel.append(item.kind === "seed" ? pills("Seed", data.venue) : pills(data.venue, capitalize(data.tier)));
  if (item.kind === "seed") return;
  const rows = el("div", "map-detail-metrics");
  rows.append(
    metric("interest", { value: data.interest, text: exact(data.interest) }),
    metric("coverage", {
      label: "Diversity", value: data.diversity, text: exact(data.diversity),
      note: el("span", "map-pill map-covered", `Covered ${percent(data.coverage)}`),
    }),
    metric("quality", { value: data.quality, text: exact(data.quality) }),
  );
  panel.append(rows);
  const footer = el("div", "map-detail-foot");
  const covering = view.points.find(item => item.kind === "card" && item.data.id === data.covering_card);
  if (covering) {
    const { title, date, reader_interest: rating } = covering.data;
    const focus = button("map-link map-focus", "Focus Card");
    focus.addEventListener("click", () => {
      choose(covering);
      graph.reveal(covering);
      graph.canvas.focus();
    });
    footer.append(
      el("p", "map-caption", `Covered by · ${date}${rating == null ? "" : ` ★${rating}`}`),
      el("p", "map-paper-title", title), focus,
    );
  } else footer.append(el("p", "map-note", "Uncovered"));
  panel.append(footer);
}

function renderCluster(panel, data) {
  const meta = pills(`${number.format(data.count)} ${data.count === 1 ? "paper" : "papers"}`, data.kind);
  if (data.emerging) meta.append(el("span", "map-pill map-palette-interest", "✦ Emerging"));
  panel.append(meta);
  if (!data.count) return;
  const means = {
    interest: `avg ${exact(data.avg_interest)}`, coverage: `avg D ${exact(data.avg_diversity)}`,
    quality: `avg ${exact(data.avg_quality)}`,
  };
  const metrics = el("div", "map-detail-metrics");
  metrics.append(...progressRows(data.progress, data, { means }));
  panel.append(metrics);
  if (data.representative) {
    const footer = el("div", "map-detail-foot");
    footer.append(el("p", "map-caption", "Representative paper"), el("p", "map-paper-title", data.representative.title));
    const link = external(data.representative.url);
    if (link) footer.append(link);
    panel.append(footer);
  }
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
    canvas.addEventListener("pointerleave", () => delete canvas.dataset.hit);
    canvas.addEventListener("dblclick", () => this.reset());
    canvas.addEventListener("keydown", event => this.keydown(event));
    new ResizeObserver(() => this.schedule()).observe(canvas);
    new MutationObserver(() => this.schedule()).observe(document.documentElement, { attributes: true });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.schedule());
  }

  reset() {
    this.zoom = 1;
    this.x = this.y = 0;
    this.bounds = null;
    delete this.canvas.dataset.hit;
    this.schedule();
  }

  schedule() {
    if (!this.frame) this.frame = requestAnimationFrame(() => {
      this.frame = 0;
      this.draw();
    });
  }

  magnify(factor, x = this.width / 2, y = this.height / 2) {
    const zoom = Math.min(12, Math.max(.7, this.zoom * factor));
    const ratio = zoom / this.zoom;
    this.x += (ratio - 1) * (this.x + this.width / 2 - x);
    this.y += (ratio - 1) * (this.y + this.height / 2 - y);
    this.zoom = zoom;
    this.schedule();
  }

  pointer(event) {
    const box = this.canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  start(event) {
    if (event.button !== 0 || this.drag) return;
    const [x, y] = this.pointer(event);
    this.drag = { id: event.pointerId, x, y, originX: this.x, originY: this.y, moved: false };
    this.canvas.setPointerCapture(event.pointerId);
  }

  move(event) {
    const [x, y] = this.pointer(event);
    if (!this.drag) {
      this.canvas.toggleAttribute("data-hit", Boolean(this.hit(x, y)));
      return;
    }
    if (event.pointerId !== this.drag.id) return;
    const dx = x - this.drag.x, dy = y - this.drag.y;
    if (!this.drag.moved && Math.hypot(dx, dy) < 4) return;
    this.drag.moved = true;
    this.canvas.dataset.dragging = "";
    delete this.canvas.dataset.hit;
    this.x = this.drag.originX + dx;
    this.y = this.drag.originY + dy;
    this.schedule();
  }

  end(event) {
    if (this.drag?.id !== event.pointerId) return;
    if (!this.drag.moved) choose(this.hit(...this.pointer(event)));
    this.release();
  }

  release() {
    this.drag = null;
    delete this.canvas.dataset.dragging;
  }

  hit(x, y) {
    const label = this.labels.find(box => x >= box.x && x <= box.x + box.w && y >= box.y && y <= box.y + box.h);
    if (label) return label.point.item;
    let target = null, best = Infinity;
    for (const point of this.layout) {
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance <= Math.max(9, point.r + 3) && distance <= best) {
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
    event.preventDefault();
  }

  positions() {
    const points = view.points.filter(item => item.position !== null);
    if (!this.bounds) {
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      const overlap = new Set(points.filter(item => item.kind === "member" || item.kind === "seed").map(item => item.data.id));
      for (const item of points) {
        const [x, y] = item.position;
        minX = Math.min(minX, x); maxX = Math.max(maxX, x);
        minY = Math.min(minY, y); maxY = Math.max(maxY, y);
      }
      this.bounds = { minX, minY, maxX, maxY, overlap };
    }
    const { minX, minY, maxX, maxY, overlap } = this.bounds;
    const padX = Math.min(180, this.width * .27), padY = Math.min(100, this.height * .24);
    const scale = Math.min(
      maxX > minX ? (this.width - padX) / (maxX - minX) : Infinity,
      maxY > minY ? (this.height - padY) / (maxY - minY) : Infinity,
    );
    const fit = Number.isFinite(scale) ? scale * this.zoom : this.zoom;
    return points.map(item => {
      const data = item.data;
      const [x, y] = item.position;
      const quality = item.kind === "cluster" ? data.avg_quality : data.quality;
      const r = item.kind === "cluster" ? 7 + 12 * (quality ?? .5)
        : item.kind === "member" ? 2.8 + 5.2 * quality : item.kind === "card" && data.reader_interest != null ? 8 : 5;
      const offset = item.kind === "card" && overlap.has(data.id) ? r + 5 : 0;
      return {
        item, r, x: (x - (maxX + minX) / 2) * fit + this.width / 2 + this.x + offset,
        y: (y - (maxY + minY) / 2) * fit + this.height / 2 + this.y - offset,
      };
    });
  }

  draw() {
    if (!view || $("map-split").hidden || !this.pen) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    if (width < 1 || height < 1) return;
    this.width = width;
    this.height = height;
    const ratio = window.devicePixelRatio || 1;
    const pixels = [Math.round(width * ratio), Math.round(height * ratio)];
    if (this.canvas.width !== pixels[0]) this.canvas.width = pixels[0];
    if (this.canvas.height !== pixels[1]) this.canvas.height = pixels[1];
    const pen = this.pen;
    pen.setTransform(ratio, 0, 0, ratio, 0, 0);
    pen.clearRect(0, 0, width, height);
    const style = getComputedStyle(this.canvas);
    const palette = Object.fromEntries(attributes.map(key => [key, style.getPropertyValue(`--map-${key}`).trim()]));
    for (const key of ["surface", "text", "muted", "border-strong"]) palette[key] = style.getPropertyValue(`--${key}`).trim();
    this.layout = this.positions();
    this.labels = [];
    const byKey = new Map(this.layout.map(point => [point.item.key, point]));
    const activeCard = selection?.kind === "card" ? selection.data.id : null;
    const coveredMembers = new Set();
    for (const edge of view.edges) {
      const member = byKey.get(`member-${edge.member}`), card = byKey.get(`card-${edge.card}`);
      if (!member || !card) continue;
      const strong = edge.card === activeCard;
      if (strong) coveredMembers.add(edge.member);
      const amount = (edge.coverage - .5) * 2;
      pen.globalAlpha = activeCard === null ? .11 + .36 * amount : strong ? .59 + .4 * amount : .055;
      pen.strokeStyle = palette.coverage;
      pen.lineWidth = .6 + 1.35 * amount + (strong ? .4 : 0);
      pen.beginPath();
      pen.moveTo(member.x, member.y);
      pen.lineTo(card.x, card.y);
      pen.stroke();
    }
    for (const point of this.layout) {
      const { item } = point;
      const dim = item.kind === "cluster" && item.data.count === 0
        || activeCard !== null && (item.kind === "member" && !coveredMembers.has(item.data.id)
          || item.kind === "card" && item.data.id !== activeCard);
      pen.globalAlpha = dim ? (item === selection ? .55 : .23) : 1;
      this.drawPoint(point, palette);
    }
    pen.globalAlpha = 1;
    if (view.explore) this.drawLabels(palette);
  }

  drawPoint(point, colors) {
    const { item, x, y, r } = point;
    const { data, kind } = item;
    const pen = this.pen;
    if (kind === "card") {
      pen.beginPath();
      pen.roundRect(x - r, y - r, 2 * r, 2 * r, 3);
      pen.fillStyle = colors.text;
      pen.fill();
      if (data.reader_interest != null) {
        pen.fillStyle = colors.surface;
        pen.textAlign = "center";
        pen.textBaseline = "middle";
        pen.font = "600 10px system-ui";
        pen.fillText(data.reader_interest, x, y + .25);
      }
    } else if (kind === "seed") {
      pen.beginPath();
      pen.moveTo(x, y - r); pen.lineTo(x + r, y); pen.lineTo(x, y + r); pen.lineTo(x - r, y);
      pen.closePath();
      pen.fillStyle = colors.surface;
      pen.fill();
      pen.strokeStyle = colors.muted;
      pen.lineWidth = 1.5;
      pen.stroke();
    } else {
      const cluster = kind === "cluster";
      const quality = cluster ? data.avg_quality : data.quality;
      const interest = cluster ? data.avg_interest : data.interest;
      pen.beginPath();
      pen.arc(x, y, r, 0, circle);
      pen.fillStyle = colors.surface;
      pen.fill();
      pen.strokeStyle = colors.quality;
      pen.lineWidth = .8 + (quality ?? 0) * 1.55;
      pen.stroke();
      if (interest != null && (cluster || view.data.calibration.validated)) {
        pen.beginPath();
        pen.moveTo(x, y);
        pen.arc(x, y, Math.max(1, r - 1.55), dialStart, dialStart + circle * interest);
        pen.closePath();
        pen.fillStyle = colors.interest;
        pen.fill();
      } else {
        pen.beginPath();
        pen.arc(x, y, 1.45, 0, circle);
        pen.fillStyle = colors.muted;
        pen.fill();
      }
      if (cluster) {
        pen.beginPath();
        pen.arc(x, y, r + 4.5, 0, circle);
        pen.lineWidth = 1;
        pen.strokeStyle = colors["border-strong"];
        pen.stroke();
        if (data.avg_coverage > 0) {
          pen.beginPath();
          pen.arc(x, y, r + 4.5, dialStart, dialStart + circle * data.avg_coverage);
          pen.lineWidth = 2;
          pen.strokeStyle = colors.coverage;
          pen.stroke();
        }
      }
    }
    if (item === selection) {
      pen.beginPath();
      pen.arc(x, y, r + (kind === "cluster" ? 8 : 4), 0, circle);
      pen.lineWidth = 1.3;
      pen.strokeStyle = colors.text;
      pen.stroke();
    }
  }

  drawLabels(colors) {
    const weight = point => (point.item === selection ? 4 : 0)
      + (point.item.data.emerging ? 2 : 0) + Number(point.item.data.count > 0);
    const points = [...this.layout].sort((a, b) => weight(b) - weight(a) || b.item.data.count - a.item.data.count);
    const pen = this.pen;
    for (const point of points) {
      const { x, y, r, item } = point;
      const { label, emerging, count } = item.data;
      pen.font = `${emerging || item === selection ? 650 : 500} 12px system-ui`;
      const w = Math.min(pen.measureText(label).width + 12, 172), h = 22, gap = r + 10;
      const places = [[x + gap, y - h / 2], [x - w / 2, y + gap], [x - gap - w, y - h / 2], [x - w / 2, y - gap - h]];
      const visible = places.filter(([left, above]) =>
        left >= 4 && above >= 4 && left + w <= this.width - 4 && above + h <= this.height - 4
      );
      const place = visible.find(([left, above]) =>
        !this.labels.some(box => left < box.x + box.w + 2 && left + w + 2 > box.x
          && above < box.y + box.h + 2 && above + h + 2 > box.y)
        && !this.layout.some(p => p !== point && p.x >= left - p.r && p.x <= left + w + p.r
          && p.y >= above - p.r && p.y <= above + h + p.r))
        ?? (item === selection || emerging ? visible[0] : null);
      if (!place) continue;
      const [left, above] = place;
      this.labels.push({ x: left, y: above, w, h, point });
      pen.globalAlpha = count || item === selection ? 1 : .42;
      pen.beginPath();
      pen.roundRect(left, above, w, h, 5);
      pen.fillStyle = colors.surface;
      pen.fill();
      if (emerging) {
        pen.strokeStyle = colors.interest;
        pen.lineWidth = 1;
        pen.stroke();
      }
      pen.fillStyle = emerging ? colors.interest : colors.text;
      pen.textAlign = "left";
      pen.textBaseline = "middle";
      pen.fillText(label, left + 6, above + h / 2, w - 12);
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
