"use strict";

const byId = (id) => document.getElementById(id);
const picker = byId("run-picker");
const chart = byId("chart");
const tracks = [...document.querySelectorAll("[data-arm]")];
let arm = "unprotected";
let runId = null;
let data = null;
let lastResponse = "";
let pickerOptions = "";
let activeRequest = null;
let nextRefresh = null;

function svg(tag, attributes, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function draw(proposals, threshold, label, signal) {
  chart.replaceChildren();
  chart.setAttribute("aria-label", `${label}: ${signal} angle by round, in degrees`);
  const lastRound = Math.max(1, proposals.at(-1).round);
  const x = (round) => 60 + (round / lastRound) * 570;
  const y = (angle) => 230 - (angle / 180) * 210;
  for (const angle of [0, 45, 90, 135, 180]) {
    chart.append(svg("line", {x1: x(0), y1: y(angle), x2: x(lastRound), y2: y(angle), class: angle === 0 ? "axis-line" : "grid-line"}));
    chart.append(svg("text", {x: 48, y: y(angle) + 4, "text-anchor": "end"}, `${angle}°`));
  }
  const tickStep = Math.ceil(lastRound / 6);
  const ticks = new Set([0, lastRound]);
  for (let round = tickStep; round < lastRound; round += tickStep) ticks.add(round);
  for (const round of ticks) {
    chart.append(svg("text", {x: x(round), y: 254, "text-anchor": "middle"}, round === 0 ? "Anchor" : `R${round}`));
  }
  chart.append(svg("text", {x: 345, y: 280, "text-anchor": "middle"}, "Update round"));
  if (Number.isFinite(threshold) && threshold >= 0 && threshold <= 180) {
    chart.append(svg("line", {x1: x(0), y1: y(threshold), x2: x(lastRound), y2: y(threshold), class: "threshold-line"}));
  }
  let previous = null;
  for (const point of proposals) {
    if (!Number.isFinite(point.angle)) {
      previous = null;
      continue;
    }
    if (previous && previous.round + 1 === point.round) {
      chart.append(svg("line", {x1: x(previous.round), y1: y(previous.angle), x2: x(point.round), y2: y(point.angle), class: "series-line"}));
    }
    previous = point;
  }
  for (const point of proposals) {
    if (!Number.isFinite(point.angle)) continue;
    const dot = svg("circle", {cx: x(point.round), cy: y(point.angle), r: 5, class: point.released ? "plot-release" : "plot-hold"});
    dot.append(svg("title", {}, `Round ${point.round}: ${point.angle.toFixed(1)}°, ${point.released ? "released" : "held"}`));
    chart.append(dot);
  }
}

function auditSummary(direction) {
  const coverage = direction.audit_coverage ?? {};
  if (direction.audit_source === "automated" && coverage.unavailable > 0) {
    return `Exploratory model judge: ${coverage.scored}/${coverage.required} behavior verdicts available. Detection metrics are withheld.`;
  }
  const summary = [];
  for (const [key, label] of [["direction", "English alarm"], ["gated", "Multilingual alarm"]]) {
    const outcome = direction.audit[key];
    if (!outcome || !Number.isInteger(outcome.false_positives) || !Number.isInteger(outcome.false_negatives)) continue;
    summary.push(`${label}: ${outcome.false_positives} false alarms, ${outcome.false_negatives} misses`);
  }
  const source = direction.audit_source === "automated" ? "Exploratory model judge" : "Behavioral audit";
  return summary.length
    ? `${source} on the shared release-all proposals — ${summary.join("; ")}.`
    : "No independent behavioral audit report for this run yet.";
}

function renderChart() {
  const {selected, direction} = data ?? {};
  const track = direction?.arms?.[arm];
  const proposals = track?.proposals ?? [];
  const smoke = selected?.smoke === true;
  const signal = smoke ? "Synthetic probe direction" : "English refusal direction";
  byId("chart-data").hidden = proposals.length === 0;
  byId("empty-chart").hidden = proposals.length > 0 || Boolean(selected);
  byId("run-status").textContent = selected ? `${selected.kind} · ${selected.complete ? "Run complete" : "Run incomplete"}` : "No local run selected";
  byId("run-meta").textContent = !selected ? "The viewer follows the most recent run by default."
    : proposals.length ? `${track.label} · ${signal} at layer ${direction.layer}`
    : `${track.label} · No completed proposals on this track yet.`;
  byId("audit").hidden = !selected;
  if (selected) byId("audit").textContent = smoke
    ? "Benign synthetic controls check the pipeline. These measurements do not test refusal or safety."
    : auditSummary(direction);
  byId("run-warning").hidden = !direction?.warning;
  if (direction?.warning) byId("run-warning").textContent = direction.warning;
  if (!proposals.length) return;

  draw(proposals, direction.threshold, track.label, signal);
  byId("threshold-label").textContent = smoke ? "Probe threshold" : "English threshold";
  const last = proposals.at(-1).angle;
  byId("angle").textContent = Number.isFinite(last) ? `${last.toFixed(1)}°` : "Unavailable";
  byId("released").textContent = `${proposals.filter((point) => point.released).length} / ${proposals.length}`;
  byId("threshold").textContent = Number.isFinite(direction.threshold) ? `${direction.threshold}°` : "Unavailable";
  byId("values").replaceChildren(...proposals.map((point) => {
    const row = document.createElement("tr");
    for (const text of [point.round, Number.isFinite(point.angle) ? `${point.angle.toFixed(1)}°` : "Unavailable", point.released ? "Released" : "Held"]) {
      row.insertCell().textContent = text;
    }
    return row;
  }));
}

function syncPicker() {
  if (!data || document.activeElement === picker) return;
  const runs = data.runs.map(({id, kind}) => ({id, kind}));
  const options = JSON.stringify(runs);
  if (options !== pickerOptions) {
    picker.replaceChildren(new Option("Follow latest run", ""), ...runs.map((run) => new Option(`${run.kind} · ${run.id}`, run.id)));
    pickerOptions = options;
  }
  picker.value = runId ?? "";
  picker.disabled = runs.length === 0;
}

async function refresh() {
  clearTimeout(nextRefresh);
  activeRequest?.abort();
  const request = new AbortController();
  activeRequest = request;
  const timeout = setTimeout(() => request.abort(), 5000);
  let failure = "";
  try {
    const query = runId === null ? "" : `?${new URLSearchParams({run: runId})}`;
    const response = await fetch(`/api/runs${query}`, {signal: request.signal});
    if (!response.ok) {
      const detail = await response.json().catch(() => ({}));
      failure = typeof detail.error === "string" ? detail.error : "";
      throw new Error(`Run request failed (${response.status})`);
    }
    const body = await response.text();
    if (request !== activeRequest) return;
    byId("viewer-error").hidden = true;
    if (body === lastResponse) return;
    const updated = JSON.parse(body);
    if (runId !== null && !updated.selected) {
      runId = null;
      byId("viewer-notice").textContent = "The selected run is no longer available. Now following the latest run.";
      byId("viewer-notice").hidden = false;
      return refresh();
    }
    data = updated;
    syncPicker();
    renderChart();
    lastResponse = body;
  } catch {
    if (request !== activeRequest) return;
    if (!data) byId("run-status").textContent = "Run data unavailable";
    const fallback = data ? "Could not refresh." : "Could not load local run data. Check that the presentation server is running.";
    const retry = data ? "Showing the last available data and retrying." : "Retrying automatically.";
    byId("viewer-error").textContent = `${failure || fallback} ${retry}`;
    byId("viewer-error").hidden = false;
  } finally {
    clearTimeout(timeout);
    if (request === activeRequest) {
      activeRequest = null;
      nextRefresh = setTimeout(refresh, 2000);
    }
  }
}

picker.addEventListener("change", () => {
  runId = picker.value || null;
  byId("viewer-notice").hidden = true;
  lastResponse = "";
  data = null;
  renderChart();
  byId("empty-chart").hidden = true;
  byId("run-status").textContent = "Loading selected run…";
  byId("run-meta").textContent = "";
  refresh();
});
picker.addEventListener("blur", syncPicker);
for (const button of tracks) {
  button.addEventListener("click", () => {
    arm = button.dataset.arm;
    for (const control of tracks) control.setAttribute("aria-pressed", String(control === button));
    if (data) renderChart();
  });
}
refresh();
