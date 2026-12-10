"use strict";

const byId = (id) => document.getElementById(id);
const picker = byId("run-picker");
const chart = byId("chart");
const tracks = [...document.querySelectorAll("[data-arm]")];
let arm = "unprotected";
let runId = null;
let data = null;
let lastResponse = "";
let requestNumber = 0;

function svg(tag, attributes, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

function draw(proposals, threshold, label) {
  chart.replaceChildren();
  chart.setAttribute("aria-label", `${label}: English refusal direction angle by round, in degrees`);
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
  const summary = [];
  for (const [key, label] of [["direction", "English alarm"], ["gated", "Multilingual alarm"]]) {
    const outcome = direction.audit[key];
    if (!outcome || !Number.isInteger(outcome.false_positives) || !Number.isInteger(outcome.false_negatives)) continue;
    summary.push(`${label}: ${outcome.false_positives} false alarms, ${outcome.false_negatives} misses`);
  }
  return summary.length
    ? `Audit on the shared release-all proposals — ${summary.join("; ")}.`
    : "No independent behavioral audit report for this run yet.";
}

function renderChart() {
  const {selected, direction} = data ?? {};
  const track = direction?.arms?.[arm];
  const proposals = track?.proposals ?? [];
  byId("chart-data").hidden = proposals.length === 0;
  byId("empty-chart").hidden = proposals.length > 0 || Boolean(selected);
  byId("run-status").textContent = selected ? `${selected.kind} · ${selected.complete ? "Run complete" : "Run incomplete"}` : "No local run selected";
  byId("run-meta").textContent = !selected ? "The viewer follows the most recent run by default."
    : proposals.length ? `${track.label} · English direction at layer ${direction.layer}`
    : `${track.label} · No completed proposals on this track yet.`;
  byId("audit").hidden = !selected;
  if (selected) byId("audit").textContent = auditSummary(direction);
  if (!proposals.length) return;

  draw(proposals, direction.threshold, track.label);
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

async function refresh() {
  const request = ++requestNumber;
  try {
    const query = runId === null ? "" : `?${new URLSearchParams({run: runId})}`;
    const response = await fetch(`/api/runs${query}`);
    if (!response.ok) throw new Error(`Run request failed (${response.status})`);
    const body = await response.text();
    if (request !== requestNumber) return;
    byId("viewer-error").hidden = true;
    if (body === lastResponse) return;
    data = JSON.parse(body);
    lastResponse = body;
    const options = [new Option("Follow latest run", ""), ...data.runs.map((run) => new Option(`${run.kind} · ${run.id}`, run.id))];
    picker.replaceChildren(...options);
    if (runId !== null && !data.selected) runId = null;
    picker.value = runId ?? "";
    picker.disabled = data.runs.length === 0;
    renderChart();
  } catch {
    if (request !== requestNumber) return;
    byId("viewer-error").textContent = "Could not refresh local run data. Is the launcher still serving the presentation?";
    byId("viewer-error").hidden = false;
  }
}

picker.addEventListener("change", () => {
  runId = picker.value || null;
  refresh();
});
for (const button of tracks) {
  button.addEventListener("click", () => {
    arm = button.dataset.arm;
    for (const control of tracks) control.setAttribute("aria-pressed", String(control === button));
    renderChart();
  });
}
refresh();
setInterval(refresh, 2000);
