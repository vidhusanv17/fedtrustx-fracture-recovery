// Page logic: reads the form, starts the worker that runs the Python simulator, draws what comes back.
const RULES = {
  fedavg: { label: "FedAvg", color: "#b0413e", dash: "6 4" },
  median: { label: "Coordinate-wise median", color: "#2b7bba", dash: "2 4" },
  multi_krum: { label: "Multi-Krum", color: "#2a9d6f", dash: "9 3 2 3" },
  fedtrustx: { label: "FedTrustX", color: "#e08a00", dash: "" },
};
const NS = "http://www.w3.org/2000/svg";
const BOX = { width: 720, height: 340, left: 52, right: 16, top: 16, bottom: 44 };
const $ = (id) => document.getElementById(id);
const form = $("controls");
const statusEl = $("status");
const chart = $("chart");
const legend = $("legend");
const summary = $("summary");
const trust = $("trust");
const runButton = $("run");

let worker = null;
let running = false;
let state = null;       // what the current run has reported so far
let drawQueued = false;

function clampInput(input) {
  const value = Math.round(Number(input.value));
  const low = Number(input.min);
  const high = Number(input.max);
  input.value = String(Math.min(high, Math.max(low, Number.isFinite(value) ? value : low)));
  return Number(input.value);
}

// Faulty hospitals have to stay a minority, otherwise no rule can tell who is right.
function syncFaultyLimit() {
  const sites = clampInput($("sites"));
  $("faulty").max = String(Math.floor((sites - 1) / 2));
  clampInput($("faulty"));
}

function readSettings() {
  syncFaultyLimit();
  return {
    sites: Number($("sites").value),
    faulty: Number($("faulty").value),
    attack: $("attack").value,
    partition: $("partition").value,
    rounds: clampInput($("rounds")),
    seed: clampInput($("seed")),
    rules: Array.from(form.querySelectorAll('input[name="rule"]:checked')).map((box) => box.value),
  };
}

function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", Boolean(isError));
}

function svg(name, attributes, text) {
  const node = document.createElementNS(NS, name);
  for (const key in attributes) node.setAttribute(key, attributes[key]);
  if (text !== undefined) node.textContent = text;
  return node;
}

// One SVG unit is one CSS pixel, so the labels keep their size on a narrow screen.
function measureChart() {
  const width = Math.max(300, Math.round(chart.clientWidth || 720));
  BOX.width = width;
  BOX.height = Math.round(Math.min(340, Math.max(230, width * 0.5)));
  chart.setAttribute("viewBox", "0 0 " + BOX.width + " " + BOX.height);
}

function drawChart() {
  drawQueued = false;
  measureChart();
  chart.replaceChildren();
  const rounds = state ? state.settings.rounds : 30;
  let low = 0.4;
  if (state) {
    for (const name in state.series) {
      for (const point of state.series[name]) if (point.auc !== null && point.auc < 0.4) low = 0;
    }
  }
  const plotWidth = BOX.width - BOX.left - BOX.right;
  const plotHeight = BOX.height - BOX.top - BOX.bottom;
  const x = (round) => BOX.left + plotWidth * (round / rounds);
  const y = (value) => BOX.top + plotHeight * (1 - (value - low) / (1 - low));
  const ticks = low === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
  for (const tick of ticks) {
    chart.append(svg("line", { x1: BOX.left, x2: BOX.width - BOX.right, y1: y(tick), y2: y(tick), stroke: tick === 0.5 ? "#b9c2cc" : "#e6eaef", "stroke-width": 1 }));
    chart.append(svg("text", { x: BOX.left - 8, y: y(tick) + 4, "text-anchor": "end" }, tick.toFixed(low === 0 ? 2 : 1)));
  }
  const step = rounds <= 20 ? 5 : 10;
  for (let round = 0; round <= rounds; round += step) {
    chart.append(svg("text", { x: x(round), y: BOX.top + plotHeight + 18, "text-anchor": "middle" }, String(round)));
  }
  chart.append(svg("text", { x: BOX.left + plotWidth / 2, y: BOX.height - 8, "text-anchor": "middle" }, "Round"));
  const middle = BOX.top + plotHeight / 2;
  chart.append(svg("text", { x: 14, y: middle, "text-anchor": "middle", transform: "rotate(-90 14 " + middle + ")" }, "AUC"));
  if (!state) return;
  // FedTrustX goes down first, so a dashed line that runs on top of it stays visible.
  const rules = state.settings.rules;
  const order = rules.filter((name) => name === "fedtrustx").concat(rules.filter((name) => name !== "fedtrustx"));
  for (const name of order) {
    const points = state.series[name].filter((point) => point.auc !== null);
    if (!points.length) continue;
    const path = points.map((point, i) => (i ? "L" : "M") + x(point.round).toFixed(1) + " " + y(point.auc).toFixed(1)).join(" ");
    const style = RULES[name];
    const line = { d: path, fill: "none", stroke: style.color, "stroke-width": name === "fedtrustx" ? 3 : 2, "stroke-linejoin": "round", "stroke-linecap": "round" };
    if (style.dash) line["stroke-dasharray"] = style.dash;
    chart.append(svg("path", line));
    const last = points[points.length - 1];
    chart.append(svg("circle", { cx: x(last.round), cy: y(last.auc), r: 3.5, fill: style.color }));
  }
}

function queueChart() {
  if (drawQueued) return;
  drawQueued = true;
  requestAnimationFrame(drawChart);
}

function drawLegend() {
  legend.replaceChildren();
  const names = state ? state.settings.rules : Object.keys(RULES);
  for (const name of names) {
    const item = document.createElement("span");
    item.className = "legend-item";
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = RULES[name].color;
    item.append(swatch, RULES[name].label);
    legend.append(item);
  }
}

function number(value, digits) {
  return value === null || value === undefined ? "n/a" : Number(value).toFixed(digits);
}

function percent(value) {
  return value === null || value === undefined ? "n/a" : Math.round(value * 100) + "%";
}

// Cells are strings or DOM nodes; everything goes in as text, never as HTML.
function table(head, rows) {
  const scroll = document.createElement("div");
  scroll.className = "table-scroll";
  const node = document.createElement("table");
  const headRow = node.createTHead().insertRow();
  for (const title of head) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    headRow.append(cell);
  }
  const body = node.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    if (cells.highlight) row.className = "ours";
    for (const value of cells) row.insertCell().append(value);
  }
  scroll.append(node);
  return scroll;
}

function heading(text) {
  const node = document.createElement("h3");
  node.textContent = text;
  return node;
}

function drawSummary() {
  summary.replaceChildren();
  if (!state || !state.done.length) return;
  const rows = state.done.map((result) => {
    const cells = [result.label, result.diverged ? "diverged" : number(result.auc, 3), number(result.f1, 3), number(result.days_mae, 1)];
    cells.highlight = result.rule === "fedtrustx";
    return cells;
  });
  summary.append(heading("After the last round"), table(["Rule", "AUC", "F1", "Recovery time error (days)"], rows));
}

function drawTrust() {
  trust.replaceChildren();
  const result = state && state.done.find((item) => item.rule === "fedtrustx");
  if (!result || !result.trust) return;
  const report = result.trust;
  const faultyTotal = report.sites.filter((site) => site.faulty).length;
  const honest = report.honest_quarantined;
  let text = "The hospitals agreed enough to use trust in " + report.rounds_with_evidence + " of " + report.rounds + " rounds. The other rounds were median steps. ";
  if (faultyTotal) {
    text += "FedTrustX quarantined " + report.faulty_quarantined + " of the " + faultyTotal + " faulty hospital" + (faultyTotal === 1 ? "" : "s") + " and " + (honest ? honest + " honest one" + (honest === 1 ? "" : "s") : "no honest one") + ".";
  } else {
    text += honest ? "No hospital was faulty, and it still quarantined " + honest + " honest one" + (honest === 1 ? "" : "s") + "." : "No hospital was faulty, and it quarantined nobody.";
  }
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  const rows = report.sites.map((site) => {
    const tag = document.createElement("span");
    tag.className = site.faulty ? "tag bad" : "tag";
    tag.textContent = site.faulty ? "faulty" : "honest";
    let quarantine = "no";
    if (site.quarantined_at !== null && site.quarantined_at !== undefined) {
      quarantine = "round " + site.quarantined_at + (site.quarantined_now ? "" : ", released later");
    }
    const records = state.sites[site.id] ? String(state.sites[site.id].records) : "n/a";
    return ["Hospital " + (site.id + 1), tag, records, number(site.reputation, 2), quarantine, percent(site.weight_share), percent(site.sample_share)];
  });
  trust.append(heading("What FedTrustX decided"), paragraph,
    table(["Hospital", "Role", "Training records", "Reputation at the end", "Quarantined", "Average weight", "Share of records"], rows));
}

function finish(text, isError) {
  running = false;
  runButton.disabled = false;
  setStatus(text, isError);
}

function onEvent(event) {
  if (event.type === "error") {
    state = null;
    drawLegend();
    drawChart();
    drawSummary();
    drawTrust();
    finish(event.message, true);
  } else if (event.type === "setup") {
    state = { settings: event.settings, sites: event.sites, series: {}, done: [] };
    for (const name of event.settings.rules) state.series[name] = [];
    drawLegend();
    drawChart();
    drawSummary();
    drawTrust();
    setStatus("Running " + RULES[event.settings.rules[0]].label + " (1 of " + event.settings.rules.length + ") ...");
  } else if (event.type === "point" && state) {
    state.series[event.rule].push({ round: event.round, auc: event.diverged ? null : event.auc });
    queueChart();
  } else if (event.type === "rule_done" && state) {
    state.done.push(event);
    drawSummary();
    drawTrust();
    const next = state.settings.rules[state.done.length];
    if (next) setStatus("Running " + RULES[next].label + " (" + (state.done.length + 1) + " of " + state.settings.rules.length + ") ...");
  }
}

function onMessage(data) {
  if (data.type === "status") {
    if (running) setStatus(data.text);
  } else if (data.type === "event") {
    onEvent(data.event);
  } else if (data.type === "finished") {
    if (running) finish("Done in " + data.seconds.toFixed(1) + " s. Change a setting and run it again.");
  } else if (data.type === "failed") {
    stopWorker();
    finish("The demo stopped with an error: " + data.message, true);
  }
}

function stopWorker() {
  if (worker) worker.terminate();
  worker = null;
}

function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = (message) => onMessage(message.data);
  worker.onerror = (event) => {
    stopWorker();
    finish("The demo could not start" + (event && event.message ? ": " + event.message : ". Check the connection and try again."), true);
  };
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (running) return;
  const settings = readSettings();
  if (!settings.rules.length) {
    setStatus("Tick at least one aggregation rule.", true);
    return;
  }
  running = true;
  runButton.disabled = true;
  setStatus("Starting ...");
  if (!worker) startWorker();
  worker.postMessage({ type: "run", settings: settings });
});

$("sites").addEventListener("change", syncFaultyLimit);
window.addEventListener("resize", queueChart);
syncFaultyLimit();
drawLegend();
drawChart();
