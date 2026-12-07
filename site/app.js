// Page logic: moves between the views, keeps the current run, starts the worker that runs the Python
// simulator and hands every result to the views.
import { drawRounds, rulesLegend } from "./charts.js";
import { RULES } from "./ui.js";
import { renderPatient } from "./views-patient.js";
import { renderDashboard, renderFederation } from "./views-run.js";
import { renderReputation, renderTrust } from "./views-trust.js";

const VIEWS = {
  dashboard: "Dashboard",
  federation: "Federated Learning",
  prediction: "Recovery Prediction",
  explain: "Explainability",
  trust: "Trust Management",
  results: "Results",
  about: "About",
};
const $ = (id) => document.getElementById(id);
const root = document.documentElement;
const shell = $("shell");
const form = $("controls");
const statusEl = $("status");

// run: what the views show. patient and model: what the two patient views are looking at.
const state = { run: null, running: false, patient: 0, model: "fedtrustx" };
let worker = null;
let chartsQueued = false;

function remember(key, value) {
  try {
    localStorage.setItem("fedtrustx-" + key, value);
  } catch (error) {
    // Storage can be switched off; the choice then lasts for this visit only.
  }
}

function recall(key) {
  try {
    return localStorage.getItem("fedtrustx-" + key);
  } catch (error) {
    return null;
  }
}

// ---------- the run settings form ----------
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

// What the faulty hospitals of a run do, in the words of the form.
function attackText(run) {
  const option = form.querySelector('#attack option[value="' + run.settings.attack + '"]');
  const text = option ? option.textContent.trim() : "are faulty";
  return text.charAt(0).toLowerCase() + text.slice(1);
}

// ---------- drawing ----------
function setStatus(text, isError) {
  statusEl.textContent = text;
  statusEl.classList.toggle("error", Boolean(isError));
}

function setBusy(busy) {
  state.running = busy;
  $("statusbox").classList.toggle("busy", busy);
  for (const button of document.querySelectorAll(".run-button")) button.disabled = busy;
}

function drawCharts() {
  chartsQueued = false;
  for (const node of document.querySelectorAll(".rounds-chart")) drawRounds(node, state.run);
  for (const node of document.querySelectorAll(".rounds-legend")) rulesLegend(node, state.run);
  renderReputation(state.run);
}

function queueCharts() {
  if (chartsQueued) return;
  chartsQueued = true;
  requestAnimationFrame(drawCharts);
}

// Change the patient or the model the patient views show, and keep the keyboard focus where it was.
function choose(patch) {
  const active = document.activeElement;
  const key = active && active.dataset ? active.dataset.focus : null;
  Object.assign(state, patch);
  renderPatient(state.run, state, choose);
  if (key) {
    const again = document.querySelector('[data-focus="' + key + '"]');
    if (again) again.focus();
  }
}

function renderAll() {
  const run = state.run;
  renderDashboard(run, run ? attackText(run) : "");
  renderFederation(run);
  renderTrust(run);
  renderPatient(run, state, choose);
  drawCharts();
}

// ---------- events of a run: from the stored sample or from the worker ----------
function progressText(run) {
  const next = run.settings.rules[run.done.length];
  return "Running " + RULES[next].label + " (" + (run.done.length + 1) + " of " + run.settings.rules.length + ") ...";
}

function onEvent(event, source) {
  if (event.type === "error") {
    finish(event.message, true);
  } else if (event.type === "setup") {
    state.run = {
      source: source,
      settings: event.settings,
      sites: event.sites,
      faulty: event.faulty,
      thresholds: event.thresholds,
      patients: event.patients,
      labels: event.influence_labels,
      series: {},
      done: [],
      seconds: null,
      complete: false,
    };
    for (const name of event.settings.rules) state.run.series[name] = [];
    if (state.patient >= event.patients.length) state.patient = 0;
    if (!event.settings.rules.includes(state.model)) state.model = event.settings.rules[event.settings.rules.length - 1];
    renderAll();
    if (source === "browser") setStatus(progressText(state.run));
  } else if (event.type === "point" && state.run) {
    state.run.series[event.rule].push({ round: event.round, auc: event.diverged ? null : event.auc });
    queueCharts();
  } else if (event.type === "rule_done" && state.run) {
    state.run.done.push(event);
    renderAll();
    if (source === "browser" && state.run.done.length < state.run.settings.rules.length) setStatus(progressText(state.run));
  } else if (event.type === "finished" && state.run) {
    state.run.complete = true;
    renderAll();
  }
}

// The run the site shows before anything has been computed in this browser.
async function loadSample(quiet) {
  try {
    const response = await fetch(new URL("./sample-run.json", import.meta.url));
    if (!response.ok) throw new Error("HTTP " + response.status);
    const data = await response.json();
    if (state.run || state.running) return;
    for (const event of data.events) onEvent(event, "sample");
    if (!quiet) setStatus("Showing the stored sample run. Press Run to compute it in your browser.");
  } catch (error) {
    if (!quiet && !state.run && !state.running) setStatus("Press Run to start the simulation in your browser.");
  }
}

// ---------- the worker ----------
function finish(text, isError) {
  setBusy(false);
  setStatus(text, isError);
}

function stopWorker() {
  if (worker) worker.terminate();
  worker = null;
}

function onMessage(data) {
  if (data.type === "status") {
    if (state.running) setStatus(data.text);
  } else if (data.type === "event") {
    onEvent(data.event, "browser");
  } else if (data.type === "finished") {
    if (!state.running) return;
    if (state.run) {
      state.run.seconds = data.seconds;
      state.run.complete = true;
    }
    renderAll();
    finish("Done in " + data.seconds.toFixed(1) + " s. Every page now shows this run.");
  } else if (data.type === "failed") {
    failed("The simulation stopped with an error: " + data.message);
  }
}

// A run that broke off is not shown half-finished: the stored sample comes back.
function failed(text) {
  stopWorker();
  finish(text, true);
  if (state.run && !state.run.complete) {
    state.run = null;
    renderAll();
    loadSample(true);
  }
}

function startWorker() {
  worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = (message) => onMessage(message.data);
  worker.onerror = (event) => {
    failed("The simulation could not start" + (event && event.message ? ": " + event.message : ". Check the connection and try again."));
  };
}

function start() {
  if (state.running) return;
  const settings = readSettings();
  if (!settings.rules.length) {
    setStatus("Tick at least one aggregation rule.", true);
    return;
  }
  setBusy(true);
  setStatus("Starting ...");
  if (!worker) startWorker();
  worker.postMessage({ type: "run", settings: settings });
}

// ---------- moving between the views ----------
function route(byUser) {
  const name = (location.hash.match(/^#\/([a-z]+)$/) || [])[1];
  const view = Object.prototype.hasOwnProperty.call(VIEWS, name) ? name : "dashboard";
  for (const section of document.querySelectorAll(".view")) section.classList.toggle("active", section.dataset.view === view);
  for (const link of document.querySelectorAll(".nav a")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  shell.classList.remove("nav-open");
  document.title = VIEWS[view] + " | FedTrustX";
  window.scrollTo(0, 0);
  if (byUser) {
    const title = $("title-" + view);
    if (title) title.focus({ preventScroll: true });
  }
  queueCharts();     // a chart can only measure itself while its view is visible
}

function applyTheme(theme) {
  root.classList.toggle("dark", theme === "dark");
  $("theme").setAttribute("aria-label", theme === "dark" ? "Switch to the light theme" : "Switch to the dark theme");
}

function applySidebar(collapsed) {
  shell.classList.toggle("collapsed", collapsed);
  $("collapse").setAttribute("aria-label", collapsed ? "Expand the sidebar" : "Collapse the sidebar");
}

$("theme").addEventListener("click", () => {
  const next = root.classList.contains("dark") ? "light" : "dark";
  applyTheme(next);
  remember("theme", next);
});
$("collapse").addEventListener("click", () => {
  const collapsed = !shell.classList.contains("collapsed");
  applySidebar(collapsed);
  remember("sidebar", collapsed ? "collapsed" : "open");
  setTimeout(queueCharts, 350);      // after the sidebar has finished moving
});
$("menu").addEventListener("click", () => shell.classList.add("nav-open"));
$("scrim").addEventListener("click", () => shell.classList.remove("nav-open"));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") shell.classList.remove("nav-open");
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  start();
});
for (const button of document.querySelectorAll('.run-button:not([type="submit"])')) button.addEventListener("click", start);
$("sites").addEventListener("change", syncFaultyLimit);
window.addEventListener("resize", queueCharts);
window.addEventListener("hashchange", () => route(true));

applyTheme(recall("theme") === "light" ? "light" : "dark");
applySidebar(recall("sidebar") === "collapsed");
syncFaultyLimit();
route(false);
renderAll();
loadSample(false);
