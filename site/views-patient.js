// The Recovery Prediction view and the patient half of the Explainability view.
import { RULES, el, empty, fill, fmt, hospital, icon, progress, resultOf, table } from "./ui.js";

const $ = (id) => document.getElementById(id);
const SCORES = [["bhs", "Bone healing score"], ["mrs", "Muscle recovery score"], ["mri", "Mobility index"]];

function picker(run, selection, choose, scope) {
  const count = run.patients.length;
  const select = el("select", { class: "input", "aria-label": "Patient", "data-focus": scope + "-patient", onchange: (event) => choose({ patient: Number(event.target.value) }) },
    run.patients.map((patient, i) => el("option", { value: String(i) },
      "Patient " + patient.id + ": " + (patient.truth.delayed ? "delayed recovery" : "recovery on time") + ", " + hospital(patient.site))));
  select.value = String(selection.patient);
  return [
    el("button", { class: "btn outline square", type: "button", "aria-label": "Previous patient", "data-focus": scope + "-previous",
      onclick: () => choose({ patient: (selection.patient + count - 1) % count }) }, icon("chevron-left")),
    select,
    el("button", { class: "btn outline square", type: "button", "aria-label": "Next patient", "data-focus": scope + "-next",
      onclick: () => choose({ patient: (selection.patient + 1) % count }) }, icon("chevron-right")),
  ];
}

function models(run, selection, choose, scope) {
  return run.settings.rules.map((rule) => el("button", { type: "button", "aria-pressed": String(rule === selection.model), "data-focus": scope + "-model-" + rule,
    onclick: () => choose({ model: rule }) }, RULES[rule].label));
}

function meter(label, value, share, note) {
  return el("div", { class: "meter" }, el("div", { class: "meter-top" }, el("span", { text: label }), el("strong", { text: value })),
    progress(share), note ? el("small", { text: note }) : null);
}

// Why the chosen model has nothing to show for this patient, or null when it has.
function unavailable(result, rule) {
  if (!result) return empty("loader-circle", RULES[rule].label + " has not finished yet", "Its prediction appears when its run ends.");
  if (!result.patients) return empty("triangle-alert", "This model diverged", "It has no prediction to show.");
  return null;
}

function report(patient, prediction) {
  const truth = patient.truth;
  const delayed = prediction.risk >= 0.5;
  const verdict = delayed ? "Delayed recovery predicted" : "Recovery on time predicted";
  const check = "The simulator gave this patient " + (truth.delayed ? "a delayed recovery" : "a recovery on time") + ", so the model is "
    + (delayed === truth.delayed ? "right" : "wrong") + " here.";
  return [
    el("div", { class: "result" }, el("div", { class: "result-title" }, icon("file-heart"), el("span", { text: "Delayed-recovery risk" })),
      el("h4", { text: verdict }), el("p", { text: check })),
    meter("Risk of delayed recovery", fmt.percent(prediction.risk), prediction.risk),
    SCORES.map(([key, label]) => meter(label, fmt.num(prediction[key], 1) + " of 100", prediction[key] / 100, "Value from the simulator: " + fmt.num(truth[key], 1))),
    el("div", { class: "days" }, el("p", { text: "Days to independent mobility" }), el("b", { text: fmt.num(prediction.days, 0) + " days" }),
      el("small", { text: "Value from the simulator: " + fmt.num(truth.days, 0) + " days" })),
  ];
}

function compare(run, patient, index) {
  const truth = patient.truth;
  const rows = run.settings.rules.map((rule) => {
    const result = resultOf(run, rule);
    const p = result && result.patients ? result.patients[index] : null;
    const blank = result ? "diverged" : "...";
    const cells = [RULES[rule].label, p ? fmt.percent(p.risk) : blank, p ? fmt.num(p.bhs, 1) : blank, p ? fmt.num(p.mrs, 1) : blank,
      p ? fmt.num(p.mri, 1) : blank, p ? fmt.num(p.days, 0) : blank];
    cells.highlight = rule === "fedtrustx";
    return cells;
  });
  rows.push(["Value from the simulator", truth.delayed ? "delayed" : "on time", fmt.num(truth.bhs, 1), fmt.num(truth.mrs, 1), fmt.num(truth.mri, 1), fmt.num(truth.days, 0)]);
  return table(["Model trained with", "#Risk of delayed recovery", "#Bone healing", "#Muscle recovery", "#Mobility index", "#Days to mobility"], rows);
}

// Bars for what each input adds to or takes from the predicted risk, largest first.
function influence(run, patient, prediction) {
  const rows = run.labels.map((label, i) => ({ label: label, text: patient.inputs[i] ? patient.inputs[i].text : "", value: prediction.influence[i] }))
    .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
  const scale = Math.max(0.01, ...rows.map((row) => Math.abs(row.value)));
  const bars = rows.map((row) => el("div", { class: "influence-row" }, el("span", { text: row.label }),
    el("div", { class: "influence-track" }, el("span", { class: "influence-bar " + (row.value >= 0 ? "up" : "down"), style: "width: " + (Math.abs(row.value) / scale * 50).toFixed(1) + "%" })),
    el("span", { class: "num", text: fmt.signed(row.value * 100, 1) })));
  const name = (row) => row.label + (row.text ? " (" + row.text + ")" : "");
  const up = rows.find((row) => row.value > 0.0005);
  const down = rows.find((row) => row.value < -0.0005);
  let summary = "Predicted risk for this patient: " + fmt.percent(prediction.risk) + ".";
  if (up) summary += " " + name(up) + " raises it most, by " + (up.value * 100).toFixed(1) + " points.";
  if (down) summary += " " + name(down) + " lowers it most, by " + (Math.abs(down.value) * 100).toFixed(1) + " points.";
  return { bars: bars, summary: summary };
}

// selection: { patient: index, model: rule }. choose(patch) changes it and draws again.
export function renderPatient(run, selection, choose) {
  const pickers = document.querySelectorAll(".picker");
  const switches = document.querySelectorAll(".models");
  if (!run) {
    const nothing = () => empty("play", "Nothing has run yet", "Press Run to train the model in your browser.");
    pickers.forEach((node) => fill(node));
    switches.forEach((node) => fill(node));
    fill($("patient-facts"));
    fill($("report"), nothing());
    fill($("compare"), nothing());
    fill($("influence"), nothing());
    $("influence-summary").textContent = "";
    return;
  }
  const patient = run.patients[selection.patient];
  const result = resultOf(run, selection.model);
  pickers.forEach((node) => fill(node, picker(run, selection, choose, node.dataset.scope)));
  switches.forEach((node) => fill(node, models(run, selection, choose, node.dataset.scope)));
  fill($("patient-facts"), patient.inputs.map((input) => el("div", null, el("dt", { text: input.label }), el("dd", { text: input.text }))));
  fill($("compare"), compare(run, patient, selection.patient));
  const gap = unavailable(result, selection.model);
  if (gap) {
    fill($("report"), gap);
    fill($("influence"), unavailable(result, selection.model));
    $("influence-summary").textContent = "";
    return;
  }
  const prediction = result.patients[selection.patient];
  fill($("report"), report(patient, prediction));
  const drawn = influence(run, patient, prediction);
  fill($("influence"), drawn.bars, el("div", { class: "influence-scale" }, el("span", { text: "lowers the risk" }), el("span", { text: "raises the risk" })));
  $("influence-summary").textContent = "Patient " + patient.id + ", model trained with " + RULES[selection.model].label + ". " + drawn.summary;
}
