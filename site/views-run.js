// The Dashboard and Federated Learning views. Both are redrawn from the run object in app.js.
import { RULES, el, empty, fill, fmt, hospital, icon, plural, progress, resultOf, standing, table, trustOf } from "./ui.js";

const SPLIT = { iid: "even split", "dirichlet_0.5": "uneven split", "dirichlet_0.1": "very uneven split" };
const $ = (id) => document.getElementById(id);

// One card of the top row. options: unit, delta {text, kind, plain}, share (0 to 1), note.
function metric(label, value, options) {
  const top = el("div", { class: "metric-top" }, el("p", { class: "metric-label", text: label }));
  if (options.delta) {
    const delta = el("span", { class: "metric-delta " + options.delta.kind });
    if (!options.delta.plain && options.delta.kind === "up") delta.append(icon("arrow-up-right"));
    if (!options.delta.plain && options.delta.kind === "down") delta.append(icon("arrow-down-right"));
    delta.append(options.delta.text);
    top.append(delta);
  }
  const number = el("div", { class: "metric-value" }, value);
  if (options.unit) number.append(" ", el("small", { text: options.unit }));
  return el("div", { class: "card" }, el("div", { class: "metric" }, top, number, progress(options.share, "metric-bar"),
    options.note ? el("p", { class: "metric-note", text: options.note }) : null));
}

// A card for a rule that has no result: still running, or not chosen for this run.
function waiting(label, run, rule) {
  const chosen = run.settings.rules.includes(rule);
  return metric(label, chosen ? "..." : "n/a", { share: 0, note: RULES[rule].label + (chosen ? " has not finished yet." : " is not part of this run.") });
}

function aucCard(label, run, rule, against) {
  const result = resultOf(run, rule);
  if (!result) return waiting(label, run, rule);
  if (result.diverged || result.auc === null) return metric(label, "diverged", { share: 0, note: "Training overflowed, so there is no score." });
  const gap = against && against.auc !== null ? result.auc - against.auc : null;
  const delta = gap === null ? null : { text: fmt.signed(gap, 3), kind: gap >= 0 ? "up" : "down" };
  const note = gap === null ? "Predicting delayed recovery for test patients." : "Compared with FedAvg on the same test patients.";
  return metric(label, fmt.num(result.auc, 3), { delta: delta, share: result.auc, note: note });
}

function kpis(run, attackText) {
  const sites = run.sites.length;
  const faulty = run.faulty.length;
  const honest = sites - faulty;
  const records = run.sites.reduce((sum, site) => sum + site.records, 0);
  const trust = trustOf(run);
  const cards = [
    metric("Hospitals", String(sites), {
      delta: faulty ? { text: faulty + " faulty", kind: "down", plain: true } : { text: "none faulty", kind: "flat" },
      share: honest / sites,
      note: faulty ? "The faulty ones " + attackText + "." : "Every hospital is honest in this run.",
    }),
    metric("Training records", fmt.count(records), { delta: { text: SPLIT[run.settings.partition], kind: "flat" }, share: 1, note: "Made-up patients, shared out between the hospitals." }),
    metric("Rounds", String(run.settings.rounds), { delta: { text: "seed " + run.settings.seed, kind: "flat" }, share: run.settings.rounds / 60, note: "One pass over each hospital's records per round." }),
    aucCard("FedTrustX AUC", run, "fedtrustx", resultOf(run, "fedavg")),
    aucCard("FedAvg AUC", run, "fedavg"),
  ];
  if (!trust) {
    cards.push(waiting("Rounds with trust evidence", run, "fedtrustx"), waiting("Faulty hospitals quarantined", run, "fedtrustx"),
      waiting("Honest hospitals quarantined", run, "fedtrustx"));
    return cards;
  }
  const missed = faulty - trust.faulty_quarantined;
  const idle = trust.rounds - trust.rounds_with_evidence;
  cards.push(metric("Rounds with trust evidence", String(trust.rounds_with_evidence), {
    unit: "of " + trust.rounds, share: trust.rounds_with_evidence / trust.rounds,
    note: idle ? "The other " + (idle === 1 ? "round was a median step." : "rounds were median steps.") : "Trust was used in every round.",
  }));
  cards.push(metric("Faulty hospitals quarantined", String(trust.faulty_quarantined), {
    unit: "of " + faulty,
    delta: !faulty ? null : missed ? { text: missed + " missed", kind: "down", plain: true } : { text: "all caught", kind: "up", plain: true },
    share: faulty ? trust.faulty_quarantined / faulty : 0,
    note: faulty ? "By FedTrustX, at any point in the run." : "There was no faulty hospital to find.",
  }));
  cards.push(metric("Honest hospitals quarantined", String(trust.honest_quarantined), {
    unit: "of " + honest,
    delta: trust.honest_quarantined ? { text: "wrongly shut out", kind: "down", plain: true } : { text: "none", kind: "up", plain: true },
    share: honest ? trust.honest_quarantined / honest : 0,
    note: "Lower is better.",
  }));
  return cards;
}

function box(iconName, title, text) {
  return el("div", { class: "box" }, el("div", { class: "box-title" }, icon(iconName), el("span", { text: title })), el("p", { text: text }));
}

// Plain sentences about the run, worked out from its numbers.
function findings(run) {
  const boxes = [];
  const scored = run.done.filter((result) => !result.diverged && result.auc !== null);
  const base = scored.find((result) => result.rule === "fedavg");
  const robust = scored.filter((result) => result.rule !== "fedavg");
  const trust = trustOf(run);
  if (base && robust.length) {
    const values = robust.map((result) => result.auc);
    const rest = robust.length === 1
      ? RULES[robust[0].rule].label + " ended at " + fmt.num(values[0], 3)
      : "The robust rules ended between " + fmt.num(Math.min(...values), 3) + " and " + fmt.num(Math.max(...values), 3);
    boxes.push(box("trending-up", "Accuracy", "FedAvg ended at AUC " + fmt.num(base.auc, 3) + ". " + rest + "."));
  } else if (scored.length) {
    boxes.push(box("trending-up", "Accuracy", scored.map((result) => RULES[result.rule].label + " ended at AUC " + fmt.num(result.auc, 3)).join(". ") + "."));
  }
  if (trust) {
    const faulty = run.faulty.length;
    const rounds = trust.sites.filter((site) => site.faulty && site.quarantined_at).map((site) => site.quarantined_at);
    const honest = trust.honest_quarantined ? plural(trust.honest_quarantined, "honest one") : "no honest one";
    let text = trust.honest_quarantined ? "No hospital was faulty, and FedTrustX still quarantined " + honest + "." : "No hospital was faulty, and FedTrustX quarantined nobody.";
    if (faulty) {
      text = "FedTrustX quarantined " + trust.faulty_quarantined + " of the " + plural(faulty, "faulty hospital")
        + (rounds.length ? ", the first in round " + Math.min(...rounds) : "") + ", and " + honest + ".";
    }
    boxes.push(box("shield-check", "Quarantine", text));
    boxes.push(box("scale", "Trust evidence", trust.rounds_with_evidence === trust.rounds
      ? "The hospitals agreed enough to use trust in every one of the " + trust.rounds + " rounds."
      : "The hospitals agreed enough to use trust in " + trust.rounds_with_evidence + " of " + trust.rounds + " rounds. The other rounds were median steps."));
  }
  boxes.push(box("info", "Keep in mind", "This is a small and fairly easy setting. In the longer runs on the Results page the trust part had much less to go on."));
  return boxes;
}

function scores(run) {
  if (!run.done.length) return empty("loader-circle", "Waiting for the first rule", "The scores appear as each rule finishes.");
  const rows = run.done.map((result) => {
    const cells = [RULES[result.rule].label, result.diverged ? "diverged" : fmt.num(result.auc, 3), fmt.num(result.f1, 3), fmt.num(result.days_mae, 1)];
    cells.highlight = result.rule === "fedtrustx";
    return cells;
  });
  return table(["Rule", "#AUC", "#F1", "#Recovery time error (days)"], rows);
}

function moment(iconName, kind, title, meta) {
  return el("div", { class: "event" }, el("span", { class: "event-icon" + (kind ? " " + kind : "") }, icon(iconName)),
    el("div", null, el("b", { text: title }), el("small", { text: meta })));
}

// What happened in the run, in round order. Only things the audit log recorded.
function timeline(run) {
  const faulty = run.faulty.length;
  const items = [moment("hospital", "", plural(run.sites.length, "hospital") + " set up", (faulty ? faulty + " faulty" : "none faulty") + ", " + SPLIT[run.settings.partition])];
  const trust = trustOf(run);
  const events = trust ? trust.timeline.events : [];
  for (const event of events.slice(0, 6)) {
    const role = run.faulty.includes(event.site) ? "faulty hospital" : "honest hospital";
    items.push(event.kind === "quarantined"
      ? moment("shield-x", "bad", hospital(event.site) + " quarantined", "Round " + event.round + ", " + role)
      : moment("shield-check", "good", hospital(event.site) + " released", "Round " + event.round + ", " + role));
  }
  if (events.length > 6) items.push(moment("list-checks", "", (events.length - 6) + " more", "See Trust Management"));
  if (run.complete) {
    items.push(moment("circle-check", "good", "Training finished", run.settings.rounds + " rounds, " + plural(run.settings.rules.length, "rule")));
  } else {
    const next = run.settings.rules[run.done.length];
    items.push(moment("loader-circle", "", next ? "Running " + RULES[next].label : "Finishing", "Rule " + Math.min(run.done.length + 1, run.settings.rules.length) + " of " + run.settings.rules.length));
  }
  const origin = run.source === "sample" ? "Stored sample run" : "Run in this browser" + (run.seconds ? ", " + run.seconds.toFixed(1) + " s" : "");
  items.push(el("div", { class: "events-foot" }, el("span", { class: "badge" }, icon("activity"), origin)));
  return items;
}

function sourceText(run) {
  if (run.source === "sample") return "You are looking at the stored sample run: the default settings, computed by the same code. Press Run to watch it happen in your browser.";
  if (!run.complete) return "Running in your browser. The cards fill in as each rule finishes.";
  return "You are looking at the run your browser just computed" + (run.seconds ? " in " + run.seconds.toFixed(1) + " s" : "") + ".";
}

export function renderDashboard(run, attackText) {
  if (!run) {
    const nothing = empty("play", "Nothing has run yet", "Press Run to train the model in your browser.");
    nothing.setAttribute("style", "grid-column: 1 / -1");
    fill($("kpis"), nothing);
    fill($("findings"), box("info", "Waiting", "The findings appear after the first run."));
    fill($("scores"), empty("table-2", "No scores yet", "They appear after the first run."));
    fill($("timeline"));
    $("source-text").textContent = "Press Run to start the simulation in your browser.";
    return;
  }
  fill($("kpis"), kpis(run, attackText));
  fill($("findings"), findings(run));
  fill($("scores"), scores(run));
  fill($("timeline"), timeline(run));
  $("source-text").textContent = sourceText(run);
}

export function renderFederation(run) {
  const topology = $("topology");
  if (!run) {
    topology.removeAttribute("aria-label");
    fill(topology, empty("network", "No federation yet", "Press Run to set one up."));
    fill($("hospitals"));
    fill($("fed-lines"));
    return;
  }
  const trust = trustOf(run);
  const scored = new Map((trust ? trust.sites : []).map((site) => [site.id, site]));
  const count = run.sites.length;
  const nodes = run.sites.map((site, i) => {
    const angle = (i / count) * 2 * Math.PI - Math.PI / 2;
    const out = scored.has(site.id) && scored.get(site.id).quarantined_now;
    const note = out ? "quarantined" : site.faulty ? "faulty" : fmt.count(site.records) + " records";
    const style = "--x: " + (50 + 39 * Math.cos(angle)).toFixed(2) + "%; --y: " + (50 + 36 * Math.sin(angle)).toFixed(2) + "%; --t: " + (4 + (i % 5) * 0.3).toFixed(1) + "s";
    return el("div", { class: "node" + (site.faulty ? " faulty" : "") + (out ? " out" : ""), style: style },
      icon(out ? "shield-x" : "building-2"), el("b", { text: hospital(site.id) }), el("small", { text: note }));
  });
  const progressText = run.complete ? run.settings.rounds + " rounds done" : "training ...";
  topology.setAttribute("aria-label", plural(count, "hospital") + " around the aggregation server, " + (run.faulty.length ? run.faulty.length + " of them faulty" : "none of them faulty"));
  fill(topology, el("div", { class: "ring" }), el("div", { class: "hub" }, icon("server"), el("b", { text: "Aggregation server" }), el("small", { text: progressText })), nodes);

  const chosen = run.settings.rules.includes("fedtrustx");
  fill($("hospitals"), run.sites.map((site) => {
    const row = scored.get(site.id);
    const state = row ? standing(row, run.thresholds) : null;
    const pill = el("span", { class: "pill " + (state ? state.key : "none"), text: state ? state.text : chosen ? "Not scored yet" : "Not scored" });
    return el("div", { class: "card" }, el("div", { class: "hospital" },
      el("div", { class: "hospital-top" },
        el("div", null, el("h4", { text: hospital(site.id) }), el("small", { text: fmt.count(site.records) + " training records, " + (site.faulty ? "faulty" : "honest") })), pill),
      el("dl", { class: "pairs" },
        el("div", null, el("dt", { text: "AUC on its test patients" }), el("dd", { text: row ? fmt.num(row.auc, 3) : "n/a" })),
        el("div", null, el("dt", { text: "Reputation" }), el("dd", { text: row ? fmt.percent(row.reputation) : "n/a" }))),
      progress(row ? row.reputation : 0)));
  }));
  fill($("fed-lines"),
    el("span", null, icon("shield-check"), "Hospitals send model updates, never records"),
    el("span", null, icon("database"), "One local pass per round, in batches of 32"),
    el("span", null, icon("users"), plural(count, "hospital") + ", " + (run.faulty.length ? run.faulty.length + " faulty (outlined in red)" : "none faulty")));
}
