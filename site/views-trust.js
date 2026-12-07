// The Trust Management view and the hospital half of the Explainability view.
import { drawReputation, reputationLegend } from "./charts.js";
import { el, empty, fill, fmt, hospital, icon, plural, progress, standing, table, trustOf } from "./ui.js";

const $ = (id) => document.getElementById(id);

// Why there is nothing to show: [title, text].
function missing(run) {
  if (!run) return ["Nothing has run yet", "Press Run to train the model in your browser."];
  if (!run.settings.rules.includes("fedtrustx")) return ["FedTrustX is not part of this run", "Tick FedTrustX in the run settings and run again."];
  return ["FedTrustX has not finished yet", "Its decisions appear when its run ends."];
}

function stat(iconName, label, value, note) {
  return el("div", { class: "card" }, el("div", { class: "card-pad stat" }, icon(iconName), el("p", { text: label }), el("b", { text: value }), el("small", { text: note })));
}

function history(site) {
  if (!site.quarantined_at) return "never quarantined";
  return "quarantined in round " + site.quarantined_at + (site.quarantined_now ? "" : ", released later");
}

export function renderTrust(run) {
  const trust = trustOf(run);
  const graph = $("trust-graph");
  if (!trust) {
    const [title, text] = missing(run);
    graph.removeAttribute("aria-label");
    fill(graph, empty("shield-check", title, text));
    fill($("trust-list"), el("div", { class: "box" }, el("p", { text: title + ". " + text })));
    fill($("trust-stats"));
    fill($("audit"), empty("table-2", title, text));
    return;
  }
  const count = trust.sites.length;
  const faulty = trust.sites.filter((site) => site.faulty).length;
  const honest = count - faulty;
  const nodes = trust.sites.map((site, i) => {
    const angle = (i / count) * 2 * Math.PI - Math.PI / 2;
    const state = standing(site, run.thresholds);
    const style = "--x: " + (50 + 38 * Math.cos(angle)).toFixed(2) + "%; --y: " + (50 + 33 * Math.sin(angle)).toFixed(2) + "%";
    return el("div", { class: "trust-node", style: style }, el("span", { class: "trust-dot " + state.key }, icon(state.icon)),
      el("b", { text: hospital(site.id) }), el("small", { text: fmt.percent(site.reputation) + (site.faulty ? ", faulty" : "") }));
  });
  const shutOut = trust.sites.filter((site) => site.quarantined_now).length;
  graph.setAttribute("aria-label", plural(count, "hospital") + " around the aggregator, " + (shutOut ? shutOut + " in quarantine" : "none in quarantine") + " at the end of the run");
  fill(graph, el("div", { class: "hub" }, icon("git-merge"), el("b", { text: "FedTrustX aggregator" }), el("small", { text: "weights by trust" })), nodes);

  fill($("trust-list"), trust.sites.map((site) => {
    const state = standing(site, run.thresholds);
    return el("div", { class: "box" },
      el("div", { class: "box-row" },
        el("div", null, el("b", { text: hospital(site.id) }), el("small", { text: (site.faulty ? "Faulty, " : "Honest, ") + history(site) })),
        el("span", { class: "pill " + state.key, text: fmt.percent(site.reputation) })),
      progress(site.reputation));
  }));

  const caught = trust.sites.filter((site) => site.faulty && site.quarantined_at).map((site) => site.quarantined_at);
  const idle = trust.rounds - trust.rounds_with_evidence;
  fill($("trust-stats"),
    stat("shield-x", "Faulty hospitals quarantined", faulty ? trust.faulty_quarantined + " of " + faulty : "none to find",
      !faulty ? "No hospital was faulty in this run." : caught.length ? "The first in round " + Math.min(...caught) + "." : "None of them was caught."),
    stat("triangle-alert", "Honest hospitals quarantined", String(trust.honest_quarantined), "Out of " + plural(honest, "honest hospital") + "."),
    stat("scale", "Rounds with trust evidence", trust.rounds_with_evidence + " of " + trust.rounds,
      idle ? "The other " + idle + " were median steps." : "Trust was used in every round."));

  const records = new Map(run.sites.map((site) => [site.id, site.records]));
  fill($("audit"), table(
    ["Hospital", "Role", "#Training records", "#Agreement with the others", "#Reputation at the end", "Quarantined", "#Average weight", "#Share of records", "#AUC on its test patients"],
    trust.sites.map((site) => [
      hospital(site.id),
      el("span", { class: "pill " + (site.faulty ? "bad" : "soft"), text: site.faulty ? "faulty" : "honest" }),
      fmt.count(records.get(site.id)),
      fmt.signed(site.agreement, 2),
      fmt.num(site.reputation, 2),
      site.quarantined_at ? "round " + site.quarantined_at + (site.quarantined_now ? "" : ", released later") : "no",
      fmt.percent(site.weight_share),
      fmt.percent(site.sample_share),
      fmt.num(site.auc, 3),
    ])));
}

// Reputation over the rounds: the line chart and the grid of cells under it.
export function renderReputation(run) {
  const trust = trustOf(run);
  drawReputation($("reputation-chart"), run, trust);
  reputationLegend($("reputation-legend"), trust);
  const heat = $("heat");
  const note = $("reputation-note");
  if (!trust) {
    const [title, text] = missing(run);
    heat.removeAttribute("style");
    fill(heat);
    note.textContent = title + ". " + text;
    return;
  }
  const rounds = trust.rounds;
  heat.setAttribute("style", "--n: " + rounds);
  const cells = [el("span")];
  for (let round = 1; round <= rounds; round++) cells.push(el("em", { text: round % 5 === 0 ? String(round) : "" }));
  trust.sites.forEach((site, i) => {
    cells.push(el("span", { title: hospital(site.id) }, el("span", { class: "long", text: hospital(site.id) }), el("span", { class: "short", text: "H" + (site.id + 1) })));
    const changes = trust.timeline.events.filter((event) => event.site === site.id);
    let inside = false;
    for (let round = 1; round <= rounds; round++) {
      for (const event of changes) if (event.round === round) inside = event.kind === "quarantined";
      const value = trust.timeline.reputation[i][round - 1];
      cells.push(el("i", {
        class: inside ? "q" : null,
        style: "--a: " + (0.08 + 0.82 * (value || 0)).toFixed(2),
        title: hospital(site.id) + ", round " + round + ": reputation " + fmt.num(value, 2) + (inside ? ", in quarantine" : ""),
      }));
    }
  });
  fill(heat, cells);
  note.textContent = "Each row is a hospital and each cell a round. A brighter cell is a higher reputation; a red cell is a round spent in quarantine.";
}
