// Charts drawn as plain SVG. One SVG unit is one CSS pixel, so labels keep their size on a narrow screen.
import { RULES, el, hospital, svg } from "./ui.js";

const PAD = { left: 48, right: 16, top: 16, bottom: 42 };

// data-max on the svg lets a chart in a narrow column grow taller than the default.
function frame(node, maxHeight) {
  const width = Math.max(300, Math.round(node.clientWidth || 720));
  const limit = Number(node.dataset.max) || maxHeight;
  const height = Math.round(Math.min(limit, Math.max(230, width * 0.62)));
  node.setAttribute("viewBox", "0 0 " + width + " " + height);
  node.replaceChildren();
  return { width, height, plotWidth: width - PAD.left - PAD.right, plotHeight: height - PAD.top - PAD.bottom };
}

function axes(node, box, rounds, ticks, low, high, yTitle, digits) {
  const x = (round) => PAD.left + box.plotWidth * (round / rounds);
  const y = (value) => PAD.top + box.plotHeight * (1 - (value - low) / (high - low));
  for (const tick of ticks) {
    node.append(svg("line", { class: "gridline", x1: PAD.left, x2: box.width - PAD.right, y1: y(tick), y2: y(tick) }));
    node.append(svg("text", { x: PAD.left - 8, y: y(tick) + 4, "text-anchor": "end" }, tick.toFixed(digits)));
  }
  const step = rounds <= 20 ? 5 : 10;
  for (let round = 0; round <= rounds; round += step) {
    node.append(svg("text", { x: x(round), y: PAD.top + box.plotHeight + 18, "text-anchor": "middle" }, String(round)));
  }
  node.append(svg("line", { class: "axis", x1: PAD.left, x2: box.width - PAD.right, y1: y(low), y2: y(low) }));
  node.append(svg("text", { x: PAD.left + box.plotWidth / 2, y: box.height - 6, "text-anchor": "middle" }, "Round"));
  const middle = PAD.top + box.plotHeight / 2;
  node.append(svg("text", { x: 12, y: middle, "text-anchor": "middle", transform: "rotate(-90 12 " + middle + ")" }, yTitle));
  return { x, y };
}

function path(points, x, y) {
  return points.map((point, i) => (i ? "L" : "M") + x(point[0]).toFixed(1) + " " + y(point[1]).toFixed(1)).join(" ");
}

// AUC of every rule after each evaluated round.
export function drawRounds(node, run) {
  const box = frame(node, 340);
  const rounds = run ? run.settings.rounds : 30;
  let low = 0.4;
  if (run) {
    for (const name in run.series) {
      for (const point of run.series[name]) if (point.auc !== null && point.auc < 0.4) low = 0;
    }
  }
  const ticks = low === 0 ? [0, 0.25, 0.5, 0.75, 1] : [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
  const { x, y } = axes(node, box, rounds, ticks, low, 1, "AUC", low === 0 ? 2 : 1);
  if (!run) return;
  // FedTrustX goes down first, so a dashed line that runs on top of it stays visible.
  const rules = run.settings.rules;
  const order = rules.filter((name) => name === "fedtrustx").concat(rules.filter((name) => name !== "fedtrustx"));
  for (const name of order) {
    const points = run.series[name].filter((point) => point.auc !== null).map((point) => [point.round, point.auc]);
    if (!points.length) continue;
    const colour = "var(--rule-" + name + ")";
    const line = { d: path(points, x, y), fill: "none", style: "stroke: " + colour, "stroke-width": name === "fedtrustx" ? 3 : 2, "stroke-linejoin": "round", "stroke-linecap": "round" };
    if (name === "fedtrustx") line.class = "ours";
    if (RULES[name].dash) line["stroke-dasharray"] = RULES[name].dash;
    const drawn = svg("path", line);
    drawn.append(svg("title", null, RULES[name].label));
    node.append(drawn);
    const last = points[points.length - 1];
    node.append(svg("circle", { cx: x(last[0]), cy: y(last[1]), r: 3.5, style: "fill: " + colour }));
  }
}

// The legend that goes with drawRounds.
export function rulesLegend(node, run) {
  const names = run ? run.settings.rules : Object.keys(RULES);
  node.replaceChildren(...names.map((name) => el("span", null,
    el("i", { class: RULES[name].dash ? "dashed" : null, style: "--c: var(--rule-" + name + ")" }), RULES[name].label)));
}

// Reputation of every hospital after each round, with the two thresholds of the rule.
export function drawReputation(node, run, trust) {
  const box = frame(node, 320);
  const rounds = trust ? trust.rounds : run ? run.settings.rounds : 30;
  const { x, y } = axes(node, box, rounds, [0, 0.25, 0.5, 0.75, 1], 0, 1, "Reputation", 2);
  if (!trust) return;
  const timeline = trust.timeline;
  const slot = box.plotWidth / rounds;
  timeline.evidence.forEach((used, i) => {
    if (!used) node.append(svg("rect", { class: "shade", x: x(i + 1) - slot / 2, y: PAD.top, width: slot, height: box.plotHeight }));
  });
  for (const [value, label] of [[run.thresholds.quarantine, "quarantined below"], [run.thresholds.release, "released from"]]) {
    node.append(svg("line", { class: "limit", x1: PAD.left, x2: box.width - PAD.right, y1: y(value), y2: y(value) }));
    node.append(svg("text", { x: box.width - PAD.right - 4, y: y(value) - 5, "text-anchor": "end" }, label + " " + value));
  }
  // Honest hospitals first, faulty ones on top.
  const order = trust.sites.map((site, i) => i).sort((a, b) => Number(trust.sites[a].faulty) - Number(trust.sites[b].faulty));
  for (const i of order) {
    const site = trust.sites[i];
    const points = timeline.reputation[i].map((value, k) => [k + 1, value]).filter((point) => point[1] !== null);
    if (!points.length) continue;
    const line = { d: path(points, x, y), fill: "none", "stroke-width": site.faulty ? 2.5 : 1.5, "stroke-linejoin": "round",
      style: "stroke: " + (site.faulty ? "var(--bad)" : "var(--rule-fedtrustx)") + (site.faulty ? "" : "; opacity: 0.75") };
    if (site.faulty) line["stroke-dasharray"] = "6 4";
    const drawn = svg("path", line);
    drawn.append(svg("title", null, hospital(site.id) + (site.faulty ? " (faulty)" : " (honest)")));
    node.append(drawn);
  }
}

export function reputationLegend(node, trust) {
  if (!trust) return node.replaceChildren();
  const parts = [el("span", null, el("i", { style: "--c: var(--rule-fedtrustx)" }), "Honest hospital")];
  if (trust.sites.some((site) => site.faulty)) parts.push(el("span", null, el("i", { class: "dashed", style: "--c: var(--bad)" }), "Faulty hospital"));
  if (trust.timeline.evidence.some((used) => !used)) parts.push(el("span", null, el("i", { style: "--c: var(--chart-grid); height: 10px" }), "Round without evidence (median step)"));
  node.replaceChildren(...parts);
}
