// Small helpers shared by the views. Everything reaches the page as text or as nodes, never as HTML.
const SVG_NS = "http://www.w3.org/2000/svg";

// The aggregation rules in the order the site lists them. The dash pattern keeps the chart lines
// apart for readers who cannot tell the colours apart.
export const RULES = {
  fedavg: { label: "FedAvg", dash: "6 4" },
  median: { label: "Coordinate-wise median", dash: "2 4" },
  multi_krum: { label: "Multi-Krum", dash: "9 3 2 3" },
  fedtrustx: { label: "FedTrustX", dash: "" },
};

export function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const key in props || {}) {
    const value = props[key];
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child !== undefined && child !== null && child !== false) node.append(child);
  }
  return node;
}

export function svg(name, attributes, text) {
  const node = document.createElementNS(SVG_NS, name);
  for (const key in attributes || {}) node.setAttribute(key, attributes[key]);
  if (text !== undefined) node.textContent = text;
  return node;
}

// An icon from the sprite at the top of index.html.
export function icon(name, size) {
  const node = svg("svg", { class: "icon", "aria-hidden": "true" });
  if (size) node.setAttribute("style", "--i: " + size + "px");
  node.append(svg("use", { href: "#i-" + name }));
  return node;
}

export function fill(node, ...children) {
  node.replaceChildren(...children.flat(Infinity).filter((child) => child !== undefined && child !== null && child !== false));
  return node;
}

export const fmt = {
  num(value, digits) {
    return value === null || value === undefined ? "n/a" : Number(value).toFixed(digits);
  },
  percent(value) {
    return value === null || value === undefined ? "n/a" : Math.round(value * 100) + "%";
  },
  count(value) {
    return Number(value).toLocaleString("en-US");
  },
  signed(value, digits) {
    if (value === null || value === undefined) return "n/a";
    const text = Math.abs(value).toFixed(digits);
    return (value > 0 ? "+" : value < 0 ? "\u2212" : "") + text;
  },
};

export function plural(count, word) {
  return count + " " + word + (count === 1 ? "" : "s");
}

export function hospital(id) {
  return "Hospital " + (id + 1);
}

// A bar that is filled to the given share (0 to 1).
export function progress(share, className) {
  const width = Math.max(0, Math.min(1, Number(share) || 0)) * 100;
  return el("div", { class: className || "progress" }, el("span", { style: "width: " + width.toFixed(1) + "%" }));
}

export function empty(iconName, title, text) {
  return el("div", { class: "empty" }, el("div", null, icon(iconName), el("b", { text: title }), el("p", { text: text })));
}

// head: column titles; a title that starts with "#" marks a column of numbers.
// rows: arrays of strings or nodes; row.highlight marks the FedTrustX row.
export function table(head, rows) {
  const numeric = head.map((title) => title.startsWith("#"));
  const node = el("table");
  const headRow = node.createTHead().insertRow();
  head.forEach((title, i) => {
    headRow.append(el("th", { scope: "col", class: numeric[i] ? "num" : null, text: numeric[i] ? title.slice(1) : title }));
  });
  const body = node.createTBody();
  for (const cells of rows) {
    const row = body.insertRow();
    if (cells.highlight) row.className = "ours";
    cells.forEach((value, i) => {
      const cell = row.insertCell();
      if (numeric[i]) cell.className = "num";
      cell.append(value);
    });
  }
  return el("div", { class: "table-scroll" }, node);
}

// The result of one rule in a run, or undefined while it has not finished.
export function resultOf(run, rule) {
  return run ? run.done.find((item) => item.rule === rule) : undefined;
}

export function trustOf(run) {
  const result = resultOf(run, "fedtrustx");
  return result ? result.trust : undefined;
}

// How FedTrustX stands towards one hospital at the end of the run.
export function standing(site, thresholds) {
  if (site.quarantined_now || site.reputation < thresholds.quarantine) return { key: "bad", text: "Quarantined", icon: "shield-x" };
  if (site.reputation < thresholds.release) return { key: "warn", text: "Low reputation", icon: "triangle-alert" };
  return { key: "good", text: "Trusted", icon: "shield-check" };
}
