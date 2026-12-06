// Runs the Python simulator off the main thread, so the page stays responsive while it trains.
// Pyodide needs a module worker; it is loaded from the jsDelivr CDN.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

// The modules of the package that the simulator needs, fetched from src/fedtrustx of this site.
// torch_model.py is left out because PyTorch does not run in the browser.
const MODULES = ["__init__.py", "aggregation.py", "attacks.py", "data.py", "metrics.py", "numpy_model.py", "simulation.py"];
let loading = null;

function say(text) {
  self.postMessage({ type: "status", text: text });
}

async function fetchText(url) {
  const response = await fetch(url, { cache: "no-cache" });
  if (!response.ok) throw new Error("could not load " + url + " (HTTP " + response.status + ")");
  return response.text();
}

async function load() {
  say("Loading Python ...");
  const pyodide = await loadPyodide();
  say("Loading NumPy ...");
  await pyodide.loadPackage("numpy");
  say("Loading the project code ...");
  const base = new URL("../src/fedtrustx/", import.meta.url);
  const sources = await Promise.all(MODULES.map((name) => fetchText(new URL(name, base))));
  const demo = await fetchText(new URL("./demo.py", import.meta.url));
  pyodide.FS.mkdirTree("/project/fedtrustx");
  MODULES.forEach((name, i) => pyodide.FS.writeFile("/project/fedtrustx/" + name, sources[i]));
  pyodide.FS.writeFile("/project/fedtrustx_demo.py", demo);
  pyodide.runPython("import importlib, sys\nsys.path.insert(0, '/project')\nimportlib.invalidate_caches()\nimport fedtrustx_demo");
  return pyodide;
}

self.onmessage = async (message) => {
  if (!message.data || message.data.type !== "run") return;
  try {
    if (!loading) loading = load();
    const pyodide = await loading;
    say("Running ...");
    const started = performance.now();
    const run = pyodide.runPython("fedtrustx_demo.run_json");
    try {
      run(JSON.stringify(message.data.settings), (text) => self.postMessage({ type: "event", event: JSON.parse(text) }));
    } finally {
      run.destroy();
    }
    self.postMessage({ type: "finished", seconds: (performance.now() - started) / 1000 });
  } catch (error) {
    loading = null;
    const text = String(error && error.message ? error.message : error).trim().split("\n").pop();
    self.postMessage({ type: "failed", message: text });
  }
};
