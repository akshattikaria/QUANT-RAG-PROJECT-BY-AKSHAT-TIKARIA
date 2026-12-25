// Runs the project's Python inside the visitor's browser. This worker never receives an API key.
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.3/full/";
const MODULES = ["agent", "reviewer", "retriever", "code_policy", "sandbox", "sandbox_worker", "browser_agent"];

async function read(path) {
  const response = await fetch(new URL(path, import.meta.url));
  if (!response.ok) throw new Error("A demo file is missing");
  return new Uint8Array(await response.arrayBuffer());
}

async function start() {
  const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
  const [python, manifest, ...sources] = await Promise.all([
    loadPyodide({ indexURL: PYODIDE }), read("datasets/manifest.json"), ...MODULES.map((name) => read(name + ".py")),
  ]);
  const files = JSON.parse(new TextDecoder().decode(manifest)).datasets.map((dataset) => dataset.file);
  const [datasets] = await Promise.all([
    Promise.all(files.map((file) => read("datasets/" + file))),
    python.loadPackage(["pandas", "pyarrow", "tzdata"], { messageCallback() {} }),
  ]);
  python.FS.mkdirTree("/app");
  python.FS.mkdirTree("/datasets");
  MODULES.forEach((name, index) => python.FS.writeFile("/app/" + name + ".py", sources[index]));
  python.FS.writeFile("/datasets/manifest.json", manifest);
  files.forEach((file, index) => python.FS.writeFile("/datasets/" + file, datasets[index]));
  return python.runPython(`
import sys
from pathlib import Path
sys.path.insert(0, "/app")
import browser_agent
browser_agent.install_stand_ins()
browser_agent.install_time_zones()
_agent = browser_agent.BrowserAgent(Path("/datasets"))
lambda request: browser_agent.handle(_agent, request)
`);
}

const ready = start();
ready.then(() => self.postMessage({ id: 0, ok: true }), () => self.postMessage({ id: 0, ok: false }));

self.onmessage = async ({ data }) => {
  try {
    const handle = await ready;
    self.postMessage({ id: data.id, ok: true, value: JSON.parse(handle(JSON.stringify(data.request))) });
  } catch {
    self.postMessage({ id: data.id, ok: false });
  }
};
