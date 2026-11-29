"use strict";

const $ = (id) => document.getElementById(id);
const SVG_NS = "http://www.w3.org/2000/svg";
const state = { catalog: null, result: null, history: [], busy: false, playing: false,
  time: 0, maxTime: 1, selectedNode: null, positions: [], page: 0, pageSize: 7,
  frame: 0, lastFrame: 0, lastDraw: 0, lastSlot: -1, toastTimer: 0, mapWidth: 760, mapHeight: 350,
  view: "inference", dataset: null, focusIndex: 0, focusCursor: 0, lastFocus: -1, progressRequest: 0 };
const strategyText = {
  LRU: "Evict the least recently used image.",
  LFU: "Evict the least frequently accessed image.",
  FIFO: "Evict the image admitted earliest.",
  GDSF: "Balance frequency, size, and download cost."
};
const shortMethod = { Agent: "CHES", Greedy_latency: "Greedy latency", Image_priority: "Image priority",
  Least_load: "Least load", Greedy_resources: "Greedy resources", Random: "Random" };
const generatedDatasets = new Map();
const focusMode = () => $("playback-style").value === "focus";
const number = (n, digits = 0) => Number.isFinite(n) ? n.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }) : "—";
const radio = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const currentRun = () => state.catalog?.runs.find((r) => r.id === $("run-select").value);
function node(tag, attrs = {}, text = null) {
  const element = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== null) element.textContent = text;
  return element;
}
function svg(tag, attrs = {}, text = null) {
  const element = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
  if (text !== null) element.textContent = text;
  return element;
}
function icon(id) {
  const element = svg("svg"); element.append(svg("use", { href: `#i-${id}` })); return element;
}
function showError(message) { $("error-notice").textContent = message; $("error-notice").hidden = false; }
function toast(message) {
  clearTimeout(state.toastTimer); $("toast").textContent = message; $("toast").hidden = false;
  state.toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
}
async function request(url, options = {}) {
  let response;
  try { response = await fetch(url, { ...options, signal: AbortSignal.timeout(30000) }); }
  catch (error) {
    if (error.name === "TimeoutError") throw error;
    throw new Error("Could not reach the local engine. Start python3 inference.py and check the terminal.");
  }
  let data;
  try { data = await response.json(); } catch { throw new Error("The local server returned an unreadable response."); }
  if (!response.ok) throw new Error(data.error || "The request could not be completed.");
  return data;
}
function settings() {
  const value = { run: $("run-select").value, method: $("method-select").value,
    policy: radio("policy"), disk: radio("disk"), source: radio("source"),
    seed: Number($("seed-select").value), split: $("split-select").value,
    trace: Number($("trace-input").value), tasks: Number($("tasks-input").value),
    checkpoint: "best", compare: $("compare-toggle").checked, baseline_method: $("baseline-select").value };
  if (state.dataset && value.source === "live") value.dataset = state.dataset.id;
  return value;
}
function settingsDiffer() {
  if (!state.result) return false;
  const a = settings(), b = state.result.settings;
  const keys = a.source === "replay" ? ["run", "method", "policy", "disk", "source", "compare", "baseline_method"] : Object.keys(a);
  return keys.some((key) => a[key] !== b[key]);
}
function updateConfiguration(runChanged = false) {
  const run = currentRun();
  if (!run) return;
  const source = radio("source"), method = $("method-select").value;
  const replay = source === "replay", learned = method === "Agent";
  const early = $("model-stage").value === "early" && learned;
  if (runChanged) {
    $("seed-select").replaceChildren(...run.seeds.map((seed) => node("option", { value: seed }, `Seed ${seed}`)));
  }
  if (replay) {
    $("seed-select").value = String(run.configs[0][2]);
    $("trace-input").value = "0"; $("split-select").value = "test"; $("checkpoint-select").value = "best";
  }
  for (const id of ["seed-select", "split-select", "trace-input", "tasks-input", "checkpoint-select"]) {
    $(id).disabled = early || replay || state.busy || (state.dataset && ["split-select", "trace-input", "tasks-input"].includes(id)) || (!learned && ["seed-select", "checkpoint-select"].includes(id));
  }
  $("source-field").disabled = early || state.busy || Boolean(state.dataset);
  $("strategy-description").textContent = strategyText[radio("policy")];
  const fraction = state.catalog.disks[radio("disk")];
  $("capacity-label").textContent = `${fraction * 100}% of image catalog`;
  $("capacity-fill").style.width = `${fraction * 100}%`;
  const catalogSize = state.result?.primary.replay.images.reduce((sum, image) => sum + image.size, 0);
  $("capacity-value").textContent = catalogSize ? `${number(catalogSize * fraction, 1)} GB / node` : "— GB / node";
  $("run-meta").textContent = early ? "Same experiment · saved validation only" : `Report experiment · ${number(run.episodes)} episodes`;
  $("architecture").replaceChildren(icon(learned ? "chip" : "bolt"), node("span", {}, learned ? "CNN + GRU · Discrete SAC" : "Heuristic · shared feasibility constraints"));
  $("source-description").textContent = replay ? "Explore a recorded run of the trained model." : "Schedule a fresh trace with the local simulator.";
  $("advanced-description").textContent = replay ? "Recorded runs use test trace 0 and the first model seed." : "Greedy action selection. Task limit caps the selected trace.";
  $("compare-toggle").disabled = early || method === $("baseline-select").value || state.busy;
  $("baseline-select").disabled = early || !$("compare-toggle").checked || state.busy;
  const selectionExists = run.replays.some(([m, p, d]) => m === method && p === radio("policy") && d === radio("disk"));
  const modelExists = run.configs.some(([p, d, s]) => p === radio("policy") && d === radio("disk") && s === Number($("seed-select").value));
  let message, warning = false, available = true;
  if (early) {
    message = "Early validation metrics are available. Its task replay and weights were not retained.";
  } else if (replay) {
    message = run.checkpoint ? "Recorded decisions from the trained policy. Ready to explore." : "Replay ready. Restore models.pkl to enable fresh learned inference.";
    if (!selectionExists) { message = "This configuration has no recorded replay. Choose a different run or live inference."; available = false; warning = true; }
  } else if (!state.catalog.live_available) {
    message = "Install requirements.txt to enable live inference."; available = false; warning = true;
  } else if (learned && !run.checkpoint) {
    message = "Learned weights are missing. Place models.pkl in this run’s folder, then refresh. Recorded replay is available.";
    warning = true; available = false;
  } else if (learned && !modelExists) {
    message = "No checkpoint matches this strategy, size, and seed."; warning = true; available = false;
  } else {
    message = learned ? "Matching trained actor available. Ready for local inference." : "Ready to schedule a fresh trace with this baseline.";
  }
  $("availability").classList.toggle("warning", warning);
  $("availability").lastElementChild.textContent = message;
  $("run-button").disabled = !available || state.busy;
  if (!state.busy) $("run-label").textContent = early ? "View early snapshot" : replay ? "Load replay" : "Run inference";
  $("run-caption").textContent = early ? "Saved evidence. No training required." : replay ? "Reproducible decisions. Every time." : "Inference only. No training or weight updates.";
  $("generated-workload").hidden = !state.dataset;
  if (state.dataset) {
    $("generated-workload-name").textContent = state.dataset.dataset.name;
    $("generated-workload-summary").textContent = `${state.dataset.dataset.summary.tasks} requests · custom test workload`;
  }
  $("pending-tag").hidden = !settingsDiffer();
}

async function runInference(event) {
  event?.preventDefault();
  if (state.busy || !currentRun() || !$("configuration-form").reportValidity()) return;
  if ($("model-stage").value === "early" && $("method-select").value === "Agent") { switchView("progress"); return; }
  switchView("inference");
  setPlaying(false);
  $("error-notice").hidden = true;
  state.busy = true;
  const runSettings = settings();
  setBusy(true);
  $("notice").hidden = false;
  $("notice").textContent = runSettings.source === "live" ? "Preparing local inference…" : "Loading recorded decisions…";
  try {
    let job = await request("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(runSettings) });
    while (job.status === "running") {
      $("notice").textContent = job.message || "Running local inference…";
      await new Promise((resolve) => setTimeout(resolve, 700));
      job = await request(`/api/jobs/${encodeURIComponent(job.id)}`);
    }
    if (job.status !== "complete") throw new Error(job.error || "This inference run could not be completed.");
    loadResult(job.result);
    state.history.unshift({ result: job.result, at: new Date() });
    state.history = state.history.slice(0, 8);
    document.querySelector(".history-dot").hidden = false;
  } catch (error) {
    showError(error.name === "TimeoutError" ? "The local server took too long to respond. Check the terminal before trying again." : error.message);
  } finally {
    state.busy = false;
    $("notice").hidden = true;
    setBusy(false);
  }
}
function setBusy(busy) {
  for (const element of $("configuration-form").elements) element.disabled = busy;
  $("run-select").disabled = busy; $("method-select").disabled = busy;
  const use = $("run-button").querySelector("use");
  use.setAttribute("href", busy ? "#i-reset" : "#i-play");
  $("run-button").querySelector("svg").classList.toggle("spinning", busy);
  if (busy) $("run-label").textContent = "Working…";
  window.testDataStudio?.setBusy(busy);
  updateConfiguration();
}
function syncSettings(value) {
  $("model-stage").value = "best";
  // History restores the exact server-owned workload rather than the currently
  // selected generator preview. The browser retains these small previews.
  state.dataset = value.dataset ? generatedDatasets.get(value.dataset) || null : null;
  $("run-select").value = value.run;
  updateConfiguration(true);
  $("method-select").value = value.method;
  for (const name of ["policy", "disk", "source"]) document.querySelector(`input[name="${name}"][value="${value[name]}"]`).checked = true;
  for (const [id, key] of [["seed-select", "seed"], ["split-select", "split"], ["trace-input", "trace"], ["tasks-input", "tasks"], ["checkpoint-select", "checkpoint"]]) $(id).value = String(value[key]);
  $("compare-toggle").checked = value.compare;
  $("baseline-select").value = value.baseline_method || "Greedy_latency";
  updateConfiguration();
}
function loadResult(result) {
  state.result = result; state.selectedNode = null; state.page = 0; state.lastSlot = -1; state.lastFocus = -1;
  const replay = result.primary.replay, metrics = result.primary.metrics, s = result.settings;
  state.maxTime = Math.max(replay.slots, ...replay.tasks.map((t) => t[9] || t[1]));
  state.focusIndex = 0; state.focusCursor = 0; state.time = replay.tasks[0][1];
  $("timeline").disabled = false;
  $("play-button").disabled = false; $("reset-button").disabled = false;
  $("export-button").disabled = state.view !== "inference"; $("csv-button").disabled = false;
  $("result-title").textContent = `${shortMethod[s.method]} / ${s.policy} / ${s.disk.charAt(0).toUpperCase() + s.disk.slice(1)}`;
  $("result-mode").textContent = result.source === "replay" ? "RECORDED" : "LIVE RESULT";
  $("result-trace").textContent = `${replay.trace} · ${number(metrics.tasks)} tasks`;
  $("map-status-label").textContent = result.source === "replay" ? "RECORDED ENVIRONMENT" : "FRESH INFERENCE RESULT";
  $("cpu-count").textContent = replay.nodes.filter((n) => !n.gpu).length;
  $("gpu-count").textContent = replay.nodes.filter((n) => n.gpu).length;
  $("primary-legend").textContent = shortMethod[s.method];
  $("baseline-legend").hidden = !result.baseline;
  if (result.baseline) $("baseline-legend").replaceChildren(node("i", { class: "gray-line-key" }), document.createTextNode(shortMethod[result.baseline.replay.method]));
  $("footer-provenance").textContent = result.source === "replay" ? "Recorded decisions · metrics cover the full replay" : `${result.device} · ${number(result.duration_seconds, 2)}s including compilation · metrics cover the full run`;
  configureTimeline(); renderMetrics(); renderTopology(); renderLatencyChart(); drawTimeline(true);
  updateConfiguration();
}
function renderMetrics() {
  const { primary, baseline } = state.result, m = primary.metrics;
  $("metric-latency").textContent = number(m.avg_latency, 3);
  $("metric-completion").textContent = number(m.completion * 100, 1);
  $("metric-hit").textContent = number(m.hit_rate * 100, 1);
  $("metric-evictions").textContent = number(m.evictions);
  $("completion-progress").style.width = `${m.completion * 100}%`;
  $("hit-progress").style.width = `${m.hit_rate * 100}%`;
  $("completion-foot").textContent = `${number(Math.round(m.completion * m.tasks))} of ${number(m.tasks)} tasks on time`;
  $("hit-foot").textContent = `${number(m.downloads)} image downloads`;
  $("evictions-foot").textContent = `${number(m.dl_gb, 1)} GB pulled across the cluster`;
  const foot = $("latency-foot"); foot.className = "metric-foot";
  if (baseline && baseline.metrics.avg_latency > 0) {
    const change = (baseline.metrics.avg_latency - m.avg_latency) / baseline.metrics.avg_latency * 100;
    const comparison = shortMethod[baseline.replay.method];
    foot.textContent = `${change >= 0 ? "↓" : "↑"} ${number(Math.abs(change), 1)}% ${change >= 0 ? "lower" : "higher"} vs ${comparison}`;
    foot.classList.add(change >= 0 ? "positive" : "negative");
  } else foot.textContent = "Mean request completion latency";
  const series = rollingLatency(primary.replay.tasks);
  const ymax = Math.max(1, ...series.map((p) => p[1]));
  const points = series.map((p, i) => `${i / Math.max(1, series.length - 1) * 100},${32 - p[1] / ymax * 28}`).join(" ");
  $("latency-spark").replaceChildren(svg("polyline", { points, stroke: "#3867ed", "stroke-width": 1.5, fill: "none" }));
}

function layoutNodes(nodes) {
  const width = state.mapWidth, height = state.mapHeight;
  const points = nodes.map((n) => ({ x: 37 + n.x / 100 * (width - 74), y: 65 + n.y / 100 * (height - 129) }));
  // Separate dense physical neighbours for readable labels; node ordering is unchanged.
  for (let iteration = 0; iteration < 90; iteration++) {
    for (let i = 0; i < points.length; i++) {
      for (let j = i + 1; j < points.length; j++) {
        let dx = points[j].x - points[i].x, dy = points[j].y - points[i].y;
        if (dx === 0 && dy === 0) { dx = 1; dy = 1; }
        const distance = Math.hypot(dx, dy);
        const minimum = width < 500 ? 62 : 61;
        if (distance < minimum) {
          const shift = (minimum - distance) * .5;
          points[i].x -= dx / distance * shift; points[i].y -= dy / distance * shift;
          points[j].x += dx / distance * shift; points[j].y += dy / distance * shift;
        }
      }
      points[i].x = Math.max(37, Math.min(width - 37, points[i].x));
      points[i].y = Math.max(65, Math.min(height - 64, points[i].y));
    }
  }
  return points;
}
function nodeName(index) {
  const nodes = state.result.primary.replay.nodes;
  const ordinal = nodes.slice(0, index + 1).filter((n) => n.gpu === nodes[index].gpu).length;
  return `${nodes[index].gpu ? "G" : "C"}${String(ordinal).padStart(2, "0")}`;
}
function renderTopology() {
  $("map-empty").setAttribute("hidden", "");
  const compact = window.matchMedia("(max-width: 700px)").matches;
  state.mapWidth = compact ? 440 : 760; state.mapHeight = compact ? 440 : 350;
  state.positions = layoutNodes(state.result.primary.replay.nodes);
  $("topology").setAttribute("viewBox", `0 0 ${state.mapWidth} ${state.mapHeight}`);
  $("topology").querySelector(":scope > rect").setAttribute("height", state.mapHeight);
  const nodes = state.result.primary.replay.nodes, positions = state.positions;
  const links = $("network-links"), groups = $("network-nodes"); links.replaceChildren(); groups.replaceChildren();
  const edges = new Set();
  positions.forEach((p, i) => {
    const nearest = positions.map((q, j) => ({ j, distance: Math.hypot(p.x - q.x, p.y - q.y) })).filter((q) => q.j !== i).sort((a, b) => a.distance - b.distance).slice(0, 3);
    for (const { j } of nearest) {
      const key = [i, j].sort((a, b) => a - b).join("-");
      if (edges.has(key)) continue; edges.add(key);
      links.append(svg("line", { x1: p.x, y1: p.y, x2: positions[j].x, y2: positions[j].y, class: "network-link" }));
    }
    const group = svg("g", { transform: `translate(${p.x} ${p.y})`, class: `node${nodes[i].gpu ? " gpu" : ""}`, tabindex: 0, role: "button", "aria-label": `${nodes[i].gpu ? "GPU" : "CPU"} node ${nodeName(i)}. Inspect node.`, "aria-pressed": "false", "data-node": i });
    group.append(svg("circle", { class: "activity-ring", r: 24, opacity: 0 }));
    group.append(nodes[i].gpu ? svg("polygon", { points: "-9,-16 9,-16 18,0 9,16 -9,16 -18,0", class: "node-body" }) : svg("rect", { x: -16, y: -16, width: 32, height: 32, rx: 8, class: "node-body" }));
    group.append(svg("rect", { x: -6, y: -6, width: 12, height: 12, rx: 2, class: "node-inner", fill: "none" }));
    group.append(svg("path", { d: "M-3 -9v3m6-3v3M-3 6v3m6-3v3M-9 -3h3m-3 6h3m12-6h3m-3 6h3", class: "node-inner" }));
    group.append(svg("text", { x: 0, y: 31, "text-anchor": "middle" }, nodeName(i)));
    group.append(svg("rect", { x: -10, y: 39, width: 20, height: 2, rx: 1, fill: "#263a54", stroke: "none" }));
    group.append(svg("rect", { x: -10, y: 39, width: 0, height: 2, rx: 1, class: "node-load" }));
    const select = () => { state.selectedNode = state.selectedNode === i ? null : i; state.page = 0; drawTimeline(true); };
    group.addEventListener("click", select);
    group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(); } });
    groups.append(group);
  });
}
function timelineSnapshot() {
  const replay = state.result.primary.replay;
  const nodes = replay.nodes.map(() => ({ cache: new Map(), active: 0, count: 0, last: null }));
  const visible = [];
  for (const [index, task] of replay.tasks.entries()) {
    if (focusMode() ? index > state.focusIndex : task[1] > state.time) break;
    visible.push(task);
    if (task[4] < 0) continue;
    const n = nodes[task[4]]; n.count++; n.last = task;
    for (const victim of task[6]) n.cache.delete(victim);
    if (task[5] === 3) n.cache.set(task[3], task[8]);
    if (task[9] !== null && task[9] > state.time) n.active++;
  }
  return { nodes, visible };
}
function drawTimeline(force = false) {
  if (!state.result) return;
  const snapshot = timelineSnapshot();
  const focused = focusMode(), task = state.result.primary.replay.tasks[state.focusIndex];
  const position = focused ? state.focusIndex : state.time;
  const maximum = focused ? Math.max(1, state.result.primary.replay.tasks.length - 1) : state.maxTime;
  $("timeline").value = String(position);
  $("timeline").style.background = `linear-gradient(to right, #789bf8 ${position / maximum * 100}%, #e8edf7 ${position / maximum * 100}%)`;
  $("current-slot").textContent = String(Math.floor(state.time)).padStart(3, "0");
  $("total-slots").textContent = String(Math.ceil(state.maxTime)).padStart(3, "0");
  $("visible-tasks").textContent = number(snapshot.visible.length);
  const groups = $("network-nodes").children;
  snapshot.nodes.forEach((n, i) => {
    const group = groups[i], active = focused ? task[4] === i : n.last && state.time - n.last[1] < 1.8;
    group.classList.toggle("selected", state.selectedNode === i);
    group.classList.toggle("focused", focused && task[4] === i);
    group.classList.toggle("hit", active && (focused ? task[5] === 1 : n.last[5] === 1));
    group.setAttribute("aria-pressed", String(state.selectedNode === i));
    group.querySelector(".activity-ring").setAttribute("opacity", active ? (focused ? .95 : Math.max(.2, 1 - (state.time - n.last[1]) / 2)) : 0);
    group.querySelector(".node-load").setAttribute("width", Math.min(20, n.active / 16 * 20));
  });
  renderPaths(snapshot.visible);
  renderSpotlight();
  renderInspector(snapshot);
  const cursor = $("chart-time-cursor");
  if (cursor) { const x = 38 + state.time / state.maxTime * 585; cursor.setAttribute("x1", x); cursor.setAttribute("x2", x); }
  if (force || Math.floor(state.time) !== state.lastSlot || (focused && state.focusIndex !== state.lastFocus)) {
    if (!force) state.page = 0;
    renderDecisionLog(snapshot); renderWorkload(snapshot);
    state.lastSlot = Math.floor(state.time);
    state.lastFocus = state.focusIndex;
  }
}
function renderPaths(visible) {
  const paths = $("task-paths"); paths.replaceChildren();
  const focused = focusMode();
  const candidates = focused ? [state.result.primary.replay.tasks[state.focusIndex]] : visible.slice(-6);
  for (const task of candidates) {
    if (!focused && (task[4] < 0 || state.time - task[1] > 1.5)) continue;
    const x = 37 + task[11] / 100 * (state.mapWidth - 74), y = 65 + task[12] / 100 * (state.mapHeight - 129);
    if (task[4] < 0) {
      paths.append(svg("circle", { cx: x, cy: y, r: 9, fill: "#c77272", "fill-opacity": .2, stroke: "#d28b8b" }), svg("text", { x: Math.max(55, Math.min(state.mapWidth - 70, x)), y: Math.max(48, y - 16), "text-anchor": "middle", class: "focus-map-label" }, `#${task[0]} · REJECTED`));
      continue;
    }
    const destination = state.positions[task[4]];
    const opacity = focused ? .95 : Math.max(0, 1 - (state.time - task[1]) / 1.5) * .5;
    const klass = task[5] === 1 ? " hit" : "";
    const cx = (x + destination.x) / 2, cy = Math.max(40, Math.min(y, destination.y) - 35);
    paths.append(svg("path", { d: `M${x},${y} Q${cx},${cy} ${destination.x},${destination.y}`, class: `task-path${klass}${focused ? " focused-path" : ""}`, opacity }));
    paths.append(svg("circle", { cx: x, cy: y, r: 2.5, class: `task-origin${klass}`, opacity }));
    if (focused) {
      const t = state.playing ? Math.min(1, (state.focusCursor % 1) / .65) : 1;
      const px = (1 - t) ** 2 * x + 2 * (1 - t) * t * cx + t ** 2 * destination.x;
      const py = (1 - t) ** 2 * y + 2 * (1 - t) * t * cy + t ** 2 * destination.y;
      paths.append(svg("circle", { cx: px, cy: py, r: 4.5, class: `task-origin${klass}` }), svg("circle", { cx: px, cy: py, r: 9, class: `task-origin${klass}`, opacity: .12 }));
      paths.append(svg("text", { x: Math.max(55, Math.min(state.mapWidth - 65, x)), y: Math.max(47, y - 12), "text-anchor": "middle", class: "focus-map-label" }, `#${String(task[0]).padStart(4, "0")} · ${task[2] ? "GPU" : "CPU"}`));
    }
  }
}
function configureTimeline() {
  if (!state.result) return;
  const focused = focusMode(), count = state.result.primary.replay.tasks.length;
  $("timeline").max = String(focused ? Math.max(0, count - 1) : state.maxTime);
  $("timeline").step = focused ? "1" : "0.1";
  $("timeline").setAttribute("aria-label", focused ? "Scheduling decision" : "Simulation time");
  $("timeline-mode-label").textContent = focused ? "DECISION TIMELINE" : "SIMULATION TIMELINE";
  $("decision-spotlight").hidden = !focused;
  $("playback-explanation").textContent = focused ? "Decision focus reveals one assignment at a time. 1× = one decision per second. Use the arrows to inspect individual requests." : "Cluster flow shows the simulation clock. 1× = one simulation slot per second. Up to six recent paths stay visible.";
}
function renderSpotlight() {
  const tasks = state.result.primary.replay.tasks, task = tasks[state.focusIndex];
  $("focus-request").textContent = `Request #${String(task[0]).padStart(4, "0")}`;
  const latency = task[9] === null ? task[13] - task[1] + 5 : task[9] - task[1];
  const evicted = task[6].length ? ` · ${task[6].length} image${task[6].length > 1 ? "s" : ""} evicted` : "";
  $("focus-detail").textContent = `Image ${task[3]} · ${number(latency, 3)} slots · ${task[10] ? "on time" : "deadline missed"}${evicted}`;
  $("focus-source").textContent = `${task[2] ? "GPU" : "CPU"} service`;
  $("focus-node").textContent = task[4] < 0 ? "Rejected" : `Node ${nodeName(task[4])}`;
  $("focus-outcome").className = `cache-badge ${["rejected", "hit", "coalesced", "miss"][task[5]]}`;
  $("focus-outcome").textContent = ["Rejected", "Cache hit", "Shared pull", "Cold pull"][task[5]];
  $("focus-index").textContent = `${number(state.focusIndex + 1)} / ${number(tasks.length)}`;
  $("previous-decision").disabled = state.focusIndex <= 0;
  $("next-decision").disabled = state.focusIndex >= tasks.length - 1;
}
function stepDecision(delta) {
  if (!state.result) return;
  setPlaying(false);
  state.focusIndex = Math.max(0, Math.min(state.result.primary.replay.tasks.length - 1, state.focusIndex + delta));
  state.focusCursor = state.focusIndex;
  state.time = state.result.primary.replay.tasks[state.focusIndex][1];
  state.page = 0; drawTimeline(true);
}
function renderInspector(snapshot) {
  const replay = state.result.primary.replay, selected = state.selectedNode;
  const inspected = selected === null ? snapshot.nodes : [snapshot.nodes[selected]];
  const cache = inspected.flatMap((n) => [...n.cache.entries()]);
  const used = cache.reduce((sum, [id]) => sum + replay.images[id].size, 0);
  const capacity = replay.capacity * inspected.length;
  const pulling = cache.filter(([, ready]) => ready > state.time);
  $("inspector-eyebrow").textContent = selected === null ? "CLUSTER OVERVIEW" : "NODE INSPECTOR";
  $("inspector-title").textContent = selected === null ? `${replay.nodes.length} edge nodes` : `${replay.nodes[selected].gpu ? "GPU" : "CPU"} node ${nodeName(selected)}`;
  $("inspector-description").textContent = selected === null ? "CPU + GPU fabric" : `${number(replay.capacity, 1)} GB disk · x ${replay.nodes[selected].x}, y ${replay.nodes[selected].y}`;
  $("clear-node").hidden = selected === null;
  $("inspector-active").textContent = number(inspected.reduce((sum, n) => sum + n.active, 0));
  $("inspector-images").textContent = number(cache.length);
  $("inspector-disk").textContent = `${number(used / capacity * 100, 1)}%`;
  const residentBlocks = Math.round((used - pulling.reduce((sum, [id]) => sum + replay.images[id].size, 0)) / capacity * 36);
  const usedBlocks = Math.min(36, Math.round(used / capacity * 36));
  $("disk-blocks").replaceChildren(...Array.from({ length: 36 }, (_, i) => node("i", { class: i < residentBlocks ? "resident" : i < usedBlocks ? "pulling" : "" })));
  $("inspector-note").textContent = selected === null ? "Select a node to inspect its workload and image cache at this point in time." : `${snapshot.nodes[selected].count} tasks placed · ${cache.length - pulling.length} images ready · ${pulling.length} pulls pending. Decision log filtered to this node.`;
}
function rollingLatency(tasks) {
  const points = []; let sum = 0;
  const latency = (t) => t[9] === null ? t[13] - t[1] + 5 : t[9] - t[1];
  tasks.forEach((task, i) => {
    sum += latency(task); if (i >= 50) sum -= latency(tasks[i - 50]);
    if (i % 10 === 0 || i === tasks.length - 1) points.push([task[1], sum / Math.min(i + 1, 50)]);
  });
  return points;
}
function renderLatencyChart() {
  const chart = $("latency-chart"), primary = rollingLatency(state.result.primary.replay.tasks);
  const baseline = state.result.baseline ? rollingLatency(state.result.baseline.replay.tasks) : [];
  const ymax = Math.max(1, Math.ceil(Math.max(...primary.map((p) => p[1]), ...baseline.map((p) => p[1]))));
  const x = (value) => 38 + value / state.maxTime * 585;
  const y = (value) => 130 - value / ymax * 110;
  chart.replaceChildren();
  for (let i = 0; i <= 3; i++) {
    const value = ymax * i / 3, py = y(value);
    chart.append(svg("line", { x1: 38, y1: py, x2: 623, y2: py, class: "chart-gridline" }), svg("text", { x: 26, y: py + 3, "text-anchor": "end", class: "chart-text" }, value.toFixed(1)));
  }
  for (let i = 0; i <= 4; i++) chart.append(svg("text", { x: x(state.maxTime * i / 4), y: 151, "text-anchor": "middle", class: "chart-text" }, Math.round(state.maxTime * i / 4)));
  const d = (points) => points.map((p, i) => `${i ? "L" : "M"}${x(p[0]).toFixed(2)},${y(p[1]).toFixed(2)}`).join(" ");
  if (primary.length) chart.append(svg("path", { d: `${d(primary)} L${x(primary.at(-1)[0])},130 L${x(primary[0][0])},130 Z`, class: "chart-area" }));
  if (baseline.length) chart.append(svg("path", { d: d(baseline), class: "chart-baseline" }));
  chart.append(svg("path", { d: d(primary), class: "chart-primary" }), svg("line", { id: "chart-time-cursor", x1: x(state.time), y1: 15, x2: x(state.time), y2: 130, class: "chart-cursor" }));
}
function renderWorkload(snapshot) {
  const chart = $("workload-chart"), counts = snapshot.nodes.map((n) => n.count);
  const ymax = Math.max(1, ...counts), width = 370 / counts.length;
  chart.replaceChildren();
  for (let i = 0; i <= 2; i++) {
    const y = 130 - i * 55;
    chart.append(svg("line", { x1: 30, y1: y, x2: 406, y2: y, class: "chart-gridline" }), svg("text", { x: 23, y: y + 3, "text-anchor": "end", class: "chart-text" }, Math.round(ymax * i / 2)));
  }
  counts.forEach((count, i) => {
    const height = count / ymax * 110;
    const bar = svg("rect", { x: 33 + i * width, y: 130 - height, width: width * .65, height: Math.max(.5, height), rx: 2, class: `workload-bar${state.result.primary.replay.nodes[i].gpu ? " gpu" : ""}${state.selectedNode === i ? " selected" : ""}` });
    bar.append(svg("title", {}, `${nodeName(i)}: ${count} requests`));
    chart.append(bar);
    if (i % 3 === 0 || i === counts.length - 1) chart.append(svg("text", { x: 33 + i * width + width * .32, y: 151, "text-anchor": "middle", class: "chart-text" }, nodeName(i)));
  });
  $("task-count-tag").textContent = `${number(counts.reduce((sum, n) => sum + n, 0))} PLACED`;
}
function renderDecisionLog(snapshot = timelineSnapshot()) {
  const filter = $("outcome-filter").value;
  let tasks = snapshot.visible.filter((t) => state.selectedNode === null || t[4] === state.selectedNode);
  if (filter !== "all") tasks = tasks.filter((t) => ({ hit: t[5] === 1, miss: t[5] === 3, coalesced: t[5] === 2, rejected: t[4] < 0, late: !t[10] })[filter]);
  const pages = Math.max(1, Math.ceil(tasks.length / state.pageSize));
  state.page = Math.max(0, Math.min(state.page, pages - 1));
  const recent = tasks.slice().reverse().slice(state.page * state.pageSize, (state.page + 1) * state.pageSize);
  $("decision-count").textContent = number(tasks.length);
  $("node-filter-label").hidden = state.selectedNode === null;
  $("node-filter-label").textContent = state.selectedNode === null ? "" : nodeName(state.selectedNode);
  $("decision-rows").replaceChildren();
  for (const task of recent) {
    const row = node("tr");
    const request = node("td"); request.append(node("span", { class: "mono request-id" }, `#${String(task[0]).padStart(4, "0")}`));
    const service = node("td"), pill = node("span", { class: `service-pill${task[2] ? " gpu" : ""}` });
    pill.append(node("i"), node("span", {}, `${task[2] ? "GPU" : "CPU"} / img-${String(task[3]).padStart(2, "0")}`)); service.append(pill);
    const placement = node("td"); placement.append(node("span", { class: "mono" }, task[4] < 0 ? "Rejected" : `Node ${nodeName(task[4])}`));
    const cache = node("td"), outcome = ["rejected", "hit", "coalesced", "miss"][task[5]];
    cache.append(node("span", { class: `cache-badge ${outcome}` }, ["Rejected", "Cache hit", "Coalesced", "Cold pull"][task[5]]));
    const latency = node("td"); latency.append(node("span", { class: "mono" }, `${number(task[9] === null ? task[13] - task[1] + 5 : task[9] - task[1], 3)} slots`));
    const deadline = node("td"), status = node("span", { class: `deadline${task[10] ? "" : " late"}` });
    status.append(icon(task[10] ? "check" : "clock"), node("span", {}, task[10] ? "On time" : task[4] < 0 ? "Rejected" : "Missed")); deadline.append(status);
    row.append(request, service, placement, cache, latency, deadline); $("decision-rows").append(row);
  }
  if (!recent.length) { const row = node("tr"); row.append(node("td", { colspan: 6, class: "table-empty" }, "No decisions match at this point in the timeline.")); $("decision-rows").append(row); }
  $("page-label").textContent = `${state.page + 1} / ${pages}`;
  $("prev-page").disabled = state.page === 0; $("next-page").disabled = state.page >= pages - 1;
  const first = tasks.length ? state.page * state.pageSize + 1 : 0;
  $("table-caption").textContent = `Showing ${first}–${Math.min((state.page + 1) * state.pageSize, tasks.length)} of ${number(tasks.length)} decisions · newest first`;
}
function setPlaying(playing) {
  state.playing = playing;
  $("play-button").classList.toggle("playing", playing);
  $("play-button").setAttribute("aria-label", playing ? "Pause replay" : "Play replay");
  $("play-button").querySelector("use").setAttribute("href", playing ? "#i-pause" : "#i-play");
  cancelAnimationFrame(state.frame);
  if (playing) { state.lastFrame = 0; state.frame = requestAnimationFrame(animate); }
}
function animate(timestamp) {
  if (!state.playing) return;
  if (!state.lastFrame) state.lastFrame = timestamp;
  const elapsed = Math.min(.15, (timestamp - state.lastFrame) / 1000); state.lastFrame = timestamp;
  const speed = Number($("speed-select").value);
  let ended;
  if (focusMode()) {
    const tasks = state.result.primary.replay.tasks;
    state.focusCursor = Math.min(tasks.length, state.focusCursor + elapsed * speed);
    state.focusIndex = Math.min(tasks.length - 1, Math.floor(state.focusCursor));
    state.time = tasks[state.focusIndex][1];
    ended = state.focusCursor >= tasks.length;
  } else {
    state.time = Math.min(state.maxTime, state.time + elapsed * speed);
    ended = state.time >= state.maxTime;
  }
  if (timestamp - state.lastDraw > 40) { drawTimeline(); state.lastDraw = timestamp; }
  if (ended) { drawTimeline(true); setPlaying(false); return; }
  state.frame = requestAnimationFrame(animate);
}

function download(content, type, filename) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = node("a", { href: url, download: filename }); document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function exportRun() {
  if (!state.result) return;
  const s = state.result.settings;
  download(JSON.stringify(state.result, null, 2), "application/json", `ches_${s.method}_${s.policy}_${s.disk}_${state.result.source}.json`);
  toast("Run exported with replay, metrics, and configuration.");
}
function exportCSV() {
  if (!state.result) return;
  const replay = state.result.primary.replay;
  const rows = [["request", "slot", "service_type", "image", "node", "cache", "latency_slots", "deadline_met", "evicted_images"]];
  for (const t of replay.tasks) rows.push([t[0], t[1], t[2] ? "GPU" : "CPU", t[3], t[4] < 0 ? "rejected" : nodeName(t[4]), ["rejected", "hit", "coalesced", "miss"][t[5]], number(t[9] === null ? t[13] - t[1] + 5 : t[9] - t[1], 3).replaceAll(",", ""), t[10], t[6].join(";")]);
  const csv = rows.map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(",")).join("\r\n");
  download(csv, "text/csv;charset=utf-8", `ches_${state.result.settings.policy}_${state.result.settings.disk}_decisions.csv`);
  toast("Full decision log exported.");
}
function openDialog(title, eyebrow) {
  $("dialog-title").textContent = title; $("dialog-eyebrow").textContent = eyebrow;
  $("dialog-content").replaceChildren(); $("info-dialog").showModal();
  return $("dialog-content");
}
function showModel() {
  const run = currentRun();
  const content = openDialog("The model behind the motion.", "MODEL DETAILS");
  const copy = node("div", { class: "dialog-copy" });
  copy.append(node("p", {}, "CHES uses spatial features from a convolutional network and request history from a GRU to place microservices on CPU and GPU edge nodes.")); content.append(copy);
  const list = node("div", { class: "detail-list" });
  const pairs = [["Learning", "Masked discrete SAC"], ["Observation", "29 features per node"], ["Configurations", run ? `${run.configs.length} policy / size / seed models` : "No local run"], ["Training episodes", run ? number(run.episodes) : "—"], ["Checkpoint", run?.checkpoint ? "Available locally" : "Not in this checkout"], ["Execution device", state.catalog?.device || "—"], ["Live evaluation", "Masked actor argmax"]];
  for (const [key, value] of pairs) { const row = node("div"); row.append(node("span", {}, key), node("strong", {}, value)); list.append(row); }
  content.append(list, node("div", { class: "dialog-note" }, "Each eviction strategy and disk size has its own learned actor. Recorded playback uses exported decisions. Fresh learned inference requires the run’s original models.pkl file."));
}
function showHistory() {
  const content = openDialog("Session history", "YOUR LOCAL WORKSPACE");
  if (!state.history.length) { content.append(node("p", { class: "dialog-copy" }, "Completed runs will appear here for this browser session.")); return; }
  state.history.forEach(({ result, at }) => {
    const s = result.settings, button = node("button", { class: "history-item" });
    button.append(node("strong", {}, `${shortMethod[s.method]} / ${s.policy} / ${s.disk}`), node("span", {}, `${number(result.primary.metrics.avg_latency, 3)} slots · ${result.source} · ${at.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`));
    button.addEventListener("click", () => { if (state.busy) { toast("Wait for the current run to finish."); return; } setPlaying(false); syncSettings(s); loadResult(result); $("info-dialog").close(); }); content.append(button);
  });
}
function showAbout() {
  const content = openDialog("A clearer view of inference.", "CHES / INFERENCE STUDIO");
  const copy = node("div", { class: "dialog-copy" });
  copy.append(node("p", {}, "Explore microservice placement across a heterogeneous edge cluster. Switch the scheduling model, eviction strategy, and disk size, then inspect each placement and its cost."), node("p", {}, "The topology and decision log follow the simulation timeline. Summary metrics and the latency curve cover the full run. Node disk occupancy includes images being downloaded; active jobs hold resources until their completion."), node("p", {}, "Time is measured in simulator slots. The latency curve is a rolling average over 50 requests. Baseline comparisons always use the same trace, disk size, and eviction policy."), node("p", {}, "JSON exports contain the configuration, full replay, metrics, and comparison. Session history stays in this browser tab. Live runs execute locally through the Python service.")); content.append(copy);
}

function switchView(view) {
  setPlaying(false); state.view = view;
  for (const name of ["inference", "progress", "generator"]) {
    const active = name === view;
    $(`${name}-view`).hidden = !active;
    $(`${name}-tab`).setAttribute("aria-selected", String(active));
    $(`${name}-tab`).tabIndex = active ? 0 : -1;
  }
  $("export-button").disabled = view !== "inference" || !state.result;
  if (view === "progress") renderProgress();
}
async function renderProgress() {
  if (!currentRun()) return;
  const token = ++state.progressRequest;
  const target = $("progress-view");
  target.replaceChildren(node("p", { class: "progress-loading", role: "status" }, "Reading saved validation and report results…"));
  try {
    const query = new URLSearchParams({ run: currentRun().id, policy: radio("policy"), disk: radio("disk") });
    const data = await request(`/api/progress?${query}`);
    if (token !== state.progressRequest) return;
    target.replaceChildren();
    const heading = node("div", { class: "view-heading" });
    heading.append(node("span", { class: "eyebrow" }, "TWO MOMENTS. ONE EXPERIMENT."), node("h2", {}, "From early decisions to the report model."), node("p", {}, `${data.policy} / ${data.disk} · same validation workload · no training required`));
    target.append(heading);
    const comparison = node("div", { class: "progress-cards" });
    const [early, final] = data.stages;
    for (const stage of data.stages) {
      const card = node("article", { class: `panel progress-card ${stage.id}` });
      card.append(node("span", { class: "eyebrow" }, stage.id === "early" ? "EARLY MODEL" : "FINAL TRAINING STAGE"), node("h3", {}, `${number(stage.episode)} episodes`), node("p", { class: "progress-sample" }, `${stage.seeds} training seeds${data.validation_traces ? ` × ${data.validation_traces} validation traces` : ""}`));
      const list = node("dl", { class: "progress-metrics" });
      for (const [label, value] of [["Average latency", `${number(stage.metrics.avg_latency, 3)} slots`], ["Deadline met", `${number(stage.metrics.completion * 100, 1)}%`], ["Cache hit rate", `${number(stage.metrics.hit_rate * 100, 1)}%`], ["Image evictions", number(stage.metrics.evictions, 1)]]) {
        list.append(node("dt", {}, label), node("dd", {}, value));
      }
      card.append(list);
      const meter = node("div", { class: "progress-meter" });
      const fill = node("span"); fill.style.width = `${stage.metrics.completion * 100}%`; meter.append(fill);
      card.append(meter, node("small", {}, "On-time completion on the validation split")); comparison.append(card);
    }
    target.append(comparison);
    const change = (early.metrics.avg_latency - final.metrics.avg_latency) / early.metrics.avg_latency * 100;
    const gain = (final.metrics.completion - early.metrics.completion) * 100;
    target.append(node("div", { class: "progress-insight" }, `${number(Math.abs(change), 1)}% ${change >= 0 ? "lower" : "higher"} validation latency · ${gain >= 0 ? "+" : ""}${number(gain, 1)} percentage points in on-time completion between these two stages.`));
    target.append(node("p", { class: "progress-evidence" }, data.note));
    if (data.benchmarks.length) {
      const panel = node("section", { class: "panel benchmark-panel" }), header = node("div", { class: "panel-heading" });
      const title = node("div"); title.append(node("h2", {}, "The report benchmark"), node("p", {}, "Held-out test results · saved best validation checkpoints · lower latency is better")); header.append(title); panel.append(header);
      const scroll = node("div", { class: "table-scroll" }), table = node("table"), head = node("thead"), hr = node("tr");
      for (const label of ["SCHEDULER", "AVG. LATENCY", "DEADLINE MET", "CACHE HIT", "EVIDENCE"]) hr.append(node("th", {}, label));
      head.append(hr); table.append(head); const body = node("tbody");
      for (const entry of data.benchmarks) {
        const row = node("tr", { class: entry.method === "Agent" ? "benchmark-learned" : "" });
        for (const value of [entry.method === "Agent" ? "CHES · report model" : shortMethod[entry.method], `${number(entry.metrics.avg_latency, 3)} slots`, `${number(entry.metrics.completion * 100, 1)}%`, `${number(entry.metrics.hit_rate * 100, 1)}%`, `${entry.seeds} seed${entry.seeds > 1 ? "s" : ""} × ${entry.traces} traces`]) row.append(node("td", {}, value));
        body.append(row);
      }
      table.append(body); scroll.append(table); panel.append(scroll); target.append(panel);
    }
    const footer = node("div", { class: "progress-footer" });
    footer.append(node("span", { class: "mono" }, data.provenance));
    const button = node("button", { class: "button" }, "Explore the report replay");
    button.addEventListener("click", () => { if (state.busy) return; $("model-stage").value = "best"; updateConfiguration(); switchView("inference"); });
    footer.append(button); target.append(footer);
  } catch (error) {
    if (token === state.progressRequest) target.replaceChildren(node("p", { class: "error-notice", role: "alert" }, error.message));
  }
}

$("configuration-form").addEventListener("submit", runInference);
function collapseMobileControls(collapsed) {
  document.querySelector(".configuration").classList.toggle("controls-collapsed", collapsed);
  $("configuration-toggle").setAttribute("aria-expanded", String(!collapsed));
  $("configuration-toggle").querySelector("span").textContent = collapsed ? "Show controls" : "Hide controls";
}
$("configuration-toggle").addEventListener("click", () => collapseMobileControls(!document.querySelector(".configuration").classList.contains("controls-collapsed")));
$("configuration-form").addEventListener("change", (event) => {
  if (event.target.id === "method-select" && $("method-select").value !== "Agent") $("model-stage").value = "best";
  if (event.target.id === "model-stage" && $("model-stage").value === "early") {
    $("method-select").value = "Agent"; state.dataset = null;
  }
  if (event.target.id !== "run-select") updateConfiguration();
  if (state.view === "progress") renderProgress();
});
$("run-select").addEventListener("change", () => updateConfiguration(true));
$("play-button").addEventListener("click", () => {
  if (!state.result) return;
  if (focusMode() && state.focusCursor >= state.result.primary.replay.tasks.length) { state.focusCursor = 0; state.focusIndex = 0; }
  if (!focusMode() && state.time >= state.maxTime) state.time = 0;
  setPlaying(!state.playing);
});
$("reset-button").addEventListener("click", () => { setPlaying(false); state.focusCursor = 0; state.focusIndex = 0; state.time = state.result.primary.replay.tasks[0][1]; state.page = 0; drawTimeline(true); });
$("timeline").addEventListener("input", () => {
  setPlaying(false);
  if (focusMode()) { state.focusIndex = Number($("timeline").value); state.focusCursor = state.focusIndex; state.time = state.result.primary.replay.tasks[state.focusIndex][1]; }
  else state.time = Number($("timeline").value);
  state.page = 0; drawTimeline(true);
});
$("playback-style").addEventListener("change", () => {
  setPlaying(false);
  if (!state.result) return;
  if (focusMode()) { state.focusIndex = Math.max(0, state.result.primary.replay.tasks.findLastIndex((t) => t[1] <= state.time)); state.focusCursor = state.focusIndex; state.time = state.result.primary.replay.tasks[state.focusIndex][1]; }
  configureTimeline(); drawTimeline(true);
});
$("previous-decision").addEventListener("click", () => stepDecision(-1));
$("next-decision").addEventListener("click", () => stepDecision(1));
$("clear-node").addEventListener("click", () => { state.selectedNode = null; state.page = 0; drawTimeline(true); });
$("outcome-filter").addEventListener("change", () => { state.page = 0; if (state.result) renderDecisionLog(); });
$("prev-page").addEventListener("click", () => { state.page--; renderDecisionLog(); });
$("next-page").addEventListener("click", () => { state.page++; renderDecisionLog(); });
$("export-button").addEventListener("click", exportRun); $("csv-button").addEventListener("click", exportCSV);
$("history-nav").addEventListener("click", showHistory); $("model-nav").addEventListener("click", showModel); $("about-nav").addEventListener("click", showAbout);
$("workspace-nav").addEventListener("click", () => { if ($("info-dialog").open) $("info-dialog").close(); switchView("inference"); window.scrollTo({ top: 0, behavior: "smooth" }); });
for (const tab of document.querySelectorAll(".workspace-tabs [role=tab]")) tab.addEventListener("click", () => switchView(tab.dataset.view));
document.querySelector(".workspace-tabs").addEventListener("keydown", (event) => {
  const tabs = [...document.querySelectorAll(".workspace-tabs [role=tab]")];
  const index = tabs.indexOf(document.activeElement);
  if (index < 0 || !["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
  event.preventDefault();
  const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 : (index + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
  tabs[next].focus(); switchView(tabs[next].dataset.view);
});
window.addEventListener("studio:dataset", (event) => {
  if (state.busy || !currentRun()) { toast("Wait for the current inference run to finish."); return; }
  state.dataset = event.detail; generatedDatasets.set(event.detail.id, event.detail);
  while (generatedDatasets.size > 12) generatedDatasets.delete(generatedDatasets.keys().next().value);
  $("model-stage").value = "best";
  document.querySelector('input[name=source][value=live]').checked = true;
  $("tasks-input").value = event.detail.dataset.summary.tasks;
  if ($("method-select").value === "Agent" && !currentRun().checkpoint) {
    $("method-select").value = "Greedy_latency";
    toast("Workload loaded with Greedy latency. CHES needs its original checkpoint.");
  } else toast("Workload loaded. Run inference to schedule these requests.");
  updateConfiguration(); switchView("inference");
  if (window.matchMedia("(max-width: 700px)").matches) collapseMobileControls(false);
});
$("clear-workload").addEventListener("click", () => { if (state.busy) return; state.dataset = null; $("tasks-input").value = 2000; updateConfiguration(); });
$("close-dialog").addEventListener("click", () => $("info-dialog").close());
$("info-dialog").addEventListener("click", (event) => { if (event.target === $("info-dialog")) { const box = $("info-dialog").getBoundingClientRect(); if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) $("info-dialog").close(); } });
document.addEventListener("visibilitychange", () => { if (document.hidden) setPlaying(false); });
window.matchMedia("(max-width: 700px)").addEventListener("change", (event) => {
  if (event.matches) collapseMobileControls(true);
  if (state.result) { renderTopology(); drawTimeline(true); }
});

async function initialize() {
  collapseMobileControls(window.matchMedia("(max-width: 700px)").matches);
  try {
    state.catalog = await request("/api/catalog");
    if (!Array.isArray(state.catalog.dataset_presets)) throw new Error("The studio has been updated. Restart python3 inference.py, then refresh this page to load the new features.");
    $("connection-status").textContent = "Engine connected";
    $("device-label").textContent = `${state.catalog.device.toUpperCase()} / LOCAL`;
    $("run-select").replaceChildren(...state.catalog.runs.map((r) => node("option", { value: r.id }, r.label)));
    $("method-select").replaceChildren(...state.catalog.methods.map((m) => node("option", { value: m.id }, m.label)));
    if (!state.catalog.runs.length) throw new Error("No training runs were found. Generate a run with run.py, or use --outputs to select the correct directory.");
    $("run-select").value = state.catalog.default_run;
    $("run-select").disabled = false; $("method-select").disabled = false;
    updateConfiguration(true);
    window.testDataStudio?.init(state.catalog);
    window.dispatchEvent(new CustomEvent("studio:catalog", { detail: state.catalog }));
    if (currentRun().replays.some(([m, p, d]) => m === "Agent" && p === "LRU" && d === "tight")) await runInference();
  } catch (error) {
    $("connection-status").textContent = "Engine unavailable";
    $("connection-dot").style.background = "#d6a767";
    $("map-empty").textContent = "Connect the local inference service";
    showError(error.message);
  }
}
initialize();
