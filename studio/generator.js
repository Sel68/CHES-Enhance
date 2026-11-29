/* Small reproducible workloads, generated without training. */
(() => {
  "use strict";
  const generator = { initialized: false, busy: false, externalBusy: false, snapshot: null,
    stale: false, showAll: false, preset: "balanced", inputs: {}, controls: [], ui: {} };
  const fields = [
    ["tasks", "Requests", 5, 500, 48, "5–500 requests"],
    ["seed", "Random seed", 0, 2147483647, 42, "Same seed, same workload"],
    ["rate", "Arrival rate", 1, 24, 4, "Requests per slot"],
    ["deadline", "Deadline window", 1, 10, 4, "Slots available to finish"]
  ];
  const examples = [
    { label: "CPU only · 12 requests", preset: "cpu_only", tasks: 12, seed: 42, rate: 2, deadline: 4 },
    { label: "Cache reuse · 32 requests", preset: "cache_reuse", tasks: 32, seed: 13, rate: 4, deadline: 4 },
    { label: "GPU burst · 64 requests", preset: "gpu_burst", tasks: 64, seed: 24, rate: 8, deadline: 6 }
  ];
  const el = (tag, cls, text) => node(tag, cls ? { class: cls } : {}, text);
  function button(text, cls, handler) {
    const item = el("button", cls, text); item.type = "button";
    if (handler) item.addEventListener("click", handler);
    return item;
  }
  function config() {
    return Object.fromEntries([["preset", generator.preset], ...fields.map(([key]) => [key, Number(generator.inputs[key].value)])]);
  }
  function refresh() {
    if (!generator.initialized) return;
    const busy = generator.busy || generator.externalBusy;
    for (const item of generator.controls) item.disabled = busy || !generator.available;
    generator.ui.generate.disabled = busy || !generator.available;
    generator.ui.generate.textContent = generator.busy ? "Generating…" : "Generate workload";
    generator.ui.use.disabled = busy || !generator.snapshot || generator.stale;
    generator.ui.json.disabled = !generator.snapshot;
    generator.ui.csv.disabled = !generator.snapshot;
    generator.ui.stale.hidden = !generator.stale;
    generator.ui.root.setAttribute("aria-busy", String(generator.busy));
    for (const card of generator.ui.presets.children) card.setAttribute("aria-pressed", String(card.dataset.preset === generator.preset));
  }
  function edited() {
    generator.ui.error.hidden = true;
    generator.stale = Boolean(generator.snapshot && JSON.stringify(config()) !== generator.snapshot.key);
    generator.ui.status.textContent = generator.stale ? "Settings changed. Generate again before using this workload." : generator.snapshot ? `${generator.snapshot.dataset.summary.tasks} requests ready.` : "Choose a preset, or try an example below.";
    refresh();
  }
  function arrivalChart(dataset) {
    const section = el("section", "generator-arrivals");
    const heading = el("div", "generator-section-row");
    heading.append(el("h3", "generator-section-title", "Arrival pattern"), el("span", "generator-subtle", `Mean deadline ${number(dataset.summary.mean_deadline, 2)} slots`));
    const chart = el("div", "generator-arrival-chart");
    chart.setAttribute("role", "img"); chart.setAttribute("aria-label", "Generated request arrivals over simulation slots");
    const duration = dataset.summary.duration_slots, binSize = Math.max(1, Math.ceil(duration / 36));
    const buckets = Array.from({ length: Math.ceil(duration / binSize) }, () => 0);
    for (const slot of dataset.trace.slot) buckets[Math.floor(slot / binSize)]++;
    const max = Math.max(1, ...buckets);
    buckets.forEach((count, index) => {
      const column = el("div", "generator-arrival-column"), bar = el("span", "generator-arrival-bar");
      bar.style.height = `${Math.max(2, count / max * 100)}%`;
      column.title = `Slots ${index * binSize}–${Math.min(duration - 1, (index + 1) * binSize - 1)}: ${count} requests`;
      column.append(bar); chart.append(column);
    });
    const axis = el("div", "generator-chart-axis"); axis.append(el("span", "", "Slot 0"), el("span", "", `Slot ${duration - 1}`));
    section.append(heading, chart, axis); return section;
  }
  function preview() {
    const target = generator.ui.preview; target.replaceChildren();
    if (!generator.snapshot) {
      const empty = el("div", "generator-empty");
      empty.append(el("span", "generator-empty-art", "▤"), el("h3", "", "A fresh workload starts here."), el("p", "", "Pick a shape and generate a reproducible set of requests. Three quick examples are ready to try."));
      target.append(empty); return;
    }
    const dataset = generator.snapshot.dataset, summary = dataset.summary;
    const identity = el("div", "generator-dataset-identity");
    identity.append(el("h3", "", dataset.name), el("p", "", "Same 20 nodes and 50 services as the report environment")); target.append(identity);
    const metrics = el("div", "generator-metrics");
    for (const [label, value] of [["Requests", summary.tasks], ["CPU / GPU", `${summary.cpu_tasks} / ${summary.gpu_tasks}`], ["Arrival slots", summary.duration_slots], ["Images used", summary.unique_images]]) {
      const card = el("div", "generator-metric"); card.append(el("span", "", label), el("strong", "", value)); metrics.append(card);
    }
    target.append(metrics, arrivalChart(dataset));
    const section = el("section", "generator-examples"), heading = el("div", "generator-section-row");
    const rows = generator.showAll ? dataset.examples : dataset.examples.slice(0, 10);
    heading.append(el("h3", "generator-section-title", "Request preview"), el("span", "generator-subtle", `${rows.length} of ${dataset.examples.length} requests`));
    const scroll = el("div", "generator-table-scroll"); scroll.tabIndex = 0; scroll.setAttribute("aria-label", "Generated requests");
    const table = el("table", "generator-table"), thead = el("thead"), header = el("tr"), tbody = el("tbody");
    const cols = [["id", "Request"], ["slot", "Slot"], ["type", "Type"], ["image", "Image"], ["work", "Work"], ["memory", "Memory (GB)"], ["data", "Data"], ["deadline", "Deadline (slots)"]];
    for (const [, label] of cols) { const th = el("th", "", label); th.scope = "col"; header.append(th); }
    thead.append(header);
    for (const row of rows) {
      const tr = el("tr");
      for (const [key] of cols) tr.append(el("td", key === "type" ? `generator-type-${row.type.toLowerCase()}` : "", typeof row[key] === "number" ? number(row[key], ["work", "memory", "data", "deadline"].includes(key) ? 2 : 0) : row[key]));
      tbody.append(tr);
    }
    table.append(thead, tbody); scroll.append(table); section.append(heading, scroll);
    if (dataset.examples.length > 10) section.append(button(generator.showAll ? "Show first 10" : `Show all ${dataset.examples.length} requests`, "generator-text-button", () => { generator.showAll = !generator.showAll; preview(); }));
    section.append(el("p", "generator-subtle generator-table-note", "Deadlines are allowances after arrival. Work and input data use the simulator’s native units.")); target.append(section);
  }
  async function generate() {
    if (generator.busy || generator.externalBusy || !generator.ui.form.reportValidity()) return;
    generator.busy = true; generator.ui.error.hidden = true;
    generator.ui.status.textContent = "Generating a reproducible workload…"; refresh();
    const settings = config();
    try {
      const response = await request("/api/generate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(settings) });
      generator.snapshot = { ...response, key: JSON.stringify(settings) };
      generator.stale = false; generator.showAll = false; preview();
      generator.ui.status.textContent = `${response.dataset.summary.tasks} requests ready. Preview, download, or use in inference.`;
    } catch (error) {
      generator.ui.error.textContent = error.message; generator.ui.error.hidden = false;
      generator.ui.status.textContent = "Generation could not finish. The previous preview is still available.";
    } finally { generator.busy = false; refresh(); }
  }
  function init(catalog) {
    if (generator.initialized || !$("generator-view")) return;
    generator.initialized = true; generator.available = catalog.data_available;
    const root = el("div", "generator-studio"); generator.ui.root = root;
    const heading = el("div", "view-heading");
    heading.append(el("span", "eyebrow", "SEEDED & REPRODUCIBLE"), el("h2", "", "Build a workload."), el("p", "", "A few requests. A useful experiment. No training required."));
    const layout = el("div", "generator-layout"), form = el("form", "generator-card generator-config"); generator.ui.form = form;
    form.addEventListener("submit", (event) => { event.preventDefault(); generate(); });
    form.append(el("h3", "generator-card-title", "Workload shape"));
    const presets = el("div", "generator-preset-grid"); generator.ui.presets = presets;
    for (const [index, preset] of catalog.dataset_presets.entries()) {
      const card = button("", "generator-preset", () => { generator.preset = preset.id; edited(); });
      card.dataset.preset = preset.id;
      card.append(el("span", "generator-preset-number", String(index + 1).padStart(2, "0")), el("strong", "", preset.label), el("span", "generator-preset-description", preset.description));
      presets.append(card); generator.controls.push(card);
    }
    form.append(presets);
    const fieldGrid = el("div", "generator-field-grid");
    for (const [key, label, min, max, initial, help] of fields) {
      const wrapper = el("div", "generator-field"), title = el("label", "", label), input = el("input");
      input.id = `generator-${key}`; input.type = "number"; input.min = min; input.max = max; input.step = "1"; input.value = initial; input.required = true;
      title.htmlFor = input.id; input.addEventListener("input", edited);
      generator.inputs[key] = input; generator.controls.push(input);
      wrapper.append(title, input, el("small", "", help)); fieldGrid.append(wrapper);
    }
    form.append(fieldGrid);
    const submit = button("Generate workload", "generator-button primary"); submit.type = "submit"; generator.ui.generate = submit;
    const status = el("p", "generator-status", generator.available ? "Choose a preset, or try an example below." : "Install numpy to generate test data."); status.setAttribute("role", "status"); generator.ui.status = status;
    const error = el("p", "generator-error"); error.hidden = true; error.setAttribute("role", "alert"); generator.ui.error = error;
    form.append(submit, status, error);
    const quick = el("div", "generator-quick"); quick.append(el("h3", "generator-card-title", "Try an example"), el("p", "generator-subtle", "One click sets the controls and generates a preview."));
    for (const example of examples) {
      const item = button(example.label, "generator-example-button", () => {
        generator.preset = example.preset;
        for (const [key] of fields) generator.inputs[key].value = example[key];
        edited(); generate();
      }); quick.append(item); generator.controls.push(item);
    }
    form.append(quick);
    const panel = el("section", "generator-card generator-preview"), ph = el("div", "generator-preview-header"); ph.append(el("h3", "generator-card-title", "Workload preview"), el("span", "generator-subtle", "Preview before scheduling"));
    const stale = el("p", "generator-stale", "This preview uses the previous settings. Generate again before using it in inference."); stale.hidden = true; stale.setAttribute("role", "status"); generator.ui.stale = stale;
    const content = el("div", "generator-preview-content"); generator.ui.preview = content;
    const actions = el("div", "generator-preview-actions");
    generator.ui.json = button("Download JSON", "generator-button", () => download(JSON.stringify(generator.snapshot.dataset, null, 2), "application/json", `ches_${generator.snapshot.dataset.preset}_s${generator.snapshot.dataset.seed}.json`));
    generator.ui.csv = button("Download CSV", "generator-button", () => {
      const columns = ["id", "slot", "type", "image", "work", "memory", "data", "x", "y", "deadline"];
      const lines = [columns, ...generator.snapshot.dataset.examples.map((row) => columns.map((key) => row[key]))];
      download(lines.map((row) => row.map((v) => `"${String(v).replaceAll('"', '""')}"`).join(",")).join("\r\n"), "text/csv;charset=utf-8", `ches_${generator.snapshot.dataset.preset}_requests.csv`);
    });
    generator.ui.use = button("Use in inference", "generator-button primary", () => {
      if (!generator.snapshot || generator.stale || generator.busy || generator.externalBusy) return;
      window.dispatchEvent(new CustomEvent("studio:dataset", { detail: { id: generator.snapshot.id, dataset: generator.snapshot.dataset } }));
    });
    actions.append(generator.ui.json, generator.ui.csv, generator.ui.use);
    panel.append(ph, stale, content, actions, el("p", "generator-use-hint", "Load these requests, choose a scheduler, and press Run inference."));
    layout.append(form, panel);
    root.append(heading, layout, el("p", "generator-footnote", "Uses the report environment. These are exploratory workloads, separate from the report benchmark. Generated data stays in server memory until restart or expiry."));
    $("generator-view").replaceChildren(root); preview(); refresh();
  }
  window.testDataStudio = { init, setBusy(value) { generator.externalBusy = Boolean(value); refresh(); } };
  window.addEventListener("studio:catalog", (event) => init(event.detail));
})();
