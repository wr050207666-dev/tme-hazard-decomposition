"use strict";

const el = id => document.getElementById(id);
const root = { samples: [], selection: null, worker: null, active: false, runId: 0, nextId: 1, mode: "contribution" };
const colors = { lower: "#207c77", higher: "#b95d45" };
const names = { lower: "较低风险组", higher: "较高风险组" };
const supported = typeof Worker !== "undefined" && typeof WebAssembly !== "undefined";
let reference;
let demo;
let projectCase;
let cohortGenes;
let demoDismissed = false;

async function readJson(filename) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 25000);
  try {
    const response = await fetch(filename, { cache: "no-cache", signal: controller.signal });
    if (!response.ok) throw new Error("参考文件读取失败。");
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

async function loadReference() {
  el("retry-model").hidden = true;
  text("reference-status", "正在加载参考模型…");
  el("reference-status").classList.remove("error");
  try {
    const model = await readJson("research-model.json");
    if (model.genes?.length !== 5000 || model.groups?.length !== 8 ||
        !Number.isFinite(model.threshold) || model.km?.groups?.length !== 2 ||
        !["reference.f32", "cell-order.u16", "inference.wasm"].every(name =>
          /^sha256-[a-z\d+/=]+$/i.test(model.assets?.[name] ?? ""))) throw new Error("参考模型文件不完整。");
    reference = model;
    text("reference-status", supported ? "" : "当前浏览器不支持计算。请使用新版 Chrome 或 Edge。");
    loadDemo().then(renderReport);
    loadProjectCase().then(renderReport);
    loadCohortGenes();
  } catch {
    text("reference-status", "参考模型加载失败。请检查网络后重试。");
    el("reference-status").classList.add("error");
    el("retry-model").hidden = false;
  } finally {
    renderSamples();
    renderReport();
  }
}

async function loadCohortGenes() {
  try {
    const data = await readJson("cohort-gene-differences.json");
    const countsMatch = reference.km.groups.every(group => data[group.group] === group.n);
    if (!countsMatch || data.threshold !== reference.threshold || !Array.isArray(data.rows) ||
        !data.rows.every(row => typeof row.gene === "string" && Number.isFinite(row.difference) &&
          Number.isFinite(row.q) && row.q >= 0 && row.q < 0.05)) throw new Error("Invalid cohort genes");
    cohortGenes = data;
    text("cohort-genes-summary", data.cohort + " · 较高风险 " + data.higher + " 人 · 较低风险 " + data.lower +
      " 人。检验 " + data.genesTested.toLocaleString("en-US") + " 个基因，" +
      data.significant.toLocaleString("en-US") + " 个校正后 q < 0.05。");
    text("cohort-genes-method", data.measure + "。" + data.method + data.scope);
    renderGeneBars("cohort-genes-chart", data.rows.map(row => ({ label: row.gene, value: row.difference, detail: "q=" + row.q.toPrecision(2) })));
  } catch {
    cohortGenes = undefined;
    el("cohort-genes-chart").replaceChildren();
    text("cohort-genes-method", "");
    text("cohort-genes-summary", "参考队列的基因结果暂不可用。");
  }
}

function renderGeneBars(id, rows) {
  const limit = Math.max(0.001, ...rows.map(row => Math.abs(row.value)));
  const container = el(id);
  container.replaceChildren();
  for (const row of rows) {
    const line = document.createElement("div");
    line.className = "chart-row gene-row";
    line.setAttribute("role", "listitem");
    const label = document.createElement("span");
    label.textContent = row.label;
    const track = document.createElement("div");
    track.className = "chart-track bipolar";
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    const width = 50 * Math.abs(row.value) / limit;
    bar.className = row.value > 0 ? "bar pos" : "bar";
    bar.style.left = (row.value > 0 ? 50 : 50 - width) + "%";
    bar.style.width = width + "%";
    track.append(bar);
    const value = document.createElement("span");
    value.className = "chart-num";
    value.textContent = (row.value > 0 ? "+" : "") + row.value.toFixed(2);
    const detail = document.createElement("span");
    detail.className = "chart-num gene-detail";
    detail.textContent = row.detail;
    line.append(label, track, value, detail);
    container.append(line);
  }
}

async function loadDemo() {
  try {
    const report = await readJson("demo-report.json");
    if (report.rows?.length !== 8 || !Array.isArray(report.panels) || !Number.isFinite(report.score) ||
        report.threshold !== reference.threshold) throw new Error("示例与参考版本不一致。");
    demo = report;
    el("demo").disabled = false;
    el("demo").title = "";
    if (!root.selection && !demoDismissed) root.selection = "demo";
  } catch {
    el("demo").title = "示例报告暂不可用";
  }
}

async function loadProjectCase() {
  try {
    const report = await readJson("project-case.json");
    if (report.source !== "deidentified_project_case" || report.rows?.length !== 8 ||
        report.threshold !== reference.threshold || !Number.isFinite(report.score) ||
        report.group !== (report.score >= report.threshold ? "higher" : "lower")) {
      throw new Error("案例数据无效。");
    }
    projectCase = report;
    el("case").disabled = false;
    el("case").title = "";
  } catch {
    el("case").title = "项目案例暂不可用";
  }
}

function text(id, value) { el(id).textContent = value; }
function status(value, error = false) {
  text("status", value);
  el("status").classList.toggle("error", error);
}
function signed(value) {
  const formatted = value !== 0 && Math.abs(value) < 0.0005 ? value.toPrecision(1) : value.toFixed(3);
  return (value > 0 ? "+" : "") + formatted;
}
function selected() {
  if (root.selection === "demo") return demo;
  if (root.selection === "case") return projectCase;
  return root.selection?.report;
}
function sampleName(sample) { return "样本 " + sample.id + " · " + sample.file.name; }
function reportName() {
  if (root.selection === "demo") return "模拟计数数据";
  if (root.selection === "case") return projectCase.caseTitle;
  return root.selection ? sampleName(root.selection) : "";
}

function renderCaseGuide(report) {
  const positive = report.rows.reduce((best, current) => current.contribution > best.contribution ? current : best);
  const negative = report.rows.reduce((best, current) => current.contribution < best.contribution ? current : best);
  const relation = report.score === report.threshold ? "等于" : report.group === "higher" ? "高于" : "低于";
  const group = reference.km.groups.find(row => row.group === report.group);
  text("case-source", "来自 " + report.cohort + "。病例已去标识。" + report.selection);
  const contributions = [];
  if (positive.contribution > 0) contributions.push(positive.name + "的正向贡献最大（" + signed(positive.contribution) + "）");
  if (negative.contribution < 0) contributions.push(negative.name + "的负向贡献最大（" + signed(negative.contribution) + "）");
  text("case-contributions", "各类贡献为估计比例乘以 Cox 系数。" +
    (contributions.length ? contributions.join("，") + "。" : "") +
    "各类贡献相加得到风险评分 " + signed(report.score) + "，" + relation + "分组阈值 " + signed(report.threshold) + "。");
  text("case-risk", "该样本归入" + names[report.group] + "。KM 图中的粗线显示参考队列中同组 " +
    group.n + " 人的随访结果。");
}

function renderSamples() {
  const list = el("samples");
  const focusedId = document.activeElement?.dataset.sampleId;
  list.replaceChildren();
  for (const sample of root.samples) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const name = document.createElement("strong");
    const state = document.createElement("span");
    button.type = "button";
    button.dataset.sampleId = String(sample.id);
    button.className = root.selection === sample ? "selected" : "";
    button.setAttribute("aria-pressed", String(root.selection === sample));
    name.textContent = sampleName(sample);
    name.title = sample.file.name;
    state.textContent = sample.error ?? ({ queued: "待分析", running: "分析中", done: "已完成" })[sample.state];
    state.className = sample.error ? "error" : "";
    button.append(name, state);
    button.addEventListener("click", () => { root.selection = sample; renderSamples(); renderReport(); });
    item.append(button);
    list.append(item);
  }
  if (focusedId) list.querySelector('[data-sample-id="' + focusedId + '"]')?.focus({ preventScroll: true });
  el("run").disabled = !supported || !reference || root.active || !root.samples.some(x => x.state === "queued");
  el("clear").hidden = root.active || root.samples.length === 0;
  el("cancel").hidden = !root.active;
  el("retry-samples").hidden = root.active || !root.samples.some(x => x.retryable);
  el("bulk-file").disabled = root.active;
  el("dropzone").classList.toggle("busy", root.active);
}

function renderReport() {
  const report = selected();
  el("report-empty").hidden = Boolean(report);
  el("overview").hidden = !report;
  el("report-detail").hidden = !report;
  text("report-name", reportName());
  const isCase = root.selection === "case";
  text("result-badge", isCase ? "去标识案例" : root.selection === "demo" ? "示例报告" : "");
  el("result-badge").hidden = !isCase && root.selection !== "demo";
  el("case-guide").hidden = !isCase;
  el("genes-panel").hidden = isCase;
  el("patient-genes-panel").hidden = isCase || root.selection === "demo";
  if (!report) {
    const current = root.selection;
    text("empty-title", current?.error ? "分析失败" : current?.state === "running" ? "正在分析" : "暂无报告");
    text("empty-detail", current?.error ?? (current?.state === "running" ? "" : "选择计数文件后，点击「开始分析」。"));
    for (const id of ["chart", "genes", "km-legend", "legend", "top-note", "km-note", "risk-group", "risk-score", "threshold", "gene-coverage"]) {
      el(id).replaceChildren();
    }
    el("km").width = 0;
    return;
  }
  text("risk-group", names[report.group]);
  el("risk-group").className = report.group;
  text("risk-score", signed(report.score));
  text("threshold", "分组阈值 " + signed(report.threshold));
  text("gene-coverage", report.covered.toLocaleString("en-US") + " / " + report.genes.toLocaleString("en-US"));
  if (isCase) renderCaseGuide(report);
  renderChart(report);
  renderKm(report);
  const ranks = report.geneRanking;
  text("patient-genes-status", Array.isArray(ranks) ?
    (ranks.length ? "显示正、负方向各最多 5 个基因，数值为加权相关系数 r。" : "当前样本没有符合筛选条件的基因。") :
    "基因排名暂不可用。可重新选择表达文件后再分析。");
  text("patient-genes-method", Array.isArray(ranks) && ranks.length ?
    "用本样本的反卷积权重，对参考细胞中基因表达与细胞类群 Cox 系数做加权相关。仅纳入本样本检出且在参考中的加权检出率至少为 5% 的基因。此图用于解释模型。" : "");
  renderGeneBars("patient-genes-chart", (ranks ?? []).map(row => ({
    label: row.gene, value: row.r, detail: "计数 " + row.count.toLocaleString("en-US"),
  })));
  const table = el("genes");
  table.replaceChildren();
  for (const row of report.panels) {
    const tr = document.createElement("tr");
    const values = [row.gene, row.panel, row.count === null ? "未提供" : row.count.toLocaleString("en-US"),
      row.count === null ? "—" : (row.count * 1e6 / report.totalCounts).toLocaleString("en-US", { maximumFractionDigits: 2 })];
    for (const value of values) {
      const cell = document.createElement("td");
      cell.textContent = value;
      tr.append(cell);
    }
    table.append(tr);
  }
}

function renderChart(report) {
  const contribution = root.mode === "contribution";
  el("contributions").setAttribute("aria-pressed", String(contribution));
  el("fractions").setAttribute("aria-pressed", String(!contribution));
  const limit = contribution ? Math.max(.03, ...report.rows.map(row => Math.abs(row.contribution))) : 1;
  const chart = el("chart");
  chart.replaceChildren();
  for (const row of report.rows) {
    const value = contribution ? row.contribution : row.abundance;
    const wrapper = document.createElement("div");
    wrapper.className = "chart-row";
    wrapper.setAttribute("role", "listitem");
    const label = document.createElement("span");
    label.textContent = row.name;
    if (row.key === "unassigned") label.title = "Cox 参考组的系数固定为零。";
    const track = document.createElement("div");
    track.className = "chart-track" + (contribution ? " bipolar" : "");
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("span");
    bar.className = "bar" + (contribution && value > 0 ? " pos" : "");
    const width = Math.abs(value) / limit * (contribution ? 50 : 100);
    bar.style.width = width + "%";
    bar.style.left = (contribution ? (value < 0 ? 50 - width : 50) : 0) + "%";
    track.append(bar);
    const number = document.createElement("span");
    number.className = "chart-num";
    number.textContent = contribution ? signed(value) : (value * 100).toFixed(1) + "%";
    wrapper.append(label, track, number);
    chart.append(wrapper);
  }
  const top = report.rows.reduce((a, b) => Math.abs(b.contribution) > Math.abs(a.contribution) ? b : a);
  text("top-note", "贡献绝对值最大的是" + top.name + "（" + signed(top.contribution) + "）。");
  text("legend", contribution ? "负值降低风险评分，正值提高风险评分。" : "");
}

function renderKm(report) {
  if (!reference) return;
  const km = reference.km;
  const legend = el("km-legend");
  legend.replaceChildren();
  for (const series of km.groups) {
    const item = document.createElement("span");
    item.className = series.group + (series.group === report.group ? " chosen" : "");
    const dot = document.createElement("i");
    item.append(dot, names[series.group] + "（" + series.n + " 人）");
    legend.append(item);
  }
  text("km-note", km.source + "（" + km.n + " 人），log-rank P = " + km.p.toPrecision(3));
  const canvas = el("km");
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const left = 40, right = width - 12, top = 20, bottom = height - 41;
  const max = Math.max(...km.groups.map(group => group.curve.at(-1)[0]));
  const horizon = Math.max(5, Math.ceil(max / 5) * 5);
  const x = value => left + value / horizon * (right - left);
  const y = value => bottom - value * (bottom - top);
  ctx.font = '12px "Microsoft YaHei", sans-serif';
  ctx.fillStyle = "#536874";
  ctx.textAlign = "left";
  ctx.fillText("生存概率", 0, 12);
  for (const p of [0, .25, .50, .75, 1]) {
    ctx.strokeStyle = "#e1ebef";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(left, y(p)); ctx.lineTo(right, y(p)); ctx.stroke();
    ctx.fillStyle = "#536874";
    ctx.textAlign = "right"; ctx.fillText(Math.round(p * 100) + "%", left - 5, y(p) + 4);
  }
  const ticks = horizon > 25 ? 10 : 5;
  for (let year = 0; year <= horizon; year += ticks) {
    ctx.textAlign = "center";
    ctx.fillText(String(year), x(year), bottom + 17);
  }
  ctx.fillText("随访时间（年）", (left + right) / 2, height - 4);
  for (const series of km.groups) {
    ctx.strokeStyle = colors[series.group];
    ctx.lineWidth = series.group === report.group ? 3 : 1.4;
    ctx.globalAlpha = series.group === report.group ? 1 : .65;
    ctx.beginPath(); ctx.moveTo(left, y(1));
    let previous = 1;
    for (const [time, probability] of series.curve) {
      ctx.lineTo(x(time), y(previous)); ctx.lineTo(x(time), y(probability));
      previous = probability;
    }
    ctx.stroke();
  }
}

function chooseFiles(files) {
  if (root.active || !files.length) return;
  demoDismissed = true;
  const entries = Array.from(files, file => ({ file, id: root.nextId++, state: "queued" }));
  for (const item of entries) {
    if (!/\.(csv|tsv|txt)$/i.test(item.file.name) || item.file.size > 20 * 1024 ** 2) {
      item.state = "error";
      item.error = "请选择不超过 20 MB 的 CSV、TSV 或 TXT 文件。";
    } else if (!item.file.size) {
      item.state = "error";
      item.error = "文件为空。";
    }
  }
  root.samples.push(...entries);
  root.selection = entries[0];
  status("");
  renderSamples();
  renderReport();
}

function analyze(sample, index, total) {
  if (!root.worker) root.worker = new Worker("bulk-worker.js");
  const worker = root.worker;
  return new Promise((resolve, reject) => {
    let timer;
    function cleanup() {
      clearTimeout(timer);
      worker.removeEventListener("message", onMessage);
      worker.removeEventListener("error", onError);
      worker.removeEventListener("messageerror", onError);
      root.cancelAnalysis = null;
    }
    function fail(message, retryable, restart = false) {
      cleanup();
      if (restart) {
        worker.terminate();
        if (root.worker === worker) root.worker = null;
      }
      reject(Object.assign(new Error(message), { retryable }));
    }
    function onError(event) {
      event?.preventDefault?.();
      fail("计算中断，请重试。", true, true);
    }
    function deadline() {
      clearTimeout(timer);
      timer = setTimeout(() => fail("计算超时，请重试。", true, true), 120000);
    }
    function onMessage(event) {
      if (event.data.id !== sample.id) return;
      if (event.data.progress) {
        deadline();
        const { phase, done, total: target } = event.data.progress;
        el("progress").value = done / target;
        text("progress-detail", "样本 " + index + " / " + total + " · " +
          (phase === "reference" ? "加载参考数据" : "反卷积拟合（第 " + done + " 轮）"));
      } else if (event.data.result) {
        cleanup();
        resolve(event.data.result);
      } else {
        fail(event.data.error ?? "样本分析失败。", Boolean(event.data.retryable), event.data.retryable);
      }
    }
    root.cancelAnalysis = () => fail("已取消", false, true);
    worker.addEventListener("message", onMessage);
    worker.addEventListener("error", onError);
    worker.addEventListener("messageerror", onError);
    deadline();
    try {
      worker.postMessage({ file: sample.file, id: sample.id, model: reference });
    } catch {
      onError();
    }
  });
}

async function runBatch() {
  const waiting = root.samples.filter(x => x.state === "queued");
  if (!supported || !reference || root.active || !waiting.length) return;
  const runId = ++root.runId;
  root.active = true;
  if (!root.selection || typeof root.selection === "string") root.selection = waiting[0];
  status("");
  el("progress-box").hidden = false;
  for (const [index, sample] of waiting.entries()) {
    sample.state = "running";
    renderSamples();
    renderReport();
    el("progress").removeAttribute("value");
    text("progress-detail", "样本 " + (index + 1) + " / " + waiting.length + " · 读取计数文件");
    try {
      const report = await analyze(sample, index + 1, waiting.length);
      if (runId !== root.runId) return;
      sample.report = report;
      sample.state = "done";
    } catch (error) {
      if (runId !== root.runId) return;
      sample.state = "error";
      sample.error = error.message;
      sample.retryable = Boolean(error.retryable);
    }
    renderSamples();
    renderReport();
  }
  root.active = false;
  el("progress-box").hidden = true;
  const succeeded = waiting.filter(x => x.state === "done").length;
  const failed = waiting.length - succeeded;
  status("完成 " + succeeded + " / " + waiting.length + " 份。" +
    (failed ? " " + failed + " 份失败，点击样本查看原因。" : ""), !succeeded);
  renderSamples();
  renderReport();
}

el("bulk-file").addEventListener("change", event => {
  chooseFiles(event.target.files);
  event.target.value = "";
});
for (const type of ["dragover", "dragleave", "drop"]) {
  el("dropzone").addEventListener(type, event => {
    event.preventDefault();
    el("dropzone").classList.toggle("drag", type === "dragover" && !root.active);
    if (type === "drop") chooseFiles(event.dataTransfer.files);
  });
}
el("run").addEventListener("click", runBatch);
el("cancel").addEventListener("click", () => {
  ++root.runId;
  root.cancelAnalysis?.();
  root.active = false;
  for (const sample of root.samples) {
    if (sample.state === "running") sample.state = "queued";
  }
  el("progress-box").hidden = true;
  status("已取消。已完成的报告仍可查看。");
  renderSamples();
  renderReport();
});
el("retry-samples").addEventListener("click", () => {
  for (const sample of root.samples) {
    if (!sample.retryable) continue;
    sample.state = "queued";
    sample.error = null;
    sample.retryable = false;
  }
  runBatch();
});
el("retry-model").addEventListener("click", loadReference);
el("clear").addEventListener("click", () => {
  if (root.active) return;
  root.worker?.terminate();
  root.worker = null;
  demoDismissed = true;
  root.samples = [];
  root.selection = null;
  el("progress-box").hidden = true;
  status("");
  renderSamples();
  renderReport();
});
el("demo").addEventListener("click", () => {
  if (!demo) return;
  root.selection = "demo";
  renderSamples();
  renderReport();
});
el("case").addEventListener("click", () => {
  if (!projectCase) return;
  root.selection = "case";
  renderSamples();
  renderReport();
});
el("contributions").addEventListener("click", () => { root.mode = "contribution"; renderChart(selected()); });
el("fractions").addEventListener("click", () => { root.mode = "abundance"; renderChart(selected()); });
el("print").addEventListener("click", () => { if (selected()) window.print(); });
el("export").addEventListener("click", () => {
  const report = selected();
  if (!report) return;
  const isCase = root.selection === "case";
  const isDemo = root.selection === "demo";
  const content = JSON.stringify({ subject: reportName(), sampleIndex: root.selection?.id ?? null,
    source: isCase ? report.source : isDemo ? "synthetic" : "submitted_counts",
    use: "research", report, cohortKm: reference.km, cohortGeneDifferences: cohortGenes ?? null }, null, 2);
  const link = document.createElement("a");
  const url = URL.createObjectURL(new Blob([content], { type: "application/json" }));
  link.href = url;
  link.download = isCase ? "tme-project-case-01.json" : isDemo ? "tme-demo-report.json" : "tme-sample-" + root.selection.id + "-report.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
function redrawKm() { if (selected()) renderKm(selected()); }
if (typeof ResizeObserver !== "undefined") new ResizeObserver(redrawKm).observe(el("km"));
else window.addEventListener("resize", redrawKm);
window.addEventListener("beforeprint", redrawKm);
loadReference();
