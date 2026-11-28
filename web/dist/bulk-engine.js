"use strict";

function parseBulk(text, model) {
  const lines = text.replace(/^\uFEFF/, "").split(/\r\n|[\r\n]/)
    .map((line, index) => ({ line, number: index + 1 }))
    .filter(({ line }) => line.trim() && !line.trim().startsWith("#"));
  if (!lines.length) throw new Error("文件为空。");
  const separator = lines[0].line.includes("\t") ? "\t" : ",";
  const fields = row => row.split(separator).map(field => field.trim().replace(/^"(.*)"$/, "$1"));
  const headers = fields(lines[0].line).map(value => value.toLowerCase());
  const isGdc = headers.includes("gene_name") && headers.includes("unstranded");
  if (new Set(headers).size !== headers.length) throw new Error("表头有重名列，请删除重复列。");
  if (!isGdc && (headers.length !== 2 || !headers.includes("gene") || !headers.includes("count"))) {
    throw new Error("表头不符合要求。请选择 GDC STAR Counts TSV 或含 gene 和 count 两列的文件。");
  }
  const geneColumn = headers.indexOf(isGdc ? "gene_name" : "gene");
  const countColumn = headers.indexOf(isGdc ? "unstranded" : "count");
  const idColumn = headers.indexOf("gene_id");
  const counts = new Map();
  for (let i = 1; i < lines.length; i++) {
    const { line, number } = lines[i];
    const cells = fields(line);
    if (isGdc && idColumn >= 0 && /^N_/.test(cells[idColumn] ?? "")) continue;
    const raw = cells[countColumn];
    const gene = cells[geneColumn];
    if (headers.length !== cells.length || !gene || !/^\d+$/.test(raw ?? "") ||
        !Number.isSafeInteger(Number(raw)) || Number(raw) > 1e9) {
      throw new Error("第 " + number + " 行有误，请检查列数、基因符号和非负整数计数。");
    }
    const next = (counts.get(gene) ?? 0) + Number(raw);
    counts.set(gene, next);
  }
  const totalCounts = [...counts.values()].reduce((sum, n) => sum + n, 0);
  const target = Float32Array.from(model.genes, gene => counts.get(gene) ?? -1);
  const covered = target.reduce((n, value) => n + (value >= 0), 0);
  if (covered < 4900) {
    throw new Error("仅匹配 " + covered + "/" + model.genes.length + " 个基因。至少需要 4,900 个，请核对基因符号。");
  }
  if (!target.some(x => x > 0)) throw new Error("匹配基因的计数全部为零。");
  const panels = Object.entries(model.panels).flatMap(([panel, genes]) =>
    genes.map(gene => ({ gene, panel, count: counts.get(gene) ?? null })));
  return { target, covered, totalCounts, panels, geneRows: counts.size };
}

function buildEngine(model, binary, schedule, compiled) {
  const n = model.cells;
  const dims = model.hidden;
  const genes = model.genes.length;
  const decodedSize = n * genes * 4;
  const capacity = decodedSize + binary.byteLength + schedule.byteLength + 240000;
  const memory = new WebAssembly.Memory({ initial: Math.ceil(capacity / 65536) });
  const bytes = new Uint8Array(memory.buffer);
  const ops = new WebAssembly.Instance(compiled, { env: { memory } }).exports;
  // Keep the first memory page reserved for AssemblyScript math tables.
  let next = 65536;
  const allocate = length => {
    const ptr = next;
    next = Math.ceil((next + length) / 16) * 16;
    if (next > memory.buffer.byteLength) throw new Error("WebAssembly 内存不足。");
    return ptr;
  };
  const referencePtr = allocate(decodedSize);
  const bulkH = allocate(n * dims * 4);
  const expressionH = allocate(n * dims * 4);
  const kernel = allocate(genes * dims * 4);
  const bias = allocate(genes * 4);
  const scale = allocate(genes * 4);
  const theta = allocate(genes * 4);
  const background = allocate(genes * 4);
  const initialHead = allocate(dims * 4);
  if (initialHead + dims * 4 - bulkH !== binary.byteLength || genes % 4 || dims % 4 ||
      schedule.byteLength !== 2 * (model.validationCells + model.maxEpochs * model.trainingCells)) {
    throw new Error("参考模型与文件版本不一致。");
  }
  bytes.set(new Uint8Array(binary), bulkH);
  const schedulePtr = allocate(schedule.byteLength);
  bytes.set(new Uint8Array(schedule), schedulePtr);
  const logits = allocate(n * 4);
  const input = allocate(genes * 4);
  const batchCapacity = Math.max(model.validationCells, 512);
  const weights = allocate(batchCapacity * 4);
  const derivatives = allocate(genes * 4);
  const cellGradients = allocate(batchCapacity * 4);
  const headPtr = allocate(dims * 4);
  const headGradient = allocate(dims * 4);
  const vector = (ptr, size) => new Float32Array(memory.buffer, ptr, size);
  const head = vector(headPtr, dims);
  const grad = vector(headGradient, dims);
  let ready = false;

  function prepare(progress) {
    if (ready) return;
    for (let i = 0; i < n; i += 128) {
      ops.decode(n, genes, dims, expressionH, kernel, bias, scale, referencePtr, i, i + 128);
      if (i % 512 === 0) progress({ phase: "reference", done: i, total: n });
    }
    ready = true;
  }

  function predict(data, progress = () => {}, rankGenes) {
    prepare(progress);
    const { target, covered, panels, totalCounts, geneRows } = data;
    vector(input, genes).set(target);
    head.set(vector(initialHead, dims));
    const libraryMean = target.reduce((sum, v) => sum + Math.max(v, 0), 0) / covered;
    const best = new Float32Array(dims);
    let bestLoss = Infinity, bestEpoch = 0, step = 0;
    const moment = new Float32Array(dims);
    const squareMoment = new Float32Array(dims);
    function objective(start, length, backward) {
      return ops.objective(length, genes, dims, schedulePtr + 2 * start, bulkH, referencePtr,
        headPtr, input, theta, background, libraryMean, covered, weights, derivatives, cellGradients,
        headGradient, backward);
    }
    for (let epoch = 1; epoch <= model.maxEpochs; epoch++) {
      const offset = model.validationCells + (epoch - 1) * model.trainingCells;
      for (let i = 0; i < model.trainingCells; i += 512) {
        objective(offset + i, Math.min(512, model.trainingCells - i), true);
        step++;
        const correction1 = 1 - .9 ** step;
        const correction2 = Math.sqrt(1 - .999 ** step);
        for (let j = 0; j < dims; j++) {
          moment[j] = .9 * moment[j] + .1 * grad[j];
          squareMoment[j] = .999 * squareMoment[j] + .001 * grad[j] ** 2;
          head[j] = .9999 * head[j] - .01 * moment[j] / correction1 / (Math.sqrt(squareMoment[j]) / correction2 + 1e-8);
        }
      }
      const val = objective(0, model.validationCells, false);
      if (!Number.isFinite(val)) throw new Error("拟合失败，请核对原始计数。");
      if (val < bestLoss - 1e-6) {
        best.set(head);
        bestEpoch = epoch;
        bestLoss = val;
      }
      if (epoch === 1 || epoch % 4 === 0) progress({ phase: "fit", done: epoch, total: model.maxEpochs });
      if (epoch - bestEpoch >= 15) break;
    }
    head.set(best);
    ops.logits(n, dims, bulkH, headPtr, logits);
    const all = vector(logits, n);
    const max = all.reduce((a, b) => Math.max(a, b), -Infinity);
    const total = all.reduce((a, b) => a + Math.exp(b - max), 0);
    const broad = model.groups.map(() => 0);
    const fullWeights = rankGenes ? new Float64Array(n) : null;
    for (let i = 0; i < n; i++) {
      const weight = Math.exp(all[i] - max) / total;
      broad[model.groupIndex[i]] += weight;
      if (fullWeights) fullWeights[i] = weight;
    }
    const rows = model.groups.map((group, i) => ({
      ...group, abundance: broad[i], contribution: broad[i] * group.beta,
    }));
    const score = rows.reduce((sum, row) => sum + row.contribution, 0);
    if (!Number.isFinite(score) || Math.abs(broad.reduce((sum, value) => sum + value, 0) - 1) > 1e-8) {
      throw new Error("拟合结果异常，未生成报告。");
    }
    return { rows, score, group: score >= model.threshold ? "higher" : "lower", threshold: model.threshold,
      covered, genes, geneRows, totalCounts, panels, bestEpoch,
      geneRanking: rankGenes ? rankGenes(target, fullWeights) : null };
  }
  return { predict };
}

if (typeof module !== "undefined") module.exports = { parseBulk, buildEngine };
