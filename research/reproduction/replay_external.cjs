"use strict";

const { Worker, isMainThread, workerData, parentPort } = require("node:worker_threads");
const fs = require("node:fs");
const path = require("node:path");
const base = path.join(__dirname, "site", "dist");
const results = path.join(__dirname, "results");
const workers = 4;

if (isMainThread) {
  const records = [];
  Promise.all(Array.from({ length: workers }, (_, index) => new Promise((resolve, reject) => {
    const worker = new Worker(__filename, { workerData: index });
    worker.on("message", row => {
      records.push(row);
      if (records.length % 10 === 0) console.log("External predictions:", records.length);
    });
    worker.on("error", reject);
    worker.on("exit", code => code === 0 ? resolve() : reject(new Error("Worker exited " + code)));
  }))).then(() => {
    if (records.length !== 51) throw new Error("Expected 51 predictions");
    fs.writeFileSync(path.join(results, "external_predictions.json"), JSON.stringify(records.sort((a, b) => a.i - b.i)));
    console.log("Completed 51 external predictions");
  }).catch(error => { console.error(error); process.exitCode = 1; });
} else {
  const { buildEngine } = require(path.join(base, "bulk-engine.js"));
  const read = name => fs.readFileSync(path.join(base, name));
  const model = JSON.parse(read("research-model.json"));
  const engine = buildEngine(model, read("reference.f32"), read("cell-order.u16"), new WebAssembly.Module(read("inference.wasm")));
  const raw = fs.readFileSync(path.join(results, "external_input.f32"));
  const all = new Float32Array(raw.buffer, raw.byteOffset, raw.byteLength / 4);
  const width = model.genes.length;
  for (let i = workerData; i < all.length / width; i += workers) {
    const target = all.subarray(i * width, (i + 1) * width);
    const covered = target.reduce((sum, value) => sum + (value >= 0), 0);
    const result = engine.predict({ target, covered, panels: [], totalCounts: 0, geneRows: covered });
    parentPort.postMessage({ i, score: result.score, group: result.group, bestEpoch: result.bestEpoch });
  }
}
