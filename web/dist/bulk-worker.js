"use strict";
importScripts("bulk-engine.js", "gene-ranking.js");

let assets;
let rankingAssets;
async function read(path, integrity) {
  const controller = new AbortController();
  const deadline = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(path, { cache: "no-cache", integrity, signal: controller.signal });
    if (!response.ok) throw new Error("模型文件读取失败。");
    return await response.arrayBuffer();
  } finally {
    clearTimeout(deadline);
  }
}

async function getEngine(model) {
  if (!assets) {
    assets = Promise.all([
      read("reference.f32", model.assets["reference.f32"]),
      read("cell-order.u16", model.assets["cell-order.u16"]),
      read("inference.wasm", model.assets["inference.wasm"]),
    ]).then(async ([reference, order, wasm]) =>
      buildEngine(model, reference, order, await WebAssembly.compile(wasm))
    ).catch(error => { assets = null; throw error; });
  }
  return assets;
}

function getGeneRanking(model) {
  if (!rankingAssets) {
    const shards = model.geneRanking?.shards;
    if (!Array.isArray(shards) || !shards.length ||
        !shards.every(s => /^gene-rank-\d{2}\.bin$/.test(s.name) && /^sha256-[a-z\d+/=]+$/i.test(s.integrity))) {
      return Promise.resolve(null);
    }
    rankingAssets = Promise.all(shards.map(s => read(s.name, s.integrity)))
      .then(buffers => buildGeneRanker(model, buffers))
      .catch(() => { rankingAssets = null; return null; });
  }
  return rankingAssets;
}

async function readFile(file) {
  const bytes = new Uint8Array(await file.arrayBuffer());
  let encoding = "utf-8";
  if (bytes[0] === 0xff && bytes[1] === 0xfe) encoding = "utf-16le";
  else if (bytes[0] === 0xfe && bytes[1] === 0xff) encoding = "utf-16be";
  try {
    return new TextDecoder(encoding, { fatal: true }).decode(bytes);
  } catch {
    throw new Error("文件编码无法识别。请另存为 UTF-8 CSV 或 TSV。");
  }
}

self.onmessage = async event => {
  const { file, id, model } = event.data;
  let stage = "input";
  try {
    const parsed = parseBulk(await readFile(file), model);
    stage = "reference";
    const engine = await getEngine(model);
    stage = "fit";
    const rankGenes = await getGeneRanking(model);
    const result = engine.predict(parsed, progress => self.postMessage({ id, progress }), rankGenes);
    self.postMessage({ id, result });
  } catch (error) {
    if (stage === "reference") {
      self.postMessage({ id, retryable: true, error: "模型加载失败。请检查网络后重试，建议使用新版 Chrome 或 Edge。" });
    } else {
      self.postMessage({ id, error: error.message });
    }
  }
};
