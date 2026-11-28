const assert = require("node:assert/strict");
const { createHash } = require("node:crypto");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const test = require("node:test");
const { parseBulk, buildEngine } = require("../dist/bulk-engine.js");

const dist = join(__dirname, "../dist");
const file = name => readFileSync(join(dist, name));
const json = name => JSON.parse(file(name));
const model = json("research-model.json");
const original = file("example-bulk.csv").toString("utf8");
const genes = new Set(model.genes);

test("real-width counts align by exact gene symbol regardless of row order and headers", () => {
  const baseline = parseBulk(original, model);
  const lines = original.trim().split("\n").slice(1).reverse();
  const altered = "\uFEFF\"Gene\"\t\"Count\"\r\n" + lines.map(line => line.replace(",", "\t")).join("\r\n");
  const parsed = parseBulk(altered, model);
  assert.deepEqual(parsed.target, baseline.target);
  assert.equal(parsed.covered, 5000);
  assert.equal(parsed.totalCounts, baseline.totalCounts);
});

test("GDC summaries are excluded and repeated gene symbols are summed", () => {
  const rows = original.trim().split("\n").slice(1);
  const [gene, amount] = rows[0].split(",");
  const gdc = rows.map((line, index) => "ENSG" + index + "\t" + line.replace(",", "\t"));
  const parsed = parseBulk("# header\ngene_id\tgene_name\tunstranded\nN_unmapped\t\t5000000\n" +
    gdc.join("\n") + "\nENSG23456789\t" + gene + "\t7", model);
  assert.equal(parsed.target[model.genes.indexOf(gene)], Number(amount) + 7);
  assert.equal(parsed.totalCounts, parseBulk(original, model).totalCounts + 7);
});

test("fractional, negative, invalid count, duplicate headers and missing coverage are explicit errors", () => {
  for (const count of ["-1", "0.5", "NaN", "Infinity", "", "1000000001"]) {
    assert.throws(() => parseBulk("# comment\ngene,count\n\nCD3D," + count, model), /第 4 行.*非负整数/);
  }
  assert.throws(() => parseBulk("gene_name,unstranded,unstranded\nCD3D,1,98", model), /重名列/);
  assert.throws(() => parseBulk("gene,count\nCD3D,1", model), /仅匹配/);
  assert.throws(() => parseBulk("", model), /为空/);
  assert.throws(() => parseBulk("gene,count\n" + model.genes.map(gene => gene + ",0").join("\n"), model), /全部为零/);
});

test("exact coverage boundary masks missing genes and separates absent markers from zeros", () => {
  const rows = original.trim().split("\n").slice(1, 4901);
  const parsed = parseBulk(["gene,count", ...rows].join("\n"), model);
  assert.equal(parsed.covered, 4900);
  assert.equal(parsed.target.filter(value => value === -1).length, 100);
  for (const row of parsed.panels) {
    if (!genes.has(row.gene)) assert.equal(row.count, null);
  }
  assert.throws(() => parseBulk(["gene,count", ...rows.slice(1)].join("\n"), model), /仅匹配 4899/);
});

test("published assets match checksums and inference reproduces the frozen synthetic report", () => {
  for (const [name, integrity] of Object.entries(model.assets)) {
    assert.equal("sha256-" + createHash("sha256").update(file(name)).digest("base64"), integrity);
  }
  const compiled = new WebAssembly.Module(file("inference.wasm"));
  const engine = buildEngine(model, file("reference.f32"), file("cell-order.u16"), compiled);
  const result = engine.predict(parseBulk(original, model));
  const expected = json("demo-report.json");
  assert.equal(result.group, expected.group);
  assert.equal(result.bestEpoch, expected.bestEpoch);
  assert.ok(Math.abs(result.score - expected.score) < 1e-6);
  assert.ok(Math.abs(result.rows.reduce((sum, row) => sum + row.abundance, 0) - 1) < 1e-8);
  assert.ok(Math.abs(result.rows.reduce((sum, row) => sum + row.contribution, 0) - result.score) < 1e-10);
});

test("the project case exports only de-identified risk results and matches the model threshold", () => {
  const projectCase = json("project-case.json");
  assert.equal(projectCase.source, "deidentified_project_case");
  assert.deepEqual(projectCase.panels, []);
  assert.ok(!/TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}/i.test(file("project-case.json").toString("utf8")));
  assert.ok(projectCase.covered === 5000 && projectCase.genes === 5000);
  assert.equal(projectCase.threshold, model.threshold);
  assert.equal(projectCase.group, projectCase.score >= model.threshold ? "higher" : "lower");
  assert.ok(Math.abs(projectCase.rows.reduce((sum, row) => sum + row.abundance, 0) - 1) < 1e-8);
  assert.ok(Math.abs(projectCase.rows.reduce((sum, row) => sum + row.contribution, 0) - projectCase.score) < 1e-10);
  assert.ok(projectCase.rows.some(row => row.contribution > 0) && projectCase.rows.some(row => row.contribution < 0));
});

test("sample gene ranking agrees with an independent exact two-pattern check", () => {
  const { buildGeneRanker } = require("../dist/gene-ranking.js");
  const ref = {
    genes: ["Positive", "Negative", "Missing", "Rare"],
    groupIndex: [0, 1, 0], groups: [{ beta: -1 }, { beta: 1 }],
    geneRanking: { scale: 4096, minimumDetection: 0.05, shards: [{ start: 0, end: 4, bytes: 36 }] },
  };
  const entry = (cell, log) => (log * 4096 << 16) | cell;
  const bytes = Uint32Array.of(0, 1, 2, 3, 4, entry(1, 2), entry(0, 3), entry(1, 1), entry(2, 1));
  const rank = buildGeneRanker(ref, [bytes.buffer]);
  const rows = rank(Float32Array.of(7, 3, -1, 7), Float64Array.of(0.49, 0.5, 0.01));
  assert.deepEqual(rows.map(row => row.gene), ["Positive", "Negative"]);
  assert.ok(Math.abs(rows[0].r - 1) < 1e-9 && Math.abs(rows[1].r + Math.sqrt(.49/.51)) < 1e-9);
});

test("the paper's cohort aggregate matches model groups and production sample ranking uses checked assets", () => {
  const { buildGeneRanker } = require("../dist/gene-ranking.js");
  const shared = json("cohort-gene-differences.json");
  assert.equal(shared.threshold, model.threshold);
  for (const group of model.km.groups) assert.equal(shared[group.group], group.n);
  assert.equal(shared.rows.length, 10);
  for (const row of shared.rows) {
    assert.ok(row.q < .05 && Math.abs(row.difference - (row.higher_mean - row.lower_mean)) < 1e-6);
  }
  const shards = model.geneRanking.shards.map(shard => {
    const bytes = file(shard.name);
    assert.equal("sha256-" + createHash("sha256").update(bytes).digest("base64"), shard.integrity);
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length);
  });
  const rank = buildGeneRanker(model, shards);
  const engine = buildEngine(model, file("reference.f32"), file("cell-order.u16"), new WebAssembly.Module(file("inference.wasm")));
  const data = parseBulk(original, model);
  const out = engine.predict(data, undefined, rank);
  assert.equal(out.geneRanking.length, 10);
  assert.ok(out.geneRanking.every(row => row.count > 0 && row.detection >= .05 && Math.abs(row.r) <= 1));
  assert.ok(Math.abs(out.score - json("demo-report.json").score) < 1e-6);
});
