"use strict";

function buildGeneRanker(model, buffers) {
  const config = model.geneRanking;
  if (!config || buffers.length !== config.shards.length || config.scale !== 4096) {
    throw new Error("基因参考版本不一致。");
  }
  let next = 0;
  const blocks = config.shards.map(({ start, end, bytes }, i) => {
    const data = new Uint32Array(buffers[i]);
    const entries = end - start + 1;
    if (start !== next || entries < 2 || buffers[i].byteLength !== bytes ||
        data[0] !== 0 || entries + data[entries - 1] !== data.length) throw new Error("基因参考文件有误。");
    next = end;
    return { start, end, offsets: data.subarray(0, entries), packed: data.subarray(entries) };
  });
  if (next !== model.genes.length) throw new Error("基因参考覆盖不完整。");
  const beta = Float64Array.from(model.groupIndex, group => model.groups[group].beta);
  return function rank(target, weights) {
    const center = weights.reduce((sum, weight, i) => sum + weight * beta[i], 0);
    const weightedBeta = Float64Array.from(weights, (weight, i) => weight * (beta[i] - center));
    const varianceBeta = weightedBeta.reduce((sum, value, i) => sum + value * (beta[i] - center), 0);
    const rows = [];
    for (const { start, end, offsets, packed } of blocks) {
      for (let g = start; g < end; g++) {
        if (target[g] <= 0) continue;
        let detected = 0, mean = 0, second = 0, covariance = 0;
        for (let at = offsets[g - start]; at < offsets[g - start + 1]; at++) {
          const cell = packed[at] & 65535;
          const value = (packed[at] >>> 16) / config.scale;
          const weighted = weights[cell] * value;
          detected += weights[cell];
          mean += weighted;
          second += weighted * value;
          covariance += weightedBeta[cell] * value;
        }
        const denominator = Math.sqrt(varianceBeta * Math.max(0, second - mean * mean));
        if (detected >= config.minimumDetection && denominator > 1e-5 && covariance !== 0) {
          rows.push({ gene: model.genes[g], r: Math.max(-1, Math.min(1, covariance / denominator)),
            detection: detected, count: target[g] });
        }
      }
    }
    const compare = sign => (a, b) => sign * (b.r - a.r) || (a.gene < b.gene ? -1 : Number(a.gene > b.gene));
    return [1, -1].flatMap(sign => rows.filter(row => sign * row.r > 0).sort(compare(sign)).slice(0, 5));
  };
}

if (typeof module !== "undefined") module.exports = { buildGeneRanker };
