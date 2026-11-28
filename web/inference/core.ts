// WebAssembly numerical operations for the frozen reference and single-sample expression fit.
// Pointers are byte offsets into the shared linear memory. Widths are in elements.

@inline
function sum4(value: v128): f32 {
  return f32x4.extract_lane(value, 0) + f32x4.extract_lane(value, 1)
    + f32x4.extract_lane(value, 2) + f32x4.extract_lane(value, 3);
}

@inline
function dot(a: usize, b: usize, width: i32): f32 {
  let sum = f32x4.splat(0);
  const stop = <usize>width << 2;
  for (let i: usize = 0; i < stop; i += 16) {
    sum = f32x4.add(sum, f32x4.mul(v128.load(a + i), v128.load(b + i)));
  }
  return sum4(sum);
}

export function decode(
  cells: i32, genes: i32, hidden: i32, h: usize, kernel: usize, bias: usize,
  scale: usize, output: usize, firstCell: i32, lastCell: i32
): void {
  for (let cell = firstCell; cell < lastCell && cell < cells; cell++) {
    const start = output + (<usize>(cell * genes) << 2);
    const row = h + (<usize>(cell * hidden) << 2);
    for (let gene = 0; gene < genes; gene++) {
      const j = <usize>gene << 2;
      const z = dot(row, kernel + (<usize>(gene * hidden) << 2), hidden) + load<f32>(bias + j);
      const below = Math.exp(-Math.abs(<f64>z));
      const intensity = (z > 0 ? <f64>z : 0.0) + Math.log1p(below);
      store<f32>(start + j, <f32>intensity * load<f32>(scale + j));
    }
  }
}

export function logits(cells: i32, hidden: i32, ref: usize, head: usize, out: usize): void {
  for (let cell = 0; cell < cells; cell++) {
    store<f32>(out + (<usize>cell << 2), dot(ref + (<usize>(cell * hidden) << 2), head, hidden));
  }
}

export function objective(
  n: i32, genes: i32, hidden: i32, idx: usize, h: usize, ref: usize, head: usize,
  raw: usize, theta: usize, background: usize, lib: f32, covered: i32,
  w: usize, g: usize, d: usize, grad: usize, backward: bool
): f64 {
  let peak: f32 = -Infinity;
  for (let i = 0; i < n; i++) {
    const cell = load<u16>(idx + (<usize>i << 1));
    const value = dot(h + (<usize>(cell * hidden) << 2), head, hidden);
    store<f32>(w + (<usize>i << 2), value);
    if (value > peak) peak = value;
  }
  let normalizer: f64 = 0;
  for (let i = 0; i < n; i++) {
    const offset = <usize>i << 2;
    const weight = Math.exp(<f64>(load<f32>(w + offset) - peak));
    normalizer += weight;
    store<f32>(w + offset, <f32>weight);
  }
  memory.fill(g, 0, <usize>genes << 2);
  const width = <usize>genes << 2;
  for (let i = 0; i < n; i++) {
    const cell = load<u16>(idx + (<usize>i << 1));
    const offset = <usize>i << 2;
    const weight = load<f32>(w + offset) / <f32>normalizer;
    store<f32>(w + offset, weight);
    const broadcast = f32x4.splat(weight);
    const row = ref + (<usize>(cell * genes) << 2);
    for (let j: usize = 0; j < width; j += 16) {
      v128.store(g + j, f32x4.add(v128.load(g + j), f32x4.mul(broadcast, v128.load(row + j))));
    }
  }
  let loss: f64 = 0;
  for (let j: usize = 0; j < width; j += 4) {
    const y = <f64>load<f32>(raw + j);
    if (y < 0) {
      store<f32>(g + j, 0);
      continue;
    }
    const mu = <f64>lib * (load<f32>(g + j) + load<f32>(background + j)) + 1e-10;
    const r = <f64>load<f32>(theta + j) + 1e-10;
    // The count-dependent constant cancels in model selection and in gradients.
    loss += r * Math.log1p(mu / r) + y * Math.log1p(r / mu);
    const derivative = ((r + y) / (r + mu) - y / mu) * <f64>lib / <f64>covered;
    store<f32>(g + j, <f32>derivative);
  }
  if (!backward) return loss / covered;
  let average: f64 = 0;
  for (let i = 0; i < n; i++) {
    const cell = load<u16>(idx + (<usize>i << 1));
    const offset = <usize>i << 2;
    const value = dot(ref + (<usize>(cell * genes) << 2), g, genes);
    store<f32>(d + offset, value);
    average += <f64>value * load<f32>(w + offset);
  }
  const coordinates = <usize>hidden << 2;
  memory.fill(grad, 0, coordinates);
  for (let i = 0; i < n; i++) {
    const cell = load<u16>(idx + (<usize>i << 1));
    const offset = <usize>i << 2;
    const gradient = load<f32>(w + offset) * (load<f32>(d + offset) - <f32>average);
    const broadcast = f32x4.splat(gradient);
    const row = h + (<usize>(cell * hidden) << 2);
    for (let j: usize = 0; j < coordinates; j += 16) {
      v128.store(grad + j, f32x4.add(v128.load(grad + j), f32x4.mul(broadcast, v128.load(row + j))));
    }
  }
  return loss / covered;
}
