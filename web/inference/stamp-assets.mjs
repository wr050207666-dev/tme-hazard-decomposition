import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";

const root = new URL("../dist/", import.meta.url);
const metadata = new URL("research-model.json", root);
const model = JSON.parse(readFileSync(metadata, "utf8"));
const filenames = ["reference.f32", "cell-order.u16", "inference.wasm"];
model.assets = Object.fromEntries(filenames.map(filename => {
  const hash = createHash("sha256").update(readFileSync(new URL(filename, root))).digest("base64");
  return [filename, "sha256-" + hash];
}));
writeFileSync(metadata, JSON.stringify(model));
