"""Export sparse, normalized GSE115978 expression for browser-local ranking."""
from pathlib import Path
from hashlib import sha256
import base64
import json
import os

os.environ.setdefault("PYTHONUTF8", "1")
from anndata import read_h5ad
import numpy as np

HERE = Path(__file__).resolve().parent
DIST = HERE / "site" / "dist"
INPUT = Path(r"D:\qisieducation\yan\scSurv-main\outputs\data_preparation_paper_20261118_corrected\single_cell_model_counts.h5ad")
SCALE = 4096

if __name__ == "__main__":
    model_path = DIST / "research-model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    sc = read_h5ad(INPUT)
    assert list(sc.var_names) == model["genes"] and sc.n_obs == model["cells"] and sc.n_obs < 65536
    raw = sc.X.tocsc()
    raw.eliminate_zeros()
    raw.sort_indices()
    lib = np.asarray(raw.sum(axis=1)).ravel().astype(np.float32)
    assert np.all(lib > 0)
    scaled = np.log1p(raw.data.astype(np.float32) * (10000 / lib)[raw.indices])
    levels = np.maximum(1, np.rint(scaled * SCALE)).astype(np.uint32)
    assert levels.max() < 65536
    packed = (levels << 16) | raw.indices.astype(np.uint32)
    width = model["genes"]
    shards = []
    for start in range(0, len(width), 500):
        end = min(start + 500, len(width))
        first, last = raw.indptr[start], raw.indptr[end]
        data = np.concatenate((raw.indptr[start:end+1] - first, packed[first:last])).astype("<u4")
        blob = data.tobytes()
        name = f"gene-rank-{start // 500:02d}.bin"
        (DIST / name).write_bytes(blob)
        digest = base64.b64encode(sha256(blob).digest()).decode()
        shards.append({"name": name, "start": start, "end": end, "bytes": len(blob), "integrity": "sha256-" + digest})
    model["geneRanking"] = {"scale": SCALE, "shards": shards, "minimumDetection": 0.05,
                            "source": "GSE115978 共同模型基因的逐细胞 log1p 每万计数"}
    model_path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Reference: {raw.nnz} entries, {sum(s['bytes'] for s in shards):,} bytes", flush=True)
