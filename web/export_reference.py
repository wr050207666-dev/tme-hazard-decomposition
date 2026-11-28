"""Export the trained public-data reference and aggregate KM curves. Patient rows stay out of the site."""
import hashlib
import json
from pathlib import Path
import sys

import anndata
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
import numpy as np
import pandas as pd
import torch


WEB = Path(__file__).resolve().parent
EXPERIMENT = WEB.parent / "3254c-scSurv-a9fcaef"
SOURCE = WEB.parent / "scSurv-main"
OUTPUTS = SOURCE / "outputs"
PREP = OUTPUTS / "data_preparation_paper_20261118_corrected"
FROZEN = OUTPUTS / "scsurv_paper_reproduction_20261118_corrected_100runs" / "seed_000" / "attempt_01"
COARSE = EXPERIMENT / "outputs" / "TME_粗分和线粒体复核_20261126"
DIST = WEB / "dist"

PANELS = {
    "黑色素瘤参考": ["MLANA", "PMEL", "MITF", "AXL"],
    "免疫参考": ["CD3D", "CD8A", "MS4A1", "CD68", "NKG7", "PDCD1"],
    "基质和血管参考": ["COL1A1", "FAP", "PECAM1", "VWF"],
    "增殖参考": ["MKI67", "TOP2A"],
}


def main():
    sys.path.insert(0, str(SOURCE / "src"))
    from scsurv.modules import scSurv

    torch.set_num_threads(2)
    sc = anndata.read_h5ad(PREP / "single_cell_model_counts.h5ad")
    p = json.loads((FROZEN / "model_params.json").read_text(encoding="utf-8"))
    keys = ("x_dim", "z_dim", "h_dim", "num_enc_z_layers", "num_dec_z_layers", "num_dec_p_layers", "num_dec_b_layers")
    batch = torch.tensor(sc.obsm["batch_onehot"], dtype=torch.float32)
    model = scSurv(bulk_num=p["n_obs_bulk"], spatial_num=0, batch_onehot_dim=batch.shape[1], **{key:p[key] for key in keys})
    checkpoint = FROZEN / "scsurv.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    torch.manual_seed(42)
    with torch.no_grad():
        counts = torch.tensor(sc.X.toarray(), dtype=torch.float32)
        z, _ = model.enc_z(torch.cat((counts, batch), dim=1))
        weights_hidden = model.dec_z2p_bulk.seq_nn(model.dec_z2p_bulk.z2h(z))
        expression_hidden = model.dec_z2x.seq_nn(model.dec_z2x.z2h(torch.cat((z, batch), dim=1)))
        out = model.dec_z2x.h2ld
        scale = model.softplus(model.log_bulk_coeff)
        dispersion = model.softplus(model.log_bulk_theta)
        background = model.softplus(model.log_bulk_coeff_add)
        starting_head = model.dec_z2p_bulk.h2ld.weight.mean(dim=0)
        parts = [weights_hidden, expression_hidden, out.weight, out.bias, scale, dispersion, background, starting_head]
        with (DIST / "reference.f32").open("wb") as stream:
            for tensor in parts:
                tensor.detach().numpy().astype("<f4").tofile(stream)

    coef = pd.read_csv(COARSE / "8类粗谱系Cox系数.csv")
    groups = coef.group_id.tolist()
    assignment = pd.read_csv(OUTPUTS / "formal_455_marker_reclustered_20261123_v5" / "cell_state_assignments.csv").set_index("cell_id")
    lineage = {
        "Mal": "malignant", "T.CD4": "t_cell", "T.CD8": "t_cell", "T.cell": "t_cell", "B.cell": "b_cell",
        "Macrophage": "macrophage", "CAF": "fibroblast", "Endo.": "endothelial", "NK": "nk", "Undefined": "unassigned"
    }
    cell_group = [groups.index(lineage[value]) for value in assignment.loc[sc.obs_names, "lineage"]]
    assert [cell_group.count(i) for i in range(len(groups))] == coef.reference_cells.tolist()

    generator = torch.Generator().manual_seed(42)
    order = torch.randperm(sc.n_obs, generator=generator)
    valid, train = order[:718], order[718:]
    epochs = [train[torch.randperm(len(train), generator=generator)].numpy() for _ in range(160)]
    np.concatenate([valid.numpy(), *epochs]).astype("<u2").tofile(DIST / "cell-order.u16")

    risk = pd.read_csv(COARSE / "455位患者_8类谱系比例和风险贡献.csv")
    threshold = float(risk.loc[risk.split.eq("train"), "score_broad_cox"].median())
    clinical = pd.read_csv(PREP / "patient_clinical.csv")
    test = risk[risk.split.eq("test")].merge(clinical[["sample_id", "survival_times", "event"]], on="sample_id", validate="one_to_one")
    low = test.score_broad_cox < threshold
    pv = logrank_test(test[low].survival_times, test[~low].survival_times, test[low].event, test[~low].event).p_value
    curves = []
    for flag in (True, False):
        selection = test[low == flag]
        km = KaplanMeierFitter().fit(selection.survival_times / 365.25, selection.event)
        curve = [(round(float(t), 6), round(float(v), 8)) for t, v in km.survival_function_.itertuples()]
        curves.append({"group": "lower" if flag else "higher", "n": len(selection), "curve": curve})
    meta = {"cells": sc.n_obs, "hidden": p["h_dim"], "genes": sc.var_names.tolist(), "groupIndex": cell_group,
            "groups": [{"key": row.group_id, "name": row.display_name, "beta": row.coef}
                       for row in coef.itertuples()], "threshold": threshold,
            "km": {"source": "TCGA-SKCM 固定测试组", "n": len(test), "p": float(pv), "groups": curves},
            "validationCells": len(valid), "trainingCells": len(train), "maxEpochs": len(epochs),
            "panels": PANELS, "checkpointSHA256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    (DIST / "research-model.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Synthetic demonstration counts, drawn from the frozen decoder without selecting any patient.
    with torch.no_grad():
        e = (model.dec_z2x.softplus(out(expression_hidden)) * scale).mean(0).numpy()
    sampled = np.random.default_rng(2042).poisson(750 * (e + background.numpy()))
    sample = pd.DataFrame({"gene": sc.var_names, "count": sampled})
    sample.to_csv(DIST / "example-bulk.csv", index=False)
    print(f"Exported {sc.n_obs} reference cells, {sc.n_vars} genes; test KM groups {[c['n'] for c in curves]}.")


if __name__ == "__main__":
    main()
