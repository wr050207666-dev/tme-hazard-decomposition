"""Refit the seed-0 scSurv Cox head for state-level coefficient uncertainty."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[setting] = "1"

import refit_scsurv_survival as refit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import torch


def bootstrap(run, model_input, state_folder, destination, repeats=100):
    torch.set_num_threads(1)
    destination.mkdir(parents=True, exist_ok=True)
    refit.OUT = destination
    assert json.loads((run / "run_status.json").read_text())["phase"] == "complete"
    sources = [run / name for name in ("scsurv_2nd_end.pt", "scsurv.pt", "cell_split.json", "patient_risk_scores.csv", "split_inference.npz")]
    sources.extend((model_input, state_folder / "cell_state_assignments.csv"))
    digests = {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    protocol = {"source_sha256": digests, "max_epochs": 10000, "repeats": repeats, "optimizer": "AdamW"}
    protocol_path = destination / "protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding="utf-8")) == protocol
    else:
        refit.save_json(protocol_path, protocol)

    state = torch.load(run / "scsurv_2nd_end.pt", map_location="cpu", weights_only=True)
    final = torch.load(run / "scsurv.pt", map_location="cpu", weights_only=True)
    assert state.keys() == final.keys()
    changed = [key for key in state if not torch.equal(state[key], final[key])]
    assert changed and all(key.startswith("dec_beta_z.") for key in changed)
    patients = pd.read_csv(run / "patient_risk_scores.csv", index_col="sample_id", float_precision="round_trip")
    cells = sc.read_h5ad(model_input)
    labels = pd.read_csv(state_folder / "cell_state_assignments.csv", index_col="cell_id").state_r06
    assert labels.index.equals(cells.obs_names)
    assert not labels.isna().any()
    cell_splits = json.loads((run / "cell_split.json").read_text())
    batches = cells.obsm["batch_onehot"]
    model = refit.make_model(state, cells.n_vars, batches.shape[1], len(patients))
    model.eval()
    means, scales = [], []
    with torch.no_grad():
        for first in range(0, cells.n_obs, 500):
            cut = slice(first, first + 500)
            values = cells.X[cut].toarray()
            inputs = torch.from_numpy(np.column_stack((values, batches[cut])).astype(np.float32, copy=False))
            _, posterior = model.enc_z(inputs)
            means.append(posterior.loc)
            scales.append(posterior.scale)
    mu, scale = torch.cat(means), torch.cat(scales)
    with np.load(run / "split_inference.npz", allow_pickle=False) as saved:
        for name, indices in cell_splits["indices"].items():
            assert cells.obs_names[indices].tolist() == cell_splits["cell_ids"][name]
            np.testing.assert_array_equal(indices, saved[f"{name}_cells"])
            np.testing.assert_allclose(mu.numpy()[indices], saved[f"{name}_latent_mean"], atol=1e-5, rtol=0)
    label_values = labels.to_numpy(dtype=str)
    state_names = np.unique(label_values)
    membership = (label_values[:, None] == state_names).astype(float)
    assert (membership.sum(axis=1) == 1).all()

    # The coefficient bootstrap does not use patient scores. These all-cell
    # weights only supply the companion training point-refit risk vector.
    with torch.no_grad():
        weights = model.dec_z2p_bulk(mu).numpy().astype(float).T
    ctx = {
        "state": state, "mu": mu, "scale": scale, "patients": patients, "weights": weights,
        "time": patients.survival_times.to_numpy(), "event": patients.event.to_numpy(dtype=int),
        "cell_train": torch.tensor(cell_splits["indices"]["train"]),
        "cell_val": torch.tensor(cell_splits["indices"]["validation"]),
        "state_names": state_names, "membership": membership,
        "n_genes": cells.n_vars, "n_batches": batches.shape[1], "n_patients": len(patients),
    }
    refit.bootstrap_coefficients(ctx, repeats, protocol["max_epochs"], torch.optim.AdamW)
    report = json.loads((destination / "neural_state_coefficient_inference.json").read_text())
    samples_file = destination / "coefficient_bootstrap_samples.npz"
    with np.load(samples_file, allow_pickle=False) as samples:
        values = samples["samples"]
    assert values.shape == (repeats, len(state_names)) and np.isfinite(values).all()
    np.testing.assert_allclose(values @ membership.sum(axis=0), 0., atol=1e-9)
    assert [row["state_id"] for row in report["rows"]] == state_names.tolist()
    np.savez_compressed(samples_file, samples=values, state_ids=state_names)
    point_file = destination / "coefficient_point_refit.npz"
    with np.load(point_file, allow_pickle=False) as point:
        contrast, risk = point["state_contrast"], point["risk"]
    np.savez_compressed(point_file, state_contrast=contrast, risk=risk, state_ids=state_names)
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in digests.items())
    rows = pd.DataFrame(report["rows"]).sort_values("coefficient_contrast")
    rows.to_csv(destination / "neural_state_coefficient_intervals.csv", index=False, encoding="utf-8-sig")
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(10, max(5, len(rows) * .32)), layout="constrained")
    ax.hlines(y, rows.Wald_lower95, rows.Wald_upper95, color="#47627c", lw=1.4)
    ax.scatter(rows.coefficient_contrast, y, color="#245385", s=20)
    ax.axvline(0, color="#333333", ls="--", lw=.8)
    ax.set_yticks(y, rows.state_id, fontsize=8)
    ax.set(xlabel="Mean cell coefficient minus all-cell mean (95% bootstrap-Wald interval)",
           title=f"Conditional uncertainty of scSurv cell-state coefficients ({repeats} refits)")
    fig.savefig(destination / "neural_state_coefficient_forest.png", dpi=160)
    plt.close(fig)
    refit.save_json(destination / "progress.json", {"phase": "complete", "completed": repeats, "states": len(rows),
                                                   "q_BH_below_0p05": int(rows.q_BH.lt(.05).sum())})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "model_input", "state_folder", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    bootstrap(args.run, args.model_input, args.state_folder, args.destination)
