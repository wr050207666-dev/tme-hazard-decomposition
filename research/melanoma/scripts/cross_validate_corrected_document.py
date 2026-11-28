"""Run the corrected cohort's five-fold scSurv and downstream validation."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import run_corrected_document_analysis as document
import run_corrected_paper_scsurv_100_20261118 as baseline


OUT = document.OUT / "full_model_cross_validation"
SEEDS = tuple(range(100, 105))
LABELS = ("train", "validation", "test")
SOURCE_RUNNER_SHA = hashlib.sha256(Path(baseline.__file__).read_bytes()).hexdigest()


def initialize():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold, train_test_split

    frozen = baseline.verify_contract()
    assert frozen["run_script_sha256"] == SOURCE_RUNNER_SHA
    cohort = pd.read_csv(document.PREP / "patient_clinical.csv")
    ids = cohort.sample_id.to_numpy()
    events = cohort.event.to_numpy(dtype=int)
    assert len(cohort) == 455 and len(set(ids)) == 455 and events.sum() == 219
    folds = {}
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    for fold, ((rest, test), seed) in enumerate(zip(splitter.split(ids, events), SEEDS), 1):
        train, val = train_test_split(rest, test_size=.2, stratify=events[rest], random_state=2025 + fold)
        partitions = dict(zip(LABELS, (train, val, test)))
        assert sorted(np.r_[train, val, test]) == list(range(len(ids)))
        folds[str(seed)] = {"fold": fold, "indices": {k: v.tolist() for k, v in partitions.items()},
                            "sample_ids": {k: ids[v].tolist() for k, v in partitions.items()},
                            "event_counts": {k: int(events[v].sum()) for k, v in partitions.items()}}
    assert sorted(i for spec in folds.values() for i in spec["indices"]["test"]) == list(range(len(ids)))
    protocol = {**frozen, "bulk_split_seeds": list(SEEDS), "target_folds": len(SEEDS), "folds": folds,
                "scope": "Corrected 455-patient internal five-fold validation. Fresh VAE, deconvolution and Cox each fold."}
    destination = OUT / "experiment_protocol.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        assert document.read(destination) == protocol
    else:
        baseline.save(destination, protocol)
    return protocol


def run_fold(seed, destination):
    import numpy as np
    import torch
    import scsurv.dataset as dataset

    protocol = initialize()
    plan = protocol["folds"][str(seed)]
    parent = document.BATCH
    verify = baseline.verify_contract

    def verified_fold_protocol():
        baseline.OUT = parent
        try:
            verify()
        finally:
            baseline.OUT = OUT
        assert document.read(OUT / "experiment_protocol.json") == protocol
        return protocol

    def use_frozen_splits(manager, bulk_seed, _validation_fraction, _test_fraction, events):
        assert bulk_seed == seed
        for label, ix in plan["indices"].items():
            assert np.asarray(events)[ix].sum() == plan["event_counts"][label]
            setattr(manager, f"{label}_idx", torch.tensor(ix, dtype=torch.long))

    dataset.BulkDataManager.bulk_split = use_frozen_splits
    baseline.OUT, baseline.verify_contract = OUT, verified_fold_protocol
    baseline.run_seed(seed, destination)
    split = document.read(destination / "patient_split.json")
    assert split["indices"] == plan["indices"] and split["sample_ids"] == plan["sample_ids"]
    assert document.read(destination / "saved_result_verification.json")["passed"]
    baseline.save(destination / "fold_verification.json", {"passed": True, "fold": plan["fold"]})


def complete_coefficient_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import scanpy as sc

    from bootstrap_paper_state_coefficients import bootstrap

    summary = document.read(document.BATCH / "repetition_summary.json")
    seed0 = document.BATCH / summary["run_paths"][0]["path"]
    bootstrap(seed0, document.STATE_COUNTS, document.OUT, document.OUT / "neural_coefficient_bootstrap")
    data = sc.read_h5ad(document.OUT / "cell_state_annotation/cell_states_and_latent.h5ad")
    cells = pd.read_csv(document.OUT / "cell_state_assignments.csv", index_col="cell_id")
    coefficients = pd.read_csv(document.OUT / "state_coefficients.csv", index_col="state_id")
    assert data.obs_names.equals(cells.index)
    data.obs["assigned_state"] = cells.state_r06.astype("category")
    data.obs["fixed_coefficient"] = cells.state_r06.map(coefficients.fixed_beta)
    assert data.obs.fixed_coefficient.notna().all()
    limit = float(np.abs(data.obs.fixed_coefficient).max())
    fig, axes = plt.subplots(1, 3, figsize=(21, 6), layout="constrained")
    sc.pl.umap(data, color="lineage", show=False, ax=axes[0], title="Source cell types", legend_fontsize=6)
    sc.pl.umap(data, color="assigned_state", show=False, ax=axes[1], title="Assigned cell states", legend_fontsize=6)
    sc.pl.umap(data, color="fixed_coefficient", show=False, ax=axes[2], title="Fixed state Cox coefficients",
               cmap="RdBu_r", vmin=-limit, vmax=limit)
    fig.savefig(document.OUT / "fig/02_latent_type_state_coefficient.png", dpi=150)
    plt.close(fig)


def batch():
    import msvcrt
    import numpy as np
    import pandas as pd
    from verify_old_submission_20261119 import verify_seed, table

    protocol = initialize()
    status = OUT / "batch_status.json"
    with (OUT / "coordinator.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        while True:
            step = document.read(document.OUT / "run_status.json")
            if step["phase"] == "seed0_sections_complete_cv_pending":
                break
            if step["phase"] == "failed":
                raise RuntimeError(f"Seed-0 analysis prerequisite failed: {step.get('error')}")
            baseline.save(status, {"phase": "waiting_for_seed0_validation", "completed": 0, "target": 5})
            time.sleep(30)
        baseline.save(status, {"phase": "state_coefficient_bootstrap", "completed": 0, "target": 5})
        complete_coefficient_figures()
        cohort = table(document.PREP / "patient_clinical.csv")
        rows, auc_count, km_count = [], 0, 0
        for seed, fold in zip(SEEDS, protocol["folds"].values()):
            folder = OUT / f"fold_{fold['fold']:02}"
            folder.mkdir(exist_ok=True)
            attempts = sorted(folder.glob("attempt_*"))
            valid = [path for path in attempts if (path / "fold_verification.json").exists()]
            assert len(valid) <= 1
            if valid:
                destination = valid[0]
            else:
                destination = folder / f"attempt_{len(attempts) + 1:02}"
                destination.mkdir()
                baseline.save(status, {"phase": "running", "completed": len(rows), "target": 5,
                                       "current_fold": fold["fold"], "coordinator_pid": os.getpid()})
                command = [sys.executable, "-X", "utf8", "-u", str(Path(__file__)), "--seed", str(seed), "--destination", str(destination)]
                with (destination / "stdout.log").open("w", encoding="utf-8") as stdout, (destination / "stderr.log").open("w", encoding="utf-8") as stderr:
                    child = subprocess.run(command, cwd=document.ROOT, stdout=stdout, stderr=stderr)
                if child.returncode:
                    baseline.save(status, {"phase": "failed", "completed": len(rows), "exit_code": child.returncode,
                                           "stderr": str(destination / "stderr.log")})
                    raise RuntimeError(f"Corrected fold {fold['fold']} failed. See its stderr.log")
            auc_count, km_count, measures = verify_seed(destination, cohort, auc_count, km_count)
            rows.append({"fold": fold["fold"], "path": str(destination.relative_to(OUT)), **measures})
        baseline.save(OUT / "cross_validation_summary.json", {"folds": rows, "test_predictions": len(cohort),
                      "mean_test_C_index": float(np.mean([row["C_index"] for row in rows])),
                      "AUC_recalculated": auc_count, "KM_curves_recalculated": km_count, "scope": protocol["scope"]})
        pd.DataFrame(rows).to_csv(OUT / "test_metrics_by_fold.csv", index=False)
        baseline.save(status, {"phase": "reestimating_states_and_subtypes", "completed": 5, "target": 5})
        from validate_reclustered_state_folds import run
        run(document.OUT / "cell_state_annotation", document.OUT, document.STATE_COUNTS, OUT)
        baseline.save(status, {"phase": "complete", "completed": 5, "target": 5})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    if args.init:
        print("Prepared", len(initialize()["folds"]), "mutually exclusive test folds")
    elif args.seed is not None:
        if args.destination is None:
            parser.error("--destination is required with --seed")
        run_fold(args.seed, args.destination)
    else:
        batch()
