"""Run the vendored scSurv pipeline on a synthetic example or supplied AnnData files."""
import argparse
import json
import os
from pathlib import Path
import random
from unittest.mock import patch

import anndata
import numpy as np
import pandas as pd
from scipy import sparse
import torch

from vendor.scsurv.dataset import BulkDataManager


def synthetic_data():
    rng = np.random.default_rng(20261127)
    genes = [f"gene_{i:02}" for i in range(30)]
    cell_types = rng.integers(0, 2, size=1800)
    reference_rates = np.vstack([np.r_[np.full(15, 3.0), np.ones(15)],
                                 np.r_[np.ones(15), np.full(15, 3.0)]])
    sc = anndata.AnnData(rng.poisson(reference_rates[cell_types]).astype(np.int32))
    sc.obs_names = [f"cell_{i:04}" for i in range(sc.n_obs)]
    sc.obs["samples"] = [f"batch_{i % 4}" for i in range(sc.n_obs)]
    fractions = rng.uniform(0.05, 0.95, 60)
    bulk_rates = fractions[:, None] * reference_rates[0] + (1 - fractions[:, None]) * reference_rates[1]
    bulk = anndata.AnnData(rng.poisson(bulk_rates * 100).astype(np.int32))
    bulk.obs_names = [f"sample_{i:03}" for i in range(bulk.n_obs)]
    bulk.obs["survival_times"] = rng.uniform(100, 2000, bulk.n_obs)
    bulk.obs["event"] = np.tile([0, 1], bulk.n_obs // 2)
    sc.var_names = bulk.var_names = genes
    return sc, bulk


def read_inputs(args):
    if args.synthetic:
        return synthetic_data()
    sc = anndata.read_h5ad(args.single_cell)
    bulk = anndata.read_h5ad(args.bulk)
    if not args.preprocessed:
        from vendor.scsurv import workflow

        sc, bulk = workflow.scSurv_preprocess(sc, bulk, n_top_genes=args.genes)
    return sc, bulk


def validate(sc, bulk, batch, time, event):
    for matrix in (sc, bulk):
        if not matrix.obs_names.is_unique or not matrix.var_names.is_unique:
            raise ValueError("Observation and gene names must be unique.")
        values = matrix.X.data if sparse.issparse(matrix.X) else matrix.X
        if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
            raise ValueError("AnnData X must contain finite, nonnegative raw integer counts.")
        if (np.asarray(matrix.X.sum(axis=1)).ravel() <= 0).any():
            raise ValueError("Each cell and bulk sample must have nonzero counts after gene selection.")
    if not sc.n_vars or not sc.var_names.equals(bulk.var_names):
        raise ValueError("The same genes must appear in the same order in both matrices.")
    if sc.n_obs - int(0.1 * sc.n_obs) - int(0.05 * sc.n_obs) < 1000:
        raise ValueError("The original scSurv VAE needs at least 1,000 training cells for its first batch.")
    if batch not in sc.obs or sc.obs[batch].isna().any():
        raise ValueError(f"Single-cell obs must contain a complete {batch!r} batch column.")
    if time not in bulk.obs or event not in bulk.obs:
        raise ValueError(f"Bulk obs must contain {time!r} and {event!r}.")
    days = bulk.obs[time].to_numpy(dtype=float)
    observed = bulk.obs[event].to_numpy(dtype=float)
    if not np.isfinite(days).all() or (days <= 0).any():
        raise ValueError("Survival times must be finite and positive.")
    if not np.isin(observed, [0, 1]).all() or observed.sum() < 5 or len(days) < 10:
        raise ValueError("Use event=1 for a death and event=0 for censoring, with at least five events.")
    bulk.obs[time] = days
    bulk.obs[event] = observed.astype(np.int32)
    sc.obs[batch] = sc.obs[batch].astype(str)


def train(args, sc, bulk, seed):
    from vendor.scsurv import workflow

    result_dir = args.output / f"seed_{seed:03}"
    result_dir.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    days = torch.as_tensor(bulk.obs[args.time_column].to_numpy())
    events = torch.as_tensor(bulk.obs["scsurv_input_event"].to_numpy())
    split = BulkDataManager(torch.ones((bulk.n_obs, 1)), days, events)
    split.bulk_split(seed, 0.2, 0.2, events)
    groups = ("train", "validation", "test")
    members = {name: getattr(split, f"{name}_idx").tolist() for name in groups}
    for name, indexes in members.items():
        if not any(events[i] == 1 and (days[indexes] > days[i]).any() for i in indexes):
            raise ValueError(f"The {name} split has no comparable survival pairs for seed {seed}.")

    original_loader = torch.utils.data.DataLoader

    def local_loader(*positional, **keywords):
        keywords.update(num_workers=0, pin_memory=False)
        return original_loader(*positional, **keywords)

    with patch.object(torch.utils.data, "DataLoader", local_loader):
        _, _, parameters, _, experiment = workflow.run_scSurv(
            sc, bulk, str(result_dir / "scsurv.pt"), args.epochs, args.batch_column,
            bulk_seed=seed, survival_time_label=args.time_column,
            survival_time_censor="scsurv_input_event",
        )
    patient_splits = []
    scores = {}
    for name in groups:
        indices = getattr(experiment.bulk_data_manager, f"{name}_idx").cpu().tolist()
        if indices != members[name]:
            raise RuntimeError(f"The upstream {name} split differed from its recorded manifest.")
        metric = experiment.evaluate_train() if name == "train" else experiment.evaluate(mode=name)
        scores[name] = float(-metric)
        if not 0 <= scores[name] <= 1:
            raise ValueError(f"Invalid C-index for {name}: {scores[name]}")
        patient_splits.extend({"sample": str(bulk.obs_names[i]), "split": name} for i in indices)
    pd.DataFrame(patient_splits).to_csv(result_dir / "patient_splits.csv", index=False)
    (result_dir / "metrics.json").write_text(json.dumps(
        {"seed": seed, "epochs": args.epochs, "synthetic": args.synthetic,
         "c_index": scores, "scsurv_parameters": parameters}, indent=2, allow_nan=False
    ) + "\n", encoding="utf-8")
    print(f"seed={seed} test C-index={scores['test']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--single-cell", type=Path)
    parser.add_argument("--bulk", type=Path)
    parser.add_argument("--preprocessed", action="store_true")
    parser.add_argument("--batch-column", default="samples")
    parser.add_argument("--time-column", default="survival_times")
    parser.add_argument("--event-column", default="event")
    parser.add_argument("--genes", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.synthetic and (args.single_cell or args.bulk)) or (
        not args.synthetic and not (args.single_cell and args.bulk)
    ):
        parser.error("Provide --synthetic or both --single-cell and --bulk.")
    if min(args.epochs, args.genes, args.runs, args.threads) < 1 or args.seed < 0:
        parser.error("Use positive settings and a nonnegative seed.")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(args.output.resolve() / "numba-cache"))
    torch.set_num_threads(args.threads)
    sc, bulk = read_inputs(args)
    validate(sc, bulk, args.batch_column, args.time_column, args.event_column)
    bulk.obs["scsurv_input_event"] = bulk.obs[args.event_column]
    for seed in range(args.seed, args.seed + args.runs):
        train(args, sc, bulk, seed)


if __name__ == "__main__":
    main()
