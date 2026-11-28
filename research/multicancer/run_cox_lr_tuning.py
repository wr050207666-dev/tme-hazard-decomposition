import csv
import math
from pathlib import Path

from cohort_inputs import ROOT, read_json, write_json
import numpy as np
import pandas as pd
import torch
from lifelines.utils import concordance_index
from scsurv.exp import scSurvExperiment

BASE = ROOT / "outputs" / "paper_baseline_seed0"
OUT = ROOT / "outputs" / "cox_lr_tuning_20261125"
COHORTS = ("STAD", "OV", "KIRC")
DEFAULT = 0.0001
RATES = (DEFAULT, 0.00003, 0.0003)
SPLITS = (0, 1, 2)
GROUPS = ("train", "validation", "test")
MODEL_KEYS = (
    "x_dim", "z_dim", "h_dim", "num_enc_z_layers", "num_dec_z_layers",
    "num_dec_p_layers", "num_dec_b_layers",
)
RISK_DRAWS = 16
RNG_SEED = 20261125


def cpu_loader(*args, **kwargs):
    if kwargs.get("num_workers") == 8:
        kwargs.update(num_workers=0, pin_memory=False)
    return original_loader(*args, **kwargs)


def load_experiment(data_dir, params, patients, cell_manifest):
    sc = np.load(data_dir / "sc_counts.npy")
    bulk = np.load(data_dir / "bulk_counts.npy")
    meta = read_json(data_dir / "inputs.json")
    if list(sc.shape) != meta["sc_shape"] or list(bulk.shape) != meta["bulk_shape"]:
        raise ValueError("Count matrix dimensions differ from the baseline manifests.")
    if list(patients.index) != meta["patient_order"] or list(cell_manifest.index) != meta["cell_order"]:
        raise ValueError("Baseline count matrix row order does not match the saved annotations.")
    labels = cell_manifest[params["batch_key"]].to_numpy()
    if pd.isna(labels).any():
        raise ValueError("Missing reference sample label.")
    batch = torch.from_numpy((labels[:, None] == np.unique(labels)).astype(np.float32))
    return scSurvExperiment(
        model_params={key: params[key] for key in MODEL_KEYS},
        x_count=torch.from_numpy(sc),
        bulk_count=torch.from_numpy(bulk),
        survival_time=torch.from_numpy(patients["survival_times"].to_numpy()),
        cutting_off_0_1=torch.from_numpy(patients["event"].to_numpy()),
        x_batch_size=params["x_batch_size_scSurv"],
        checkpoint=None,
        usePoisson_sc=params["usePoisson_sc"],
        batch_onehot=batch,
        spatial_count=None,
        method=params["method"],
        use_val_loss_mean=params["use_val_loss_mean:"],
    )


@torch.inference_mode()
def score(exp, group):
    model = exp.scsurv.eval()
    cells = exp.x_data_manager
    x = getattr(cells, f"{group}_x").to(exp.device)
    batch = getattr(cells, f"{group}_batch_onehot").to(exp.device)
    idx = getattr(exp.bulk_data_manager, f"{group}_idx")
    draws = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(RNG_SEED)
        z, distribution = model.enc_z(torch.cat((x, batch), dim=-1))
        for _ in range(RISK_DRAWS):
            risk = (model.dec_z2p_bulk(z) * model.dec_beta_z(z).squeeze(-1)).sum(dim=1)
            draws.append(risk.cpu()[idx])
            z = distribution.rsample()
    risks = torch.stack(draws).mean(dim=0).numpy()
    if not np.isfinite(risks).all():
        raise ValueError("Non-finite patient risk score.")
    c_index = concordance_index(
        exp.survival_time.cpu()[idx].numpy(), -risks,
        exp.cutting_off_0_1.cpu()[idx].numpy(),
    )
    return float(c_index), risks


def verify_score(exp):
    # Confirm that the shortened prediction path gives the very same first draw.
    model = exp.scsurv.eval()
    x = exp.x_data_manager.validation_x.to(exp.device)
    batch = exp.x_data_manager.validation_batch_onehot.to(exp.device)
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(RNG_SEED)
        full = model(x, batch)
        torch.manual_seed(RNG_SEED)
        z, _ = model.enc_z(torch.cat((x, batch), dim=-1))
        risk = (model.dec_z2p_bulk(z) * model.dec_beta_z(z).squeeze(-1)).sum(dim=1)
        torch.testing.assert_close(risk, (full[3] * full[-1]).sum(dim=1), atol=0, rtol=0)


def fit(exp, initial_weights, params, epoch_limit, directory, rate):
    checkpoint = directory / f"lr_{rate:.5f}.pt"
    exp.scsurv.load_state_dict(initial_weights)
    exp.scsurv.hazard_beta_z_mode()
    torch.manual_seed(0)
    exp.checkpoint = str(checkpoint)
    exp.initialize_optimizer(rate)
    exp.initialize_loader(params["x_batch_size_scSurv"])
    print(f"  fit lr={rate:g}", flush=True)
    last_epoch = exp.train_total(epoch_limit, params["patience"])
    exp.scsurv.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    validation, _ = score(exp, "validation")
    if not math.isfinite(validation):
        raise ValueError("Invalid validation C-index.")
    return {"lr": rate, "validation_c_index": validation, "epochs": last_epoch + 1,
            "checkpoint": str(checkpoint)}


def run_cohort(project):
    cohort = BASE / project
    attempt = cohort / "attempt_01"
    data_dir = cohort / "inputs"
    baseline = read_json(attempt / "result.json")
    params = baseline["official_parameters"]
    if params["3rd_lr"] != DEFAULT:
        raise ValueError("Unexpected Cox default.")
    patients = pd.DataFrame(read_json(data_dir / "patient_input.json")["patients"]).set_index("patient")
    cells = pd.read_csv(data_dir / "reference_cells.csv", index_col="cell_id", dtype=str)
    event = patients["event"].to_numpy()
    exp = load_experiment(data_dir, params, patients, cells)
    verify_score(exp)
    source = attempt / "scsurv_checkpoint_2nd_end.pt"
    weights = torch.load(source, map_location="cpu", weights_only=True)
    frozen = None
    results = []
    for seed in SPLITS:
        directory = OUT / project / f"split_{seed}"
        directory.mkdir(parents=True, exist_ok=True)
        print(f"{project} split={seed}", flush=True)
        exp.bulk_data_split(seed, params["bulk_validation_num_or_ratio"],
                            params["bulk_test_num_or_ratio"], event)
        indices = {group: getattr(exp.bulk_data_manager, f"{group}_idx").numpy() for group in GROUPS}
        if sorted(np.concatenate(list(indices.values()))) != list(range(len(patients))):
            raise ValueError("Overlapping or missing patients in the current split.")
        if seed == 0:
            manifest = pd.read_csv(attempt / "patient_splits.csv")
            for group, idx in indices.items():
                expected = manifest.loc[manifest["split"] == group, "matrix_row_zero_based"].to_numpy()
                np.testing.assert_array_equal(idx, expected)
        parts = [patients.iloc[idx][["survival_times", "event"]].assign(split=group)
                 for group, idx in indices.items()]
        pd.concat(parts).to_csv(directory / "patient_splits.csv")
        candidates = [
            fit(exp, weights, params, baseline["epoch_ceiling"], directory, rate)
            for rate in (RATES if seed == 0 else dict.fromkeys((DEFAULT, frozen)))
        ]
        if seed == 0:
            frozen = max(candidates, key=lambda item: item["validation_c_index"])["lr"]
        write_json(directory / "selection.json", {
            "reference_checkpoint": str(source),
            "selected_lr": frozen,
            "selected_on_split": 0,
            "rule": "Maximum validation C-index on split 0; ties prefer the default. Splits 1 and 2 use the frozen rate.",
            "candidates": candidates,
        })
        scores = {}
        test_rows = patients.iloc[indices["test"]][["survival_times", "event"]].copy()
        for item in candidates:
            rate = item["lr"]
            if rate not in (DEFAULT, frozen):
                continue
            exp.scsurv.load_state_dict(torch.load(item["checkpoint"], map_location="cpu", weights_only=True))
            c_index, risks = score(exp, "test")
            scores[rate] = c_index
            test_rows[f"risk_lr_{rate:.5f}"] = risks
        test_rows.to_csv(directory / "test_patient_risks.csv")
        control = candidates[0]
        selected = next(item for item in candidates if item["lr"] == frozen)
        row = dict(
            cohort=project, split_seed=seed, selected_lr=frozen,
            original_test_c_index=baseline["groups"]["test"]["c_index"] if seed == 0 else None,
            default_validation=control["validation_c_index"],
            selected_validation=selected["validation_c_index"],
            default_test=scores[DEFAULT], selected_test=scores[frozen],
            difference=scores[frozen] - scores[DEFAULT],
            test_patients=len(test_rows), test_events=int(test_rows["event"].sum()),
        )
        write_json(directory / "test_result.json", row)
        print(row, flush=True)
        results.append(row)
    return results


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    original_loader = torch.utils.data.DataLoader
    torch.utils.data.DataLoader = cpu_loader
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows = []
    for name in COHORTS:
        rows.extend(run_cohort(name))
        with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

