from statistics import mean

import pandas as pd
import torch

import run_cox_lr_tuning as common
from cohort_inputs import ROOT, read_json, write_json

BASE = ROOT / "outputs" / "LUSC_GSE148071_seed0_20261125"
OUT = ROOT / "outputs" / "LUSC_cox_tuning_20261125"
SPLIT_SEEDS = (0, 1, 2, 3, 4)
DEFAULT = "default"


def configure_cox_forward(exp):
    """Keep the author Cox computation and skip the unused gene reconstruction."""
    model = exp.scsurv
    model.hazard_beta_z_mode()

    def cox_forward(x, batch):
        z, qz = model.enc_z(torch.cat((x, batch), dim=-1))
        proportions = model.dec_z2p_bulk(z)
        beta = model.dec_beta_z(z).squeeze()
        return z, qz, None, proportions, None, None, None, None, None, None, beta

    data = exp.x_data_manager
    x = data.train_x[:500]
    batch = data.train_batch_onehot[:500]
    names = tuple(model.dec_beta_z.parameters())
    idx = exp.bulk_data_manager.train_idx

    def check(forward):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            output = forward(x, batch)
            risk = (output[3] * output[-1]).sum(dim=1)
            loss = exp.calc_hazard_loss_beta_z(
                risk, exp.survival_time, exp.cutting_off_0_1, idx, exp.method,
            )[0]
            gradients = torch.autograd.grad(loss, names)
            return (risk, loss, *gradients)

    for actual, expected in zip(check(cox_forward), check(model.forward)):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    model.forward = cox_forward
    print("Verified identical author and Cox-only predictions, loss and gradients.", flush=True)


def fit(exp, init, params, directory, candidate):
    name, max_epochs, decay = candidate
    path = directory / f"{name}.pt"
    exp.scsurv.load_state_dict(init)
    exp.scsurv.hazard_beta_z_mode()
    torch.manual_seed(0)
    exp.initialize_optimizer(params["3rd_lr"])
    for group in exp.scsurv_optimizer.param_groups:
        group["weight_decay"] = decay
    exp.initialize_loader(params["x_batch_size_scSurv"])
    exp.checkpoint = str(path)
    print(f"Fit {name}, epoch cap {max_epochs}, weight decay {decay:g}", flush=True)
    last_epoch = exp.train_total(max_epochs, params["patience"])
    exp.scsurv.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    score, _ = common.score(exp, "validation")
    if not 0 <= score <= 1:
        raise ValueError(f"Invalid validation C-index for {name}.")
    return dict(name=name, epoch_cap=max_epochs, weight_decay=decay, epochs=last_epoch+1,
                validation_c_index=score, checkpoint=path.name)


def get_splits(exp, params, patients, seed):
    events = patients["event"].to_numpy()
    exp.bulk_data_split(seed, params["bulk_validation_num_or_ratio"],
                       params["bulk_test_num_or_ratio"], events)
    indices = {group: getattr(exp.bulk_data_manager, f"{group}_idx").tolist()
               for group in common.GROUPS}
    if sorted(idx for rows in indices.values() for idx in rows) != list(range(len(patients))):
        raise ValueError("The patient groups do not form an exact partition.")
    if seed == 0:
        expected = pd.read_csv(BASE / "attempt_01" / "patient_splits.csv")
        for group, rows in indices.items():
            original = expected.loc[expected["split"] == group, "matrix_row_zero_based"].tolist()
            if original != rows:
                raise ValueError(f"Seed 0 {group} group differs from the original run.")
    return indices


def main():
    common.original_loader = torch.utils.data.DataLoader
    torch.utils.data.DataLoader = common.cpu_loader
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=False)
    source = BASE / "attempt_01"
    data = BASE / "inputs"
    baseline = read_json(source / "result.json")
    params = baseline["official_parameters"]
    candidates = (
        (DEFAULT, baseline["epoch_ceiling"], 0.01),
        ("epoch15", 15, 0.01),
        ("epoch25", 25, 0.01),
        ("decay1", baseline["epoch_ceiling"], 1.0),
        ("decay5", baseline["epoch_ceiling"], 5.0),
        ("epoch15_decay5", 15, 5.0),
    )
    checkpoint = source / "scsurv_checkpoint_2nd_end.pt"
    write_json(OUT / "protocol.json", dict(
        reference=baseline["reference"], source_limits=baseline["source_limits"],
        inputs=str(data), phase_2_checkpoint=str(checkpoint), learning_rate=params["3rd_lr"],
        patient_split_seeds=list(SPLIT_SEEDS), training_rng=0,
        early_stopping_patience=params["patience"],
        candidates=[dict(name=name, epoch_cap=limit, weight_decay=decay)
                    for name, limit, decay in candidates],
        selection="For each split separately, maximize validation C-index, prefer default on ties.",
        test="Evaluate the default and selected settings on the same held-out patients after selection for all five splits.",
        scoring=f"Mean of {common.RISK_DRAWS} latent draws for each patient before C-index; same fixed RNG for both models.",
        scoring_seed=common.RNG_SEED,
        split_scope="Cox outcomes; saved VAE and deconvolution were fitted before the Cox split. Test sets can overlap across splits.",
    ))
    patients = pd.DataFrame(read_json(data / "patient_input.json")["patients"]).set_index("patient")
    cells = pd.read_csv(data / "reference_cells.csv", index_col="cell_id", dtype=str)
    exp = common.load_experiment(data, params, patients, cells)
    if exp.device.type != "cpu":
        raise ValueError("This run's seeded scoring protocol expects the audited CPU environment.")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    exp.scsurv.load_state_dict(weights)
    common.verify_score(exp)
    get_splits(exp, params, patients, SPLIT_SEEDS[0])
    configure_cox_forward(exp)

    selections = {}
    for seed in SPLIT_SEEDS:
        directory = OUT / f"split_{seed}"
        directory.mkdir()
        indices = get_splits(exp, params, patients, seed)
        fields = ["survival_times", "event"]
        pd.concat([patients.iloc[rows][fields].assign(split=group)
                   for group, rows in indices.items()]).to_csv(directory / "patient_splits.csv")
        print(f"Split {seed}: fitting Cox candidates; test scoring deferred.", flush=True)
        fitted = []
        for candidate in candidates:
            record = fit(exp, weights, params, directory, candidate)
            fitted.append(record)
            pd.DataFrame(fitted).to_csv(directory / "validation.csv", index=False)
            print(f"Validation {record['name']} {record['validation_c_index']:.6f}", flush=True)
        selected = max(fitted, key=lambda row: row["validation_c_index"])
        selections[seed] = selected
        write_json(directory / "selection.json", selected)
        print(f"Selected {selected['name']} for split {seed}.", flush=True)

    rows = []
    for seed in SPLIT_SEEDS:
        directory = OUT / f"split_{seed}"
        idx = get_splits(exp, params, patients, seed)["test"]
        risk_table = patients.iloc[idx][["survival_times", "event"]].copy()
        selected = selections[seed]["name"]
        scores = {}
        for name in dict.fromkeys((DEFAULT, selected)):
            exp.scsurv.load_state_dict(torch.load(directory / f"{name}.pt", map_location="cpu", weights_only=True))
            scores[name], risk_table[f"risk_{name}"] = common.score(exp, "test")
        risk_table.to_csv(directory / "test_patient_risks.csv")
        row = dict(seed=seed, selected=selected,
                   default_test=scores[DEFAULT], selected_test=scores[selected],
                   difference=scores[selected]-scores[DEFAULT],
                   test_patients=len(idx), test_events=int(risk_table["event"].sum()))
        rows.append(row)
        write_json(directory / "test_result.json", row)
        print(row, flush=True)

    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "summary.json", dict(
        splits=len(rows), original_seed0_report=baseline["groups"]["test"]["c_index"],
        default_mean=mean(row["default_test"] for row in rows),
        selected_mean=mean(row["selected_test"] for row in rows),
        average_difference=mean(row["difference"] for row in rows),
        increases=sum(row["difference"]>0 for row in rows),
        ties=sum(row["difference"]==0 for row in rows),
        decreases=sum(row["difference"]<0 for row in rows),
    ))


if __name__ == "__main__":
    main()

