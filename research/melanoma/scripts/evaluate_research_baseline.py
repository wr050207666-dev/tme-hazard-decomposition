"""Evaluate saved full-reference scSurv risk with frozen historical outcomes.

The reconstructed split is the historical event-stratified seed=0 split.
Expression was available to transductive deconvolution; no claim of external
patient validation is made. Never infer a split by sorting risk scores.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".analysis_deps"))
from sksurv.metrics import cumulative_dynamic_auc
from sksurv.util import Surv
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "outputs/research_v1"


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def historical_split(event, seed=0):
    rng = np.random.RandomState(seed)
    groups = [rng.permutation(np.where(event == k)[0]) for k in [0, 1]]
    val = np.concatenate([g[:int(len(g)*.2)] for g in groups])
    test = np.concatenate([g[int(len(g)*.2):2*int(len(g)*.2)] for g in groups])
    train = np.concatenate([g[2*int(len(g)*.2):] for g in groups])
    for ix in [val, test, train]:
        rng.shuffle(ix)
    return {"train":train, "validation":val, "test":test}


def safe_cindex(time, event, risk):
    try:
        return float(concordance_index(time, -risk, event))
    except ZeroDivisionError:
        return None


def bootstrap_cindex(time, event, risk, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        ix = rng.integers(0, len(time), len(time))
        c = safe_cindex(time[ix], event[ix], risk[ix])
        if c is not None:
            values.append(c)
    return {"lower":float(np.quantile(values, .025)), "upper":float(np.quantile(values, .975)),
            "valid_resamples":len(values), "method":"Percentile patient bootstrap of fixed predictions; not retraining uncertainty"}


def evaluate_prediction(train_time, train_event, time, event, risk, threshold):
    high = risk >= threshold
    p = None
    if high.any() and (~high).any():
        p = float(logrank_test(time[high], time[~high], event_observed_A=event[high], event_observed_B=event[~high]).p_value)
    ytrain = Surv.from_arrays(train_event.astype(bool), train_time)
    aucs = []
    for t in [365.25, 3*365.25, 5*365.25]:
        # Administrative truncation beyond horizon keeps all known dynamic controls
        # while avoiding extrapolation of the training censoring distribution.
        cap = min(t + 1., np.nextafter(float(train_time.max()), 0))
        tt = np.minimum(time, cap)
        ee = event.astype(bool) & (time <= cap)
        entry = {"time_days":t, "years":t/365.25,
                 "cases":int(((time <= t) & event.astype(bool)).sum()), "controls":int((time > t).sum())}
        try:
            if cap <= t:
                raise ValueError("Horizon outside training follow-up support")
            value, _ = cumulative_dynamic_auc(ytrain, Surv.from_arrays(ee, tt), risk, [t])
            entry["auc"] = float(value[0]); entry["status"] = "ok"
        except ValueError as exc:
            entry["auc"] = None; entry["status"] = str(exc)
        aucs.append(entry)
    return {"n":len(time), "events":int(event.sum()), "c_index":safe_cindex(time,event,risk),
            "logrank_p_train_median_cut":p, "high_n":int(high.sum()), "low_n":int((~high).sum()), "auc":aucs}


def main():
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "fig").mkdir(exist_ok=True)
    a = sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_sc_after_scsurv.h5ad")
    b = sc.read_h5ad(ROOT / "outputs/SKCM/SKCM_bulk_after_scsurv.h5ad")
    weights = np.asarray(a.obsm["map2bulk"], dtype=np.float64)
    beta = a.obs.raw_beta_z.to_numpy(dtype=np.float64)
    risk = weights.T @ beta
    stored = b.obs.risk_score.to_numpy()
    assert weights.shape == (a.n_obs,b.n_obs)
    assert np.isfinite(weights).all() and weights.min() >= 0
    assert np.max(np.abs(weights.sum(axis=0)-1)) < 1e-5
    assert np.max(np.abs(risk-stored)) < 1e-5
    event = (b.obs.vital_status == "Dead").to_numpy(dtype=int)
    time = b.obs.survival_times.to_numpy(dtype=float)
    splits = historical_split(event)
    allids = np.concatenate(list(splits.values()))
    assert len(np.unique(allids)) == len(time) == len(allids)
    tr = splits["train"]
    threshold = float(np.median(risk[tr]))
    table = b.obs.copy()
    table["split"] = ""
    table["risk_full_reference"] = risk
    table["high_risk_train_cut"] = risk >= threshold
    for name, ix in splits.items():
        table.iloc[ix, table.columns.get_loc("split")] = name
    table.to_json(OUT / "patient_predictions.json", orient="table", indent=2)
    metrics = {}
    for name, ix in {**splits,"all_descriptive":np.arange(len(time))}.items():
        metrics[name] = evaluate_prediction(time[tr],event[tr],time[ix],event[ix],risk[ix],threshold)
        metrics[name]["bootstrap_fixed_prediction_ci"] = bootstrap_cindex(time[ix],event[ix],risk[ix])
    result = {"split_seed":0, "risk_definition":"saved_map2bulk.T @ saved_raw_beta_z; full reference cells",
        "risk_threshold_train_median":threshold,
        "max_weight_sum_error":float(np.max(np.abs(weights.sum(axis=0)-1))),
        "max_saved_risk_error":float(np.max(np.abs(risk-stored))),
        "metrics":metrics,
        "limitations":["Transductive expression preprocessing/deconvolution; not independent external validation",
            "Historical log evaluated different reference-cell subsets and random latent samples",
            "C-index CI conditions on one fitted model and one split",
            "AUC uses training censoring distribution and horizon-specific administrative truncation"]}
    save_json(OUT / "baseline_metrics.json", result)
    fig, axes = plt.subplots(1, 3, figsize=(16,4.7))
    for ax, name in zip(axes[:2], ["all_descriptive", "test"]):
        ix = np.arange(len(time)) if name == "all_descriptive" else splits[name]
        for high, label, color in [(False,"Low", "#4c78a8"),(True,"High", "#e45756")]:
            selected = ix[(risk[ix] >= threshold) == high]
            KaplanMeierFitter().fit(time[selected]/365.25,event[selected],label=f"{label} (n={len(selected)})").plot_survival_function(ax=ax, color=color, ci_show=True)
        m = metrics[name]
        ax.set_title(f"{name}: C={m['c_index']:.3f}\nlog-rank p={m['logrank_p_train_median_cut']:.2g}")
        ax.set_xlabel("Years from recorded survival origin"); ax.set_ylabel("Estimated survival")
    for name in ["train","validation","test"]:
        rows = metrics[name]["auc"]
        axes[2].plot([r["years"] for r in rows],[r["auc"] if r["auc"] is not None else np.nan for r in rows],marker="o",label=name)
    axes[2].axhline(.5,color="grey",ls="--"); axes[2].set_ylim(0,1)
    axes[2].set_xlabel("Prediction horizon (years)"); axes[2].set_ylabel("Cumulative/dynamic IPCW AUC"); axes[2].legend()
    fig.tight_layout(); fig.savefig(OUT / "fig/02_baseline_survival.png", dpi=150); plt.close(fig)
    print(json.dumps(result,ensure_ascii=True,indent=2),flush=True)


if __name__ == "__main__":
    main()
