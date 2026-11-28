"""Turn local held-out predictions into de-identified reference series for the report."""
import argparse
import json
from pathlib import Path

from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path, help="JSON rows from the WebAssembly held-out replay")
    parser.add_argument("endpoints", type=Path, help="Ordered local CSV containing survival_times and event")
    args = parser.parse_args()
    target = Path(__file__).resolve().parent.parent / "dist" / "research-model.json"
    model = json.loads(target.read_text(encoding="utf-8"))
    preds = pd.DataFrame(json.loads(args.replay.read_text(encoding="utf-8"))).sort_values("i")
    endpoints = pd.read_csv(args.endpoints)
    assert preds.i.to_list() == list(range(len(endpoints))) and len(endpoints) == 90
    test = endpoints.join(preds.set_index("i"), validate="one_to_one")
    lower = test.score < model["threshold"]
    assert (lower == test.group.eq("lower")).all() and lower.any() and (~lower).any()
    comparison = logrank_test(test[lower].survival_times, test[~lower].survival_times,
                              test[lower].event, test[~lower].event)
    curves = []
    for flag in (True, False):
        subset = test[lower == flag]
        km = KaplanMeierFitter().fit(subset.survival_times / 365.25, subset.event)
        # Plot cohort summaries at one-month intervals without exporting individual event times.
        time_grid = np.arange(0, int(km.timeline[-1] * 12) + 1) / 12
        series = [[round(t, 6), round(p, 8)] for t, p in zip(time_grid, km.predict(time_grid))]
        curves.append({"group": "lower" if flag else "higher", "n": len(subset), "curve": series})
    c_index = float(concordance_index(test.survival_times, -test.score, test.event))
    model["km"] = {"source": "TCGA-SKCM 留出测试组", "n": len(test), "p": float(comparison.p_value),
                   "groups": curves, "resolution": "monthly",
                   "inference": "WebAssembly expression-only inference on fixed held-out samples",
                   "cIndex": c_index}
    target.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print({"c_index": c_index, "log_rank_p": float(comparison.p_value), "groups": [c["n"] for c in curves]})


if __name__ == "__main__":
    main()
