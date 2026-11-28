"""Export a de-identified case from the fixed TCGA-SKCM test replay."""

import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median


def public_case(replay, model):
    assert len(replay) == model["km"]["n"] == 90
    threshold = model["threshold"]
    groups = model["groups"]
    assert len(groups) == 8
    candidates = [entry for entry in replay if entry["score"] >= threshold]
    n_higher = next(group["n"] for group in model["km"]["groups"] if group["group"] == "higher")
    assert len(candidates) == n_higher
    group_median = median(entry["score"] for entry in candidates)
    selected = min(candidates, key=lambda entry: (abs(entry["score"] - group_median), entry["i"]))
    weights = selected["weights"]
    assert len(weights) == len(groups) and isclose(sum(weights), 1, abs_tol=1e-8)
    assert isclose(sum(weight * group["beta"] for group, weight in zip(groups, weights)),
                   selected["score"], abs_tol=1e-8)

    # Release rounded composition so the published values can be summed and reproduced.
    scale = 100000
    scaled = [value * scale for value in weights]
    units = [int(value) for value in scaled]
    greatest_remainders = sorted(range(len(units)), key=lambda i: scaled[i] - units[i], reverse=True)
    for i in greatest_remainders[:scale - sum(units)]:
        units[i] += 1
    rows = []
    for group, unit in zip(groups, units):
        abundance = unit / scale
        rows.append({**group, "abundance": abundance, "contribution": abundance * group["beta"]})
    score = sum(row["contribution"] for row in rows)
    assert score >= threshold and round(score, 3) == round(selected["score"], 3)
    return {
        "caseTitle": "项目案例 01",
        "cohort": "TCGA-SKCM 留出测试组",
        "selection": "选取较高风险组内评分最接近该组中位数的样本。",
        "source": "deidentified_project_case",
        "rows": rows,
        "score": score,
        "group": "higher",
        "threshold": threshold,
        "covered": len(model["genes"]),
        "genes": len(model["genes"]),
        "panels": [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    dist = Path(__file__).resolve().parent.parent / "dist"
    model = json.loads((dist / "research-model.json").read_text(encoding="utf-8"))
    replay = json.loads(args.replay.read_text(encoding="utf-8"))
    data = public_case(replay, model)
    target = dist / "project-case.json"
    target.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Exported a held-out case. Score: {data['score']:.3f}; group: {data['group']}.")


if __name__ == "__main__":
    main()
