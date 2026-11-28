"""Score pathways by patient and compare the archived held-out subtypes."""
import argparse
import json
from pathlib import Path

from anndata import read_h5ad
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from statsmodels.stats.multitest import multipletests


def single_sample_enrichment(x, panels):
    # Sum the hit-minus-miss running statistic over the ranked genes.
    # Divide by gene count so the scale is comparable between samples.
    scores = np.empty((len(x), len(panels)))
    for i, row in enumerate(x):
        order = np.argsort(-row, kind="stable")
        weights = rankdata(row, method="average")[order] ** .25
        for j, mask in enumerate(panels):
            hit = mask[order]
            hit_weights = np.where(hit, weights, 0)
            running = hit_weights/hit_weights.sum() - (~hit)/(len(hit)-hit.sum())
            scores[i,j] = np.cumsum(running).mean()
    return scores


def run(expression, assignments, panels_file, output):
    bulk = read_h5ad(expression)
    patients = pd.read_csv(assignments).set_index("sample_id")
    assert bulk.obs_names.equals(patients.index) and bulk.var_names.is_unique
    genes = bulk.var_names.to_numpy()
    order = np.argsort(genes,kind="stable")
    genes = genes[order]
    x = bulk.X[:,order].toarray()
    assert np.all(np.isfinite(x))
    panels = json.loads(panels_file.read_text(encoding="utf-8"))["panels"]
    masks = [np.isin(genes,gene_list) for gene_list in panels.values()]
    assert all(2<=mask.sum()<len(genes) for mask in masks), dict(zip(panels,[int(m.sum()) for m in masks]))
    scores = pd.DataFrame(single_sample_enrichment(x,masks),index=patients.index,columns=panels)
    assert np.isfinite(scores.values).all()
    result = []
    test = patients.split.eq("test")
    group = patients.marker_reclustered_subtype.astype(str)
    assert int(test.sum())==90 and set(group[test])=={"1","2"}
    for j, name in enumerate(panels):
        first=scores.loc[test & group.eq("1"),name]
        second=scores.loc[test & group.eq("2"),name]
        stat,p = mannwhitneyu(first,second,alternative="two-sided")
        result.append(dict(pathway=name,genes_available=int(masks[j].sum()),genes_in_panel=len(panels[name]),
                           S1_n=len(first),S2_n=len(second),S1_median=first.median(),S2_median=second.median(),
                           rank_biserial=2*stat/(len(first)*len(second))-1,p=p))
    stats = pd.DataFrame(result)
    stats["BH_q"] = multipletests(stats.p,method="fdr_bh")[1]
    scores.join(patients[["split","marker_reclustered_subtype"]]).to_csv(
        output / "patient_ssgsea_scores.csv",encoding="utf-8-sig")
    stats.to_csv(output / "test_subtype_pathway_comparison.csv",index=False,encoding="utf-8-sig")


def main():
    config = Path(__file__).resolve().parent / "config"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expression", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--panels", type=Path, default=config / "patient_pathway_panels.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.expression, args.assignments, args.panels, args.output)


if __name__ == "__main__":
    main()
