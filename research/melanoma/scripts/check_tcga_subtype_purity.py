"""Match GDC PanCanAtlas ABSOLUTE estimates to SKCM tumor samples by vial barcode."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from scipy.stats import kruskal


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/research_sources/tcga_purity_20261120"
FILE = SOURCE / "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"
URL = "https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5"
OUTPUTS = ROOT / "outputs"
OLD = OUTPUTS / "exploratory_old_423_20261118/document_state_improvement_20261119"
PREPARED = {"old_423": "data_preparation_paper_20261115", "corrected_455": "data_preparation_paper_20261118_corrected"}


def compare_subtypes(folder, matches):
    labels = pd.read_json(folder / "patient_predictions.json", orient="table")
    assert labels.index.is_unique and labels.index.equals(matches.index)
    frame = labels[["document_subtype", "split"]].join(matches[["absolute_tumor_purity"]])
    comparisons = {}
    for split, data in frame.groupby("split"):
        groups = {name: group.absolute_tumor_purity.dropna() for name, group in data.groupby("document_subtype")}
        comparison = kruskal(*groups.values()) if len(groups) >= 2 and all(len(x) >= 2 for x in groups.values()) else None
        comparisons[split] = {
            "n": len(data),
            "groups": {label: {"n_with_purity": len(x), "median": float(x.median()) if len(x) else None}
                       for label, x in groups.items()},
            "kruskal_p": float(comparison.pvalue) if comparison is not None else None,
        }
    write_json(folder / "subtype_absolute_purity_20261120.json", {
        "source": URL,
        "matching": "Exact 16-character TCGA sample/vial barcode shared with the GDC ABSOLUTE DNA aliquot; no patient-level fallback",
        "scope": "Compare molecular ABSOLUTE purity among fixed subtypes. Pathology percent remains a separate measure.",
        "results": comparisons,
    })
    return comparisons


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    source = FILE if FILE.exists() else FILE.with_suffix(".txt.part")
    table = pd.read_csv(source, sep="\t", dtype={"sample": str, "array": str})
    assert len(table) == 10786 and table["sample"].is_unique
    assert table.purity.dropna().between(0, 1).all()
    if source != FILE:
        source.rename(FILE)

    standard_barcode = table["sample"].str.fullmatch(
        r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-\d{2}[A-Z]-\d{2}[A-Z]-[A-Z0-9]{4}-\d{2}")
    valid = table.loc[standard_barcode].dropna(subset=["purity"]).assign(sample_id=lambda x: x["sample"].str[:16])
    unique = valid.loc[~valid.sample_id.duplicated(keep=False)].set_index("sample_id")
    matches = {}
    report = {}
    for version, dataset in PREPARED.items():
        patients = pd.read_csv(OUTPUTS / dataset / "patient_clinical.csv", index_col="sample_id")
        assert patients.index.is_unique and (patients.index.str.len() == 16).all()
        result = unique[["sample", "call status", "purity"]].reindex(patients.index).rename(columns={
            "sample": "absolute_dna_aliquot", "call status": "absolute_call_status", "purity": "absolute_tumor_purity"})
        result["pathology_tumor_cell_percent"] = patients.pathology_tumor_cell_percent
        mapped = result.absolute_dna_aliquot.dropna()
        assert mapped.str[:16].tolist() == mapped.index.tolist()
        result.to_csv(SOURCE / f"{version}_sample_vial_matches.csv")
        matches[version] = result
        report[version] = {"sample_count": len(result), "molecular_purity_matches": len(mapped),
                           "ambiguous_vial_matches": int(result.index.isin(valid.loc[valid.sample_id.duplicated(keep=False), "sample_id"]).sum())}

    shared = matches["corrected_455"].reindex(matches["old_423"].index)
    pd.testing.assert_frame_equal(shared.iloc[:, :3], matches["old_423"].iloc[:, :3])
    old_pathology = matches["old_423"].pathology_tumor_cell_percent
    new_pathology = shared.pathology_tumor_cell_percent
    both_reported = old_pathology.notna() & new_pathology.notna()
    pd.testing.assert_series_equal(old_pathology[both_reported], new_pathology[both_reported])
    report["old_423"]["pathology_values_added_by_corrected_source"] = int((old_pathology.isna() & new_pathology.notna()).sum())
    report["old_423"]["subtype_comparison"] = compare_subtypes(OLD, matches["old_423"])
    write_json(SOURCE / "source_and_coverage.json", {
        "source": URL,
        "sha256": hashlib.sha256(FILE.read_bytes()).hexdigest(),
        "source_records": len(table), "cohorts": report,
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
