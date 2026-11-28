"""Targeted checks for independent sample counting and v2 contribution integrity."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
from anndata import AnnData
from review_cell_states import state_metadata,paired_contrasts,contrast_summary,ANCHORS,OUT,ROOT
from evaluate_research_baseline import save_json


class StateReviewIntegrity(unittest.TestCase):
    def test_unused_categorical_samples_are_not_counted(self):
        obs=pd.DataFrame({"samples":pd.Categorical(["present"]*6,categories=["present","unused"]),
            "state":["S"]*6,"lineage":["T.CD8"]*6,"Cohort":["New"]*6,"treatment.group":["naive"]*6},index=[str(i) for i in range(6)])
        for name in ANCHORS:
            obs["anchor_"+name]=0.
        a=AnnData(np.ones((6,2)),obs=obs)
        anchors={name:(["g1","g2"],np.ones((6,2))) for name in ANCHORS}
        result=state_metadata(a,"state",anchors)[0]
        self.assertEqual(result["n_samples"],1)
        self.assertEqual(result["largest_sample_fraction"],1)
        self.assertEqual(result["effective_sample_number"],1)

    def test_pairing_compares_same_sample_and_lineage(self):
        frame=pd.DataFrame({"samples":["a"]*6+["b"]*6})
        labels=np.array(["S"]*3+["R"]*3+["S"]*3+["R"]*3)
        # Between-sample baseline differs greatly; true within-sample difference=2.
        value=np.array([12]*3+[10]*3+[102]*3+[100]*3)
        pairs=paired_contrasts(frame,labels,"S",value,min_cells=3)
        self.assertEqual(len(pairs),2)
        np.testing.assert_allclose([p["difference"] for p in pairs],[2,2])
        summary=contrast_summary(pairs,sd=2)
        self.assertEqual(summary["median_effect_SD"],1)
        self.assertEqual(summary["positive_sample_fraction"],1)
        self.assertEqual(paired_contrasts(frame,labels,"S",value,min_cells=4),[])

    def test_observed_sample_counts_in_artifacts(self):
        obs=pd.read_json(OUT / "cell_review_labels.json",orient="table")
        for file,key in [("v1_state_review_metadata.json","state_id"),("v2_state_review_metadata.json","within_state")]:
            records=json.loads((OUT / file).read_text(encoding="utf-8"))
            for row in records:
                frame=obs.loc[obs[key]==row["state_id"]]
                self.assertEqual(row["n_cells"],len(frame))
                self.assertEqual(row["n_samples"],frame.samples.nunique())

    def test_heldout_genes_do_not_reuse_annotation_panel_genes(self):
        primary=json.loads((ROOT / "data/marker_sets_v1.json").read_text(encoding="utf-8"))["sets"]
        excluded={g for p in primary for g in p["genes"]}
        held=json.loads((OUT / "heldout_pathway_panels.json").read_text(encoding="utf-8"))["panels"]
        self.assertEqual(len(held),5)
        for genes in held.values():
            self.assertFalse(excluded.intersection(genes))
            self.assertGreaterEqual(len(genes),10)

    def test_reviewed_partition_and_original_risk(self):
        labels=pd.read_json(OUT / "reviewed_cell_labels.json",orient="table")
        mapping=json.loads((OUT / "conservative_state_mapping.json").read_text(encoding="utf-8"))
        self.assertEqual(len(labels),7186)
        self.assertFalse(labels.reviewed_state.isna().any())
        self.assertEqual(len(mapping),labels.within_state.nunique())
        self.assertEqual(sum(m["n_cells"] for m in mapping),7186)
        profiles=np.load(OUT / "patient_reviewed_state_profiles.npz",allow_pickle=False)
        original=pd.read_json(ROOT / "outputs/research_v1/patient_predictions.json",orient="table")
        np.testing.assert_array_equal(profiles["patient_ids"],original.index.to_numpy(dtype=str))
        np.testing.assert_allclose(profiles["contribution_raw"].sum(axis=1),original.risk_full_reference,atol=1e-8)
        self.assertEqual(profiles["abundance"].shape,(423,20))
        np.testing.assert_allclose(profiles["abundance"].sum(axis=1),1,atol=3e-6)

    def test_vectorized_marker_contrasts_match_saved_evidence(self):
        import scanpy as sc
        from review_cell_states import evidence,PROGRAMS
        a=sc.read_h5ad(ROOT / "outputs/research_v1/single_cell_states.h5ad")
        obs=pd.read_json(OUT / "cell_review_labels.json",orient="table")
        a.obs=obs
        a=a[a.obs.lineage=="T.CD8"].copy()
        primary=json.loads((ROOT / "data/marker_sets_v1.json").read_text(encoding="utf-8"))["sets"]
        panels={r["id"]:r["genes"] for r in primary}
        meta=json.loads((OUT / "v2_state_review_metadata.json").read_text(encoding="utf-8"))
        meta=[r for r in meta if r["lineage"]=="T.CD8"]
        protocol=json.loads((ROOT / "data/state_review_protocol_v2.json").read_text(encoding="utf-8"))
        actual=evidence(a,"within_state",panels,meta,protocol,program_map={"T.CD8":PROGRAMS["T.CD8"]},include_pathways=False)
        saved=json.loads((OUT / "v2_sample_paired_evidence.json").read_text(encoding="utf-8"))
        lookup={(r["state_id"],r["program"]):r for r in saved}
        for row in actual:
            expected=lookup[(row["state_id"],row["program"])]
            self.assertEqual(row["n_pairs"],expected["n_pairs"])
            if row["median_effect_SD"] is not None:
                self.assertAlmostEqual(row["median_effect_SD"],expected["median_effect_SD"],places=5)
            self.assertEqual(row["p"],expected["p"])
            if expected["passes_exploratory_review"]:
                self.assertEqual(row["leave_one_gene_positive_fraction"],expected["leave_one_gene_positive_fraction"])

    def test_functional_overlap_matches_cell_sets(self):
        labels=pd.read_json(OUT / "cell_review_labels.json",orient="table")
        primary=json.loads((OUT / "v2_sample_paired_evidence.json").read_text(encoding="utf-8"))
        comparisons=json.loads((OUT / "functional_resolution_sensitivity.json").read_text(encoding="utf-8"))["comparisons"]
        self.assertEqual(len(comparisons),27)
        for row in comparisons:
            other=json.loads((OUT / (row["comparison"]+"_sample_evidence.json")).read_text(encoding="utf-8"))
            first_ids={r["state_id"] for r in primary if r["lineage"]==row["lineage"] and r["program"]==row["program"] and r["passes_exploratory_review"]}
            other_ids={r["state_id"] for r in other if r["lineage"]==row["lineage"] and r["program"]==row["program"] and r["passes_exploratory_review"]}
            first=labels.within_state.isin(first_ids).to_numpy()
            second=labels[row["comparison"]].isin(other_ids).to_numpy()
            self.assertAlmostEqual(row["cell_Jaccard"],float((first&second).sum()/(first|second).sum()))


if __name__=="__main__":
    import sys
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(StateReviewIntegrity))
    save_json(OUT / "verification_results.json",{"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()})
    sys.exit(0 if result.wasSuccessful() else 1)
