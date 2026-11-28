"""Scientific consistency checks for the proposal-aligned delivery."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
from evaluate_research_baseline import save_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/document_pipeline_v1"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


class DocumentPipelineIntegrity(unittest.TestCase):
    def test_inclusion_exclusion_and_source_outcomes(self):
        records=read("sample_inclusion_exclusion.json")
        self.assertEqual(len(records),473)
        retained=[r for r in records if r["reason"]=="retained"]
        self.assertEqual(len(retained),423)
        self.assertEqual(len({r["case"] for r in retained}),423)
        audit=read("data_preparation_audit.json")
        self.assertEqual(audit["current_vital_status_discordance"],0)
        self.assertEqual(audit["current_death_time_discordance"],0)

    def test_all_document_targets_and_controls_are_accounted_for(self):
        rows=read("document_target_state_evidence.json")
        expected={"exhausted_T","suppressive_macrophages","CAF","proliferating_tumor","angiogenic_endothelium",
            "cytotoxic_T_NK","B_cell_control","normal_endothelial_control","low_proliferation_tumor_control"}
        self.assertEqual({r["document_target"] for r in rows},expected)
        for row in rows:
            self.assertTrue(row["interpretation"])
            self.assertEqual(set(row["genes"]),set(row["coverage"]["present"]+row["coverage"]["missing"]))

    def test_risk_formula_and_positive_shares(self):
        data=np.load(OUT / "patient_risk_profiles.npz",allow_pickle=False)
        patients=pd.read_json(OUT / "patient_predictions.json",orient="table")
        np.testing.assert_array_equal(data["patient_ids"],patients.index.to_numpy(dtype=str))
        h=data["contribution"]
        np.testing.assert_allclose(h.sum(axis=1),patients.risk_full_reference,atol=1e-8)
        np.testing.assert_allclose(data["abundance"]*data["effective_beta"],h,atol=1e-12)
        positive=np.maximum(h,0);den=positive.sum(axis=1,keepdims=True)
        np.testing.assert_allclose(data["positive_share"],positive/den,atol=1e-12)
        np.testing.assert_allclose(data["positive_share"].sum(axis=1),1,atol=1e-12)
        self.assertTrue((data["positive_share"][h<=0]==0).all())

    def test_saved_subtype_transform_reproduces_labels(self):
        h=np.load(OUT / "patient_risk_profiles.npz",allow_pickle=False)["contribution"]
        model=np.load(OUT / "patient_subtype_model.npz",allow_pickle=False)
        p=pd.read_json(OUT / "patient_predictions.json",orient="table")
        train=p.split.eq("train").to_numpy()
        np.testing.assert_allclose(model["mean"],h[train][:,model["use_features"]].mean(axis=0))
        x=(h[:,model["use_features"]]-model["mean"])/model["scale"]
        prediction=((x[:,None,:]-model["centers"][None,:,:])**2).sum(axis=2).argmin(axis=1)+1
        np.testing.assert_array_equal(prediction,p.document_subtype.str[1:].astype(int))

    def test_pathology_matches_exact_sample_and_is_not_imputed(self):
        rows=read("pathology_tumor_content.json")
        self.assertEqual(len(rows),423)
        for r in rows:
            self.assertTrue(r["source_values"])
            self.assertAlmostEqual(r["pathology_tumor_cell_percent"],np.median(r["source_values"]))
            self.assertTrue(0<=r["pathology_tumor_cell_percent"]<=100)
            self.assertIn("exact sample",r["definition"])

    def test_required_controls_metrics_and_robustness_outputs(self):
        controls=read("baseline_controls.json")
        self.assertTrue({"scSurv_original","bulk_PCA_Cox","coarse_celltype_abundance_Cox"}.issubset(controls))
        self.assertEqual(len(read("random_aggregation_control.json")["runs"]),30)
        for row in controls.values():
            self.assertEqual(row["test"]["n"],83)
            self.assertEqual(len(row["test"]["auc"]),3)
            self.assertTrue(0<=row["test"]["c_index"]<=1)
        cv=read("conditional_feature_model_cv.json")["folds"]
        self.assertEqual(len(cv),15)
        self.assertEqual(read("patient_subtype_bootstrap.json")["resamples"],200)
        self.assertEqual(len(read("annotation_normalization_sensitivity.json")["comparisons"]),13)
        self.assertEqual(len(read("state_abundance_PH_tests.json")["rows"]),20)

    def test_cox_inference_is_not_mislabeled_neural_inference(self):
        description=read("state_abundance_cox_associations.json")["estimand"]
        self.assertIn("NOT",description)
        rows=read("state_abundance_cox_associations.json")["rows"]
        self.assertEqual(len(rows),20)
        for r in rows:
            self.assertLessEqual(r["HR_lower95"],r["HR"])
            self.assertLessEqual(r["HR"],r["HR_upper95"])
            self.assertTrue(0<=r["p"]<=r["q_BH"]<=1)
        self.assertIn("not inferential",read("original_state_coefficient_summary.json")["estimand"])

    def test_five_figure_classes_have_deliverables(self):
        figures=read("document_figure_index.json")
        self.assertEqual(len(figures),5)
        for files in figures.values():
            for name in files:
                target=OUT / "fig" / name
                self.assertTrue(target.exists(),str(target))
                self.assertGreater(target.stat().st_size,1000)


if __name__=="__main__":
    import sys
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DocumentPipelineIntegrity))
    save_json(OUT / "verification_results.json",{"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()})
    sys.exit(0 if result.wasSuccessful() else 1)
