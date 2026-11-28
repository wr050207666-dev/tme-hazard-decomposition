"""Check patient separation, saved model scope and bootstrap estimands."""
from pathlib import Path
import json
import hashlib
import unittest
import numpy as np
import pandas as pd
from lifelines.utils import concordance_index
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from evaluate_research_baseline import save_json

ROOT=Path(__file__).resolve().parents[1]
DOC=ROOT / "outputs/document_pipeline_v1"
OUT=DOC / "survival_refit"

def read(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))

class SurvivalRefitResults(unittest.TestCase):
    def test_each_patient_is_tested_once_and_never_used_for_fold_fitting(self):
        patients=pd.read_json(DOC / "patient_predictions.json",orient="table")
        universe=set(patients.index);tested=[]
        for fold in read("scsurv_head_cross_validation.json")["folds"]:
            tr,va,te=[set(fold[k]) for k in ["train_ids","validation_ids","test_ids"]]
            self.assertFalse(tr&va or tr&te or va&te)
            self.assertEqual(tr|va|te,universe)
            self.assertGreater(len(tr),0);self.assertGreater(len(va),0)
            tested.extend(fold["test_ids"])
        self.assertEqual(len(tested),423)
        self.assertEqual(set(tested),universe)

    def test_out_of_fold_scores_reproduce_held_out_metrics(self):
        oof=pd.DataFrame(read("out_of_fold_predictions.json"))
        self.assertEqual(len(oof),oof.patient_id.nunique())
        patients=pd.read_json(DOC / "patient_predictions.json",orient="table")
        cv=read("scsurv_head_cross_validation.json")
        for fold in cv["folds"]:
            p=oof.loc[oof.fold.eq(fold["fold"])]
            self.assertEqual(set(p.patient_id),set(fold["test_ids"]))
            expected=patients.loc[p.patient_id]
            np.testing.assert_allclose(p.time,expected.survival_times)
            np.testing.assert_array_equal(p.event,expected.vital_status.eq("Dead").astype(int))
            np.testing.assert_array_equal(p.high_risk_train_cut,p.risk_raw>=fold["train_risk_median"])
            self.assertAlmostEqual(concordance_index(p.time,-p.risk_raw,p.event),fold["metrics"]["c_index"])
        self.assertAlmostEqual(cv["mean_test_C"],np.mean([f["metrics"]["c_index"] for f in cv["folds"]]))

    def test_inference_is_computed_from_actual_bootstrap_repeats(self):
        b=np.load(OUT / "coefficient_bootstrap_samples.npz",allow_pickle=False)
        point=np.load(OUT / "coefficient_point_refit.npz",allow_pickle=False)
        inference=read("neural_state_coefficient_inference.json")
        self.assertEqual(b["samples"].shape,(100,20))
        self.assertTrue(np.isfinite(b["samples"]).all())
        np.testing.assert_array_equal(b["state_ids"],point["state_ids"])
        se=b["samples"].std(axis=0,ddof=1);p=[]
        for i,row in enumerate(inference["rows"]):
            self.assertEqual(row["state_id"],b["state_ids"][i])
            self.assertAlmostEqual(row["coefficient_contrast"],point["state_contrast"][i])
            self.assertAlmostEqual(row["bootstrap_SE"],se[i])
            self.assertAlmostEqual(row["Wald_lower95"],point["state_contrast"][i]-1.96*se[i])
            self.assertAlmostEqual(row["Wald_upper95"],point["state_contrast"][i]+1.96*se[i])
            np.testing.assert_allclose([row["percentile_lower95"],row["percentile_upper95"]],np.quantile(b["samples"][:,i],[.025,.975]))
            p.append(2*norm.sf(abs(point["state_contrast"][i]/se[i])))
            self.assertAlmostEqual(row["p_Wald_bootstrap_SE"],p[-1])
        np.testing.assert_allclose([r["q_BH"] for r in inference["rows"]],multipletests(p,method="fdr_bh")[1])
        self.assertIn("fixed",inference["uncertainty"])

    def test_only_head_changed_and_protocol_sources_match(self):
        check=read("frozen_feature_checks.json")
        self.assertTrue(check["frozen_features_equal"])
        self.assertTrue(check["changed_keys_after_unsupervised_training"])
        self.assertTrue(all(k.startswith("dec_beta_z.") for k in check["changed_keys_after_unsupervised_training"]))
        self.assertLess(check["max_saved_posterior_mean_error"],1e-5)
        for path,expected in read("refit_protocol.json")["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT/path).read_bytes()).hexdigest(),expected)
        self.assertEqual(len(read("bootstrap_training.json")),100)
        self.assertFalse(any(r["reached_max_epochs"] for r in read("bootstrap_training.json")))

    def test_reference_centering_preserves_zero_weighted_mean(self):
        cells=pd.read_json(DOC / "single_cell_state_labels.json",orient="table")
        b=np.load(OUT / "coefficient_bootstrap_samples.npz",allow_pickle=False)
        count=cells.state_id.value_counts().reindex(b["state_ids"]).to_numpy()
        np.testing.assert_allclose(b["samples"]@count/count.sum(),0,atol=1e-10)

if __name__=="__main__":
    import sys
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SurvivalRefitResults))
    save_json(OUT / "verification_results.json",{"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()})
    sys.exit(0 if result.wasSuccessful() else 1)
