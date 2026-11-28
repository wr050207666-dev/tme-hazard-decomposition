"""Checks for mistakes that could invalidate scientific interpretation."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np
import pandas as pd
import scanpy as sc
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from evaluate_research_baseline import historical_split,evaluate_prediction


class ResearchIntegrity(unittest.TestCase):
    def test_historical_patient_split(self):
        import torch
        from scsurv.dataset import BulkDataManager
        b=sc.read_h5ad(ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad")
        e=b.obs.vital_status.eq("Dead").to_numpy(dtype=int)
        manager=BulkDataManager(torch.ones(len(e),1),torch.ones(len(e)),torch.tensor(e))
        manager.bulk_split(0,.2,.2,e)
        split=historical_split(e)
        np.testing.assert_array_equal(split["train"],manager.train_idx.numpy())
        np.testing.assert_array_equal(split["validation"],manager.validation_idx.numpy())
        np.testing.assert_array_equal(split["test"],manager.test_idx.numpy())
        self.assertEqual([len(split[x]) for x in ["train","validation","test"]],[257,83,83])

    def test_count_preservation_and_annotation_scale(self):
        a=sc.read_h5ad(ROOT / "outputs/research_v1/single_cell_annotation.h5ad")
        old=sc.read_h5ad(ROOT / "outputs/SKCM/GSE115978_prepared.h5ad")
        self.assertTrue(a.obs_names.equals(old.obs_names))
        selected=a[:,old.var_names].layers["counts"]
        difference=selected-old.X
        self.assertEqual(difference.nnz,0)
        copy=a.X.copy();copy.data=np.expm1(copy.data)
        np.testing.assert_allclose(np.asarray(copy.sum(axis=1)).ravel(),10000,rtol=1e-5)
        self.assertFalse(a.obs.mt_qc_available.any())

    def test_contribution_and_patient_alignment(self):
        data=np.load(ROOT / "outputs/research_v1/patient_state_profiles.npz",allow_pickle=False)
        patients=pd.read_json(ROOT / "outputs/research_v1/patient_predictions.json",orient="table")
        np.testing.assert_array_equal(data["patient_ids"],patients.index.to_numpy(dtype=str))
        np.testing.assert_allclose(data["contribution_raw"].sum(axis=1),patients.risk_full_reference,atol=1e-8)
        np.testing.assert_allclose(data["abundance"].sum(axis=1),1,atol=3e-6)
        self.assertTrue((data["abundance"]>=0).all())

    def test_auc_direction_and_ties(self):
        time=np.array([100,500,1000,1500,2500,4000.])
        event=np.ones(6,dtype=int)
        perfect=evaluate_prediction(time,event,time,event,-time,-1200)
        tied=evaluate_prediction(time,event,time,event,np.zeros(6),0)
        for value in perfect["auc"]:
            self.assertAlmostEqual(value["auc"],1.)
        for value in tied["auc"]:
            self.assertAlmostEqual(value["auc"],.5)

    def test_complete_pathway_source_and_clinical_records(self):
        p=ROOT / "outputs/research_v1"
        cov=json.loads((p / "clinical_covariates.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cov),423)
        self.assertEqual(len({r["case_id"] for r in cov}),423)
        self.assertTrue(all(r["age_years"] is not None and r["sex_source"] is not None for r in cov))
        pathways=json.loads((p / "pathway_validation.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pathways["coverage"]),6)
        self.assertTrue(all(0<r["available"]<=r["total"] for r in pathways["coverage"].values()))


if __name__=="__main__":
    unittest.main(verbosity=2)
