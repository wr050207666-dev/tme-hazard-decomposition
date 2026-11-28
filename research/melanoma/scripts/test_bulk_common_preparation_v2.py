"""Check cohort/endpoint provenance, count alignment and marker coverage."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
import scanpy as sc
from prepare_single_cell_v2 import digest
from prepare_bulk_common_v2 import stage_group

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/data_preparation_v2/bulk_common"

class BulkCommonPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=json.loads((OUT / "preparation_manifest.json").read_text(encoding="utf8"))
        cls.p=pd.read_csv(OUT / "patient_clinical.csv",index_col=0,dtype={"sample_type":str})
        cls.s=sc.read_h5ad(OUT / "single_cell_model_counts.h5ad")
        cls.b=sc.read_h5ad(OUT / "bulk_model_counts.h5ad")
        cls.audit=json.loads((OUT / "clinical_source_audit.json").read_text(encoding="utf8"))

    def test_cohort_exclusions_unique_cases_and_fixed_outcomes(self):
        ledger=pd.read_csv(OUT / "sample_inclusion_exclusion.csv",index_col=0)
        self.assertEqual(len(ledger),473)
        self.assertEqual(ledger.reason.value_counts().to_dict(),self.m["inclusion_counts"])
        self.assertEqual(self.p.case_id.nunique(),len(self.p))
        self.assertTrue((self.p.time_days>0).all())
        self.assertEqual(int(self.p.event.sum()),219)
        old=sc.read_h5ad(ROOT / "outputs/SKCM/TCGA_SKCM_prepared.h5ad")
        np.testing.assert_array_equal(self.p.index,old.obs_names)
        np.testing.assert_array_equal(self.p.time_days,old.obs.survival_times)
        np.testing.assert_array_equal(self.p.event,old.obs.vital_status.eq("Dead").astype(int))

    def test_stage_conflicts_and_missing_covariates_are_not_imputed(self):
        self.assertEqual(stage_group(["Stage IIA","Stage IIC"]),("II",False))
        self.assertEqual(stage_group(["Stage IIA","Stage III"]),(None,True))
        self.assertEqual(stage_group(["not reported","Stage X"]),(None,False))
        self.assertEqual(stage_group(["Stage IV"]),("IV",False))
        self.assertTrue(self.p.loc[self.p.stage_conflict,"stage_group"].eq("unknown").all())
        self.assertEqual(int(self.p.stage_group.ne("unknown").sum()),379)
        self.assertTrue(self.p.tumor_purity_estimate.isna().all())
        for row in self.audit:
            stage,conflict=stage_group(row["stage_source_values"])
            self.assertEqual(self.p.loc[row["sample_id"],"stage_group"],stage or "unknown")
            self.assertEqual(bool(self.p.loc[row["sample_id"],"stage_conflict"]),conflict)

    def test_each_outcome_matches_source_evidence(self):
        self.assertEqual(len(self.audit),len(self.p))
        for row in self.audit:
            self.assertFalse(row["event_conflict"] or row["time_conflict"])
            p=self.p.loc[row["sample_id"]]
            if p.event:
                self.assertTrue(row["death_values"])
                self.assertIn(p.time_days,row["death_values"])
            else:
                self.assertTrue(row["followup_values"])
                self.assertEqual(p.time_days,max(row["followup_values"]))
            self.assertTrue(row["exact_sample_slide_values"])
            self.assertAlmostEqual(p.pathology_tumor_cell_percent,np.median(row["exact_sample_slide_values"]))

    def test_final_counts_are_aligned_and_match_source_tables(self):
        self.assertTrue(self.s.var_names.equals(self.b.var_names))
        self.assertEqual(self.s.n_vars,5000)
        self.assertTrue(self.b.obs_names.equals(self.p.index))
        for a in [self.s,self.b]:
            self.assertTrue(np.isfinite(a.X.data).all());self.assertTrue((a.X.data>=0).all())
            np.testing.assert_array_equal(a.X.data,np.floor(a.X.data))
            self.assertNotIn("raw_beta_z",a.obs)
            self.assertNotIn("risk_score",a.obs)
        for sample in self.b.obs_names[[0,70,200,-1]]:
            path=ROOT / "data/TCGA-SKCM/star_counts" / (sample+".tsv")
            source=pd.read_csv(path,sep="\t",comment="#")
            source=source.loc[~source.gene_id.str.startswith("N_")].groupby("gene_name").unstranded.sum()
            np.testing.assert_array_equal(self.b[sample].X.toarray().ravel(),source.loc[self.b.var_names])

    def test_common_filter_hvg_selection_and_onehot_preserved(self):
        ledger=pd.read_csv(OUT / "common_gene_decisions.csv",index_col=0)
        expected=(ledger.sc_cells_detected>=self.m["sc_min_detected_cells"])&(ledger.bulk_samples_detected>=self.m["bulk_min_detected_samples"])
        np.testing.assert_array_equal(ledger.keep_common_pool,expected)
        selected=pd.read_csv(OUT / "model_gene_order.csv").gene
        np.testing.assert_array_equal(selected,self.b.var_names)
        hvg=pd.read_csv(OUT / "common_pool_HVG_statistics.csv",index_col=0)
        self.assertEqual(int(hvg.highly_variable.sum()),5000)
        self.assertEqual(set(hvg.index[hvg.highly_variable]),set(selected))
        self.assertTrue(ledger.loc[selected,"keep_common_pool"].all())
        np.testing.assert_array_equal(self.s.obsm["batch_onehot"].sum(axis=1),1)

    def test_bulk_annotation_normalization_uses_separate_expression(self):
        counts=sc.read_h5ad(OUT / "bulk_full_counts.h5ad")
        log=sc.read_h5ad(OUT / "bulk_annotation.h5ad")
        self.assertTrue(counts.obs_names.equals(log.obs_names));self.assertTrue(counts.var_names.equals(log.var_names))
        ix=np.arange(0,counts.n_obs,31)
        expected=counts.X[ix].multiply(10000/np.asarray(counts.X[ix].sum(axis=1))).tocsr()
        actual=log.X[ix].copy();actual.data=np.expm1(actual.data)
        np.testing.assert_allclose(actual.toarray(),expected.toarray(),atol=1e-8,rtol=1e-10)
        np.testing.assert_allclose(np.asarray(actual.sum(axis=1)).ravel(),10000,rtol=1e-10)

    def test_marker_coverage_and_no_false_readiness(self):
        coverage=json.loads((OUT / "marker_cross_dataset_coverage.json").read_text(encoding="utf8"))
        self.assertEqual(len(coverage),18)
        for panel in coverage:
            self.assertTrue(set(panel["present_model"]).issubset(panel["present_common_pool"]))
            self.assertTrue(set(panel["present_common_pool"]).issubset(panel["present_sc_annotation"]))
            self.assertTrue(set(panel["present_common_pool"]).issubset(panel["present_bulk_annotation"]))
        self.assertFalse(self.m["all_data_preparation_passed"])
        self.assertTrue(self.m["limitations"])
        self.assertFalse(self.m["historical_results_overwritten"])

    def test_input_hashes_and_file_audits(self):
        audit=pd.read_csv(OUT / "expression_file_audit.csv")
        self.assertEqual(len(audit),473)
        self.assertTrue(audit.finite_nonnegative_integer.all())
        self.assertEqual(audit.sample_id.nunique(),473)
        self.assertEqual(audit.unique_symbols.nunique(),1)
        for path,sha in self.m["source_sha256"].items(): self.assertEqual(digest(ROOT/path),sha)

if __name__=="__main__":
    import sys
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(BulkCommonPreparation))
    (OUT / "verification_results.json").write_text(json.dumps({"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()},indent=2),encoding="utf8")
    sys.exit(0 if result.wasSuccessful() else 1)
