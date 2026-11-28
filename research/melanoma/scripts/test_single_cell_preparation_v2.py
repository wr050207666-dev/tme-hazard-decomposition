"""Scientific consistency checks for proposal 7.1 single-cell preparation."""
from pathlib import Path
import json
import unittest
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from prepare_single_cell_v2 import digest,PARAMS

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT / "outputs/data_preparation_v2/single_cell"

class SingleCellPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=json.loads((OUT / "preparation_manifest.json").read_text(encoding="utf8"))
        cls.q=pd.read_csv(OUT / "cell_qc_decisions.csv",index_col=0)
        cls.g=pd.read_csv(OUT / "gene_filter_decisions.csv",index_col=0)
        cls.c=sc.read_h5ad(OUT / "single_cell_counts.h5ad")
        cls.a=sc.read_h5ad(OUT / "single_cell_annotation.h5ad")

    def test_identity_matching_and_source_metric_not_silently_replaced(self):
        meta=pd.read_csv(ROOT / "data/GSE115978/GSE115978_cell.annotations.csv.gz",index_col=0)
        self.assertTrue(self.q.index.is_unique)
        self.assertEqual(set(self.q.index),set(meta.index))
        np.testing.assert_array_equal(self.q.source_detected_genes,meta.loc[self.q.index,"no.of.genes"])
        expected=(self.q.source_detected_genes>=1700)&(self.q.matrix_total_counts>0)&(self.q.matrix_detected_genes>0)
        np.testing.assert_array_equal(self.q.keep_cell,expected)
        self.assertTrue(self.q.loc[self.q.matrix_lt1700_review_only,"keep_cell"].all())
        self.assertTrue(self.c.obs_names.equals(self.q.index[self.q.keep_cell]))

    def test_available_counts_unchanged_against_historical_input(self):
        old=sc.read_h5ad(ROOT / "outputs/SKCM/GSE115978_prepared.h5ad")
        self.assertTrue(set(old.var_names).issubset(self.c.var_names))
        delta=self.c[old.obs_names,old.var_names].X-old.X
        self.assertEqual(delta.nnz if sparse.issparse(delta) else np.count_nonzero(delta),0)
        self.assertTrue(np.isfinite(self.c.X.data).all())
        self.assertTrue((self.c.X.data>=0).all())
        np.testing.assert_array_equal(self.c.X.data,np.floor(self.c.X.data))

    def test_gene_filter_ledger_is_reproducible(self):
        expected=self.g.n_cells_detected_after_cell_qc>=PARAMS["gene_min_cells"]
        np.testing.assert_array_equal(self.g.keep_gene,expected)
        self.assertTrue(self.c.var_names.equals(self.g.index[expected]))
        np.testing.assert_array_equal(np.asarray((self.c.X>0).sum(axis=0)).ravel(),self.g.loc[expected,"n_cells_detected_after_cell_qc"])

    def test_normalization_matches_counts_and_gene_order(self):
        self.assertTrue(self.c.obs_names.equals(self.a.obs_names))
        self.assertTrue(self.c.var_names.equals(self.a.var_names))
        recovered=self.a.X.copy();recovered.data=np.expm1(recovered.data)
        np.testing.assert_allclose(np.asarray(recovered.sum(axis=1)).ravel(),10000,rtol=2e-6)
        ix=np.arange(0,self.c.n_obs,73)
        expected=self.c.X[ix].multiply(10000/np.asarray(self.c.X[ix].sum(axis=1))).tocsr()
        np.testing.assert_allclose(recovered[ix].toarray(),expected.toarray(),rtol=2e-6,atol=1e-5)

    def test_missing_mt_is_not_zero_or_pass_and_flags_are_not_exclusions(self):
        self.assertFalse(self.m["mitochondrial_fraction_available"])
        self.assertTrue(self.q.pct_counts_mt.isna().all())
        self.assertFalse(self.q.mt_qc_available.any())
        self.assertFalse(self.m["housekeeping_QC_recomputed"])
        flag=self.q.matrix_total_counts_5mad_flag|self.q.matrix_detected_genes_5mad_flag
        np.testing.assert_array_equal(self.q.outlier_review_flag,flag)
        progress=json.loads((OUT / "progress.json").read_text(encoding="utf8"))
        self.assertFalse(progress["all_data_preparation_passed"])

    def test_batch_covariate_hvg_and_no_trained_model_contamination(self):
        matrix=self.c.obsm["batch_onehot"]
        levels=list(self.c.uns["batch_sample_levels"])
        np.testing.assert_array_equal(matrix.sum(axis=1),1)
        for j,s in enumerate(levels): np.testing.assert_array_equal(matrix[:,j],self.c.obs.samples.eq(s))
        self.assertEqual(int(self.a.var.highly_variable.sum()),5000)
        saved=pd.read_csv(OUT / "hvg_5000.csv").gene
        np.testing.assert_array_equal(saved,self.a.var_names[self.a.var.highly_variable])
        self.assertIn("highly_variable_nbatches",self.a.var)
        self.assertEqual(set(self.a.obsm),{"batch_onehot"})
        self.assertNotIn("raw_beta_z",self.a.obs)

    def test_sample_type_and_marker_ledgers_cover_all_records(self):
        for key,name in [("samples","sample_qc_summary.csv"),("cell.types","celltype_qc_summary.csv")]:
            table=pd.read_csv(OUT/name,index_col=0)
            np.testing.assert_array_equal(table.cells_before.sort_index(),self.q.groupby(key).size().sort_index())
            self.assertEqual(int(table.cells_after.sum()),self.c.n_obs)
        coverage=json.loads((OUT/"marker_coverage.json").read_text(encoding="utf8"))
        for panel in coverage:
            self.assertEqual(set(panel["genes"]),set(panel["present_released_matrix"]+panel["missing_released_matrix"]))
            self.assertEqual(set(panel["present_released_matrix"]),set(panel["removed_by_low_expression_rule"]+panel["present_annotation"]))
            self.assertTrue(set(panel["present_HVG"]).issubset(panel["present_annotation"]))

    def test_source_provenance_and_original_method_location(self):
        import pymupdf
        source=json.loads((OUT / "original_QC_source.json").read_text(encoding="utf8"))
        pdf=ROOT/source["local_pdf"]
        with pymupdf.open(pdf) as d:
            text=" ".join(d[source["PDF_page_1based"]-1].get_text().split())
            self.assertIn("1,700 detected genes",text)
            self.assertIn("below 3",text)
        self.assertEqual(digest(pdf),source["sha256"])
        for p,h in self.m["source_sha256"].items(): self.assertEqual(digest(ROOT/p),h)

if __name__=="__main__":
    import sys
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SingleCellPreparation))
    (OUT / "verification_results.json").write_text(json.dumps({"tests_run":result.testsRun,"failures":len(result.failures),"errors":len(result.errors),"passed":result.wasSuccessful()},indent=2),encoding="utf8")
    sys.exit(0 if result.wasSuccessful() else 1)
