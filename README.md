# TME Hazard Decomposition

Research code for decomposing a melanoma Cox risk score into signed cell-category contributions. The repository includes the figure inputs, the plotting code, a frozen browser demo, and an entry point for the published scSurv baseline.

## Source layout

| Directory | Source |
| --- | --- |
| `baseline/` | Original scSurv model and a portable training entry point |
| `bioinformatics/` | Runnable Leiden and marker analysis, cluster pathway enrichment, and subtype ssGSEA |
| `research/multicancer/` | Original cohort preparation, multi-cancer training, and tuning scripts |
| `research/melanoma/scripts/` | Original melanoma QC, cohort preparation, repeated baseline, cell-state analysis, risk models, subtyping, and validation scripts |
| `research/reproduction/` | Original supplementary checks, figure reproduction, and packaging scripts |
| `plots/`, `web/` | Final figure pipeline, browser inference, and model asset exporters |

The scripts under `research/` and the web asset exporters retain their historical input contracts. They expect the corresponding data, saved model artifacts, and directory layout from the original experiments. Paths in the portable entry points below are supplied as arguments. Keep local raw inputs, cohort identifiers, and outputs outside the tracked tree or under ignored directories.

## Reproduce the figures

Run from the repository root in PowerShell with Python 3.10.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe plots/render.py
```

The command writes the 10 competition figure pairs to `build/competition-figures/`. The committed copies are in `figures/`.

- `F01_Risk_group_cell_state_contributions` compares mean signed contributions in the held-out low-, intermediate-, and high-risk groups.
- `F02_Patient_cell_state_risk_heatmap` shows the signed contributions for 455 patients, ordered by their Cox score.

The script recalculates F01 and F02 from the fitted Cox coefficients and de-identified cell-category proportions in `figure-data/`. The remaining panels use saved inputs from the experiments. Arial is used where available, with DejaVu Sans as the fallback.

To regenerate the archived model-comparison figures, pass `--include-historical --output build/historical-figures`. Their reproduction inputs are in `research/reference-inputs/`. The archived 20-state example and heatmap are S15 and S14, respectively.

## Run the browser demo

```powershell
py -3.10 -m http.server 8765 --bind 127.0.0.1 --directory web/dist
```

Open [the local demo](http://127.0.0.1:8765/) and load `web/dist/example-bulk.csv` to run inference on synthetic bulk counts. Uploaded count files are processed in the browser session. The demo is for research use.

With Node.js 22 and npm 10, run the inference checks or rebuild the WebAssembly module from `web/`.

```powershell
Set-Location web
npm.cmd test
npm.cmd ci
npm.cmd run build:inference
npm.cmd test
Set-Location ..
```

## Run the scSurv baseline

Install the training dependencies and run a two-epoch synthetic check.

```powershell
.\.venv\Scripts\python.exe -m pip install -r baseline/requirements.txt
.\.venv\Scripts\python.exe baseline/run.py --synthetic --epochs 2 --output build/baseline-smoke
```

For a cohort run, supply the reference and bulk AnnData files. The reference has cells as rows and a `samples` batch column. The bulk input has one row per sample, with `survival_times` in days and `event` coded as 1 for death and 0 for censoring. Both `X` matrices contain raw counts and use gene symbols as columns. Inputs with model genes already selected and aligned can use `--preprocessed`.

```powershell
.\.venv\Scripts\python.exe baseline/run.py --single-cell path/to/single_cell_model_counts.h5ad --bulk path/to/bulk_model_counts.h5ad --preprocessed --runs 100 --output build/skcm-baseline
```

Each seed writes its training, validation, and test split membership, checkpoints, and C-index in `metrics.json`. The file records a seeded evaluation of the final checkpoint. The upstream training log evaluates the stochastic model at an earlier point in the run.

The 100-run figures use the archived metrics for the project cohort. Cohort training requires the corresponding prepared input matrices and may yield different metrics. Download sources are [GSE115978](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115978) and [TCGA-SKCM](https://portal.gdc.cancer.gov/projects/TCGA-SKCM). Use restricted storage for any identifiable source records.

## Run the bioinformatics analysis

Install the dependencies and supply the prepared experiment inputs. In the commands below, `path/to/` is a placeholder for the local input directory. The marker panels, review criteria, and pathway panels are in `bioinformatics/config/`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r bioinformatics/requirements.txt

.\.venv\Scripts\python.exe bioinformatics/cluster_and_annotate.py --expression path/to/single_cell_annotation.h5ad --latent path/to/seed_000_saved_latent.h5ad --output build/cell-clustering

.\.venv\Scripts\python.exe bioinformatics/cluster_pathway_enrichment.py --expression path/to/GSE115978_marker_reclustered.h5ad --annotations path/to/cluster_marker_based_names.csv --assignments path/to/cell_state_assignments.csv --output build/cluster-pathways

.\.venv\Scripts\python.exe bioinformatics/subtype_ssgsea.py --expression path/to/bulk_annotation.h5ad --assignments path/to/marker_reclustered_seed0_predictions.csv --output build/subtype-pathways
```

Use the single-cell expression matrix with published cell types and sample labels and the saved latent matrix with aligned cell order and `obsm["zl"]`. For pre-ranked enrichment, supply the expression object, marker annotations, and cell-state assignment table from the same clustering run. The assignment table is generated by `research/melanoma/scripts/reaggregate_formal_455_marker_reclustered_20261123.py`. Subtype ssGSEA uses the prepared bulk annotation matrix and the archived patient subtype assignments in the same sample order.

Clustering uses seed 42 and checks an alternate seed of 43. On the preparation machine, the rerun reproduced the global partition and the 60 within-lineage clusters, with a within-lineage adjusted Rand index of 0.994 relative to the archived labels. The submitted figures use the archived figure inputs. Pre-ranked enrichment uses seed 42 with 2,000 permutations.

## Credits

The upstream model is [scSurv by Chikara Mizukoshi and colleagues](https://doi.org/10.1093/bioinformatics/btaf671). The files in `baseline/vendor/scsurv/` come from [3254c/scSurv](https://github.com/3254c/scSurv) and retain the upstream MIT license. The figure pipeline and web demo were assembled with substantial coding-agent assistance.
