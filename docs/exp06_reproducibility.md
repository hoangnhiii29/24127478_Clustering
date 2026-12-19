# EXP06 — Running, resuming, and verifying the experiment

Notebook: `notebooks/06_new_dataset_evaluation.ipynb`. Runner:
`experiments.exp06_new_datasets`. Frozen config: `configs/exp06.json`.
This study evaluates TANGO on additional datasets. The smoke scope checks
the pipeline. The final benchmark and hosted Colab execution have separate
evidence. [Saved hosted run](../README.md#colab-and-wb-verification)

## Fixed experimental design

| Component | Setting |
|---|---|
| Wine | UCI Wine recognition via scikit-learn, 178×13, C=3, class counts 59/71/48 |
| Optdigits | Full UCI data, 3,823 `.tra` rows plus 1,797 `.tes` rows, 5,620×64, C=10 |
| Input | All numerical features, scaled featurewise to [0,1]. No PCA or autoencoder preprocessing |
| TANGO | Default raw contracted affinity under Algorithm 3 and Appendix A.2, using the shared core |
| Full TANGO/KNN-SC grid | k=2,…,100 in steps of 1, giving 99 candidates per algorithm and dataset |
| K-means | K-means++, n_init=20, known C |
| Agglomerative | Ward, complete, average; Euclidean |
| DBSCAN | min_samples=5,10,20. The radii are quantiles 0.5,0.7,0.8,0.9,0.95 of the distance to the min_samples-th neighbor, including self, on scaled inputs |
| Silhouette | Euclidean, with shared sample indices fixed at seed 42. At most 2,000 samples, using all 178 for Wine |
| Protocol B | Maximum Silhouette, ties by candidate order, with known C. Selection is locked before Protocol A |
| Protocol A | Maximum ARI, then NMI, ACC, and candidate order within the same eligible pool |
| Noise | DBSCAN eligibility requires coverage ≥90%, at least two non-noise clusters, and valid Silhouette. ARI/NMI use all n points. ACC leaves predicted noise unmatched and divides by n |
| Seeds | Search=42. Selected stochastic configurations are repeated at 42,123,2025,2026,3407 |
| Resources | CPU, one worker, and one numerical thread in the runner |
| W&B | Standalone runner defaults: project `tango-reproduction`, group `EXP06-New-Dataset-Evaluation`, offline when unauthenticated |

Each dataset has 217 planned search configurations (99 TANGO, 99 KNN-SC,
one K-means, three agglomerative, and 15 DBSCAN), totaling 434 before
repeats. Quantiles that produce the same radius retain their planned order
and metadata. Smoke uses six candidates per dataset: TANGO at k=5 and 20,
KNN-SC at k=10, K-means, Ward, and DBSCAN with min_samples=5 and quantile
0.9. The completion table distinguishes successful and invalid settings.

## Local PowerShell

Use a new output name for a current-source run; do not target delivered `full`/`smoke` directories. W&B remains explicitly offline.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode smoke --output results/exp06/my_smoke --cache-dir data/exp06 --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode full --output results/exp06/my_full --cache-dir data/exp06 --wandb offline
# Compatible resume of your own current-source full run.
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode full --output results/exp06/my_full --cache-dir data/exp06 --datasets optdigits --wandb offline
```

Resume is enabled by default; completed/invalid records are retained, failed records require explicit `--retry-failed`. `--only-config` takes a real saved ID. `--no-resume` requires a new destination. Do not silently clip k or turn q<C into a score. Manual full Optdigits acquisition can use `--manual-path` and `--no-download`; do not replace it with sklearn digits.

## Historical review

Use `exp06_full` from the local bundle index `reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json`, verify/extract it into a new root, and use its exact producer tree. Current-source CLI `--mode load_results --output ACTUAL_EXTRACTED_RUN` is read-only: no fitting, lock, rendering or tracking mutation. Notebook review uses `TANGO_WORKFLOW_MODE=historical_review`, `TANGO_EXP06_MODE=load_results`, explicit `TANGO_EXP06_OUTPUT_DIR` and `TANGO_HISTORICAL_SOURCE`.

Strict validation binds 474 records through manifest-hashed CSV record checksums and 448 prediction hashes, plus dataset/config/selection/derived identities. Self-checksums alone are insufficient. Historical internal Silhouettes retain their original evidence scope; external rescoring does not prove the entire historical chronology.

## Google Colab

Follow [the shared setup and bundle guide](google_colab_setup_guide.md). In the first cell **before shared setup**, set `TANGO_SOURCE_REF` to a real published SHA. The shared setup requires Python>=3.11 and `requirements-colab.txt`. An unpublished local snapshot with an empty source pin is not the supported Colab release workflow.

- Review: use the `exp06_full` bundle and explicit run/source overrides.
- Fresh: `TANGO_WORKFLOW_MODE=fresh`, `TANGO_EXP06_MODE=smoke` or `full`, new `TANGO_EXP06_OUTPUT_DIR`.
- Resume: `TANGO_WORKFLOW_MODE=resume`, retain original smoke/full mode and saved output path. Require compatible source/config/data/numerical environment; do not relabel a Windows historical run as Linux-compatible.

Set the workflow before setup. Restart and Run All after changing it.
Drive is optional. Save runtime outputs and offline W&B records separately
from the notebook file. [Saved hosted run](../README.md#colab-and-wb-verification)

## Saved outputs, verification and tracking

Full artifacts include all configurations, predictions, dataset snapshots, selections, repeated metrics, failure/completion tables, figures and runtime event annotations. [Selected tables/figures](../results/submission/README.md) are partial immutable exports; use complete bundles for strict review. Findings remain in [exp06_findings.md](exp06_findings.md) and methodological decisions in [exp06_paper_audit.md](exp06_paper_audit.md).

```powershell
# Verify your own current-source run; save a new report outside delivered evidence.
.\.venv\Scripts\python.exe -B -m scripts.verify_exp06_outputs --output results/exp06/my_full --report results/exp06/my_full_verification.json
# Execute a review copy in a fresh local kernel; not hosted Colab evidence.
.\.venv\Scripts\python.exe -B -m scripts.validate_exp06_notebook --mode load_results --output results/exp06/full --destination results/exp06/my_review_validation
```

For the last example, prepare the canonical historical bundle and producer
source or set the output to the extracted run directory. Fresh runs use
`tango_reproduction_final` by default and record batches in `EXP06_smoke` or
`EXP06_full`. Resumed runs retain their saved destination. Keep offline
records when authentication is unavailable. Raw W&B directories are stored
separately from the historical bundle. [Tracking guide](wandb_tracking.md)
