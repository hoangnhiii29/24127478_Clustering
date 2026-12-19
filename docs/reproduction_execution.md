# Run EXP01–EXP04

Runners and frozen [paper protocol](../configs/paper_protocol.json) are common for Windows and Google Colab. The default notebook is fresh smoke; the fresh execution always uses current checkout and new output. See [Colab setup](google_colab_setup_guide.md), [new tracking campaign](wandb_tracking.md) and [scope/limitations](results_and_limitations.md).

## Environment and data

Windows: Python3.11.14, `.venv`, `requirements.txt`. Colab/Linux: Python>=3.11, `requirements-colab.txt`. Do not change the numerical pins to resume history.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.prepare_datasets
```

The downloader only takes exact data assets from fixed upstream commits; no author algorithm is downloaded. Keep Min-Max/full features, seeds, metrics, grids and unavailable method records as protocol.

## Fresh smoke

Use new output directories for the commands below. EXP01–04 CLI
runs disable W&B by default, so the examples explicitly request offline tracking.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp01_synthetic --mode smoke --output results/reproduction/my_exp01_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode smoke --stage reported --output results/reproduction/my_exp02_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp03_sensitivity --mode smoke --output results/reproduction/my_exp03_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp04_ablation --mode smoke --output results/reproduction/my_exp04_smoke --wandb offline
```

Keep smoke, checkpoint, and full results separate. `--max-configurations`
and `--time-budget-seconds` record partial execution while preserving the
full planned scope. Set the project and entity with `--wandb-project
tango_reproduction_final` and `--wandb-entity
nhnhi2436-faculty-of-it-university-of-science-vnuhcm` as needed. Online
tracking requires an explicit project. For CLI campaigns, set
`$env:TANGO_REPRODUCTION_CACHE_ROOT` to the new campaign root, or use
`--no-cache` for fresh computation. Notebooks use `OUTPUT_ROOT` as the
cache root. Cached Grid results retain their tracking and the source of
the original computation.

## Full and compatible resume

Just run full when you need to and have selected resources/storage. For example EXP02 supported-method grid:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode full --stage grid --output results/reproduction/my_exp02_grid --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode resume --stage grid --output results/reproduction/my_exp02_grid --wandb offline
```

EXP01/03/04 uses the corresponding runner, `--mode full` then `--mode resume` and the same output. Resume is valid only when the source/config/data/numerical environment remains intact. Do not refer fresh/resume to published historical run if checkout identity is different. Do not run two writers on the same output. `--retry-failed` is only used after error view, does not convert q<K into a feasible configuration.

## Historical review

Download/verify bundle and producer tree following [The Colab manual](google_colab_setup_guide.md). Local can use an archive loaded with `extract_verified`; not overwrite existing run. `scripts.review_historical_run --run RUN --source PRODUCER` strict-review without fit.

EXP02 select reported/grid clearly. EXP03 default is `exp03_checkpoint`, EXP04 default `exp04_smoke`; to read the full bundle use explicit `TANGO_RUN_DIR` and `TANGO_HISTORICAL_SOURCE` before Run All. Current modules read artifacts; no import producer to run science. Manifest trust, dataset identities, source bytes and all recorded output hashes must be valid.

## Testing and tracking

`scripts.validate_reproduction_outputs` rescore saved predictions; `scripts.validate_reproduction_notebooks` running fresh local kernels, saving executed copies in new output. Select the exact explicit run for each notebook. When reviewing must confirm actual tables/figures, not just the exit code of the pending/withheld branch.

`scripts.log_reproduction_wandb --mode offline` extracted tracking from saved observations that did not fit. With historical run, check effects on tracking/manifest before export; do not run exporter just to check cleanup. Retrospective receipts are not exchanged for claims of original fits that have been online-tracked. Keep raw offline directories; public URLs are recorded only after authorized sync and visibility check.
