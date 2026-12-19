# Google Colab setup, Run All, and output storage

The notebooks in `notebooks/` default to `fresh` and `smoke` with W&B set to
`auto` and use the frozen scientific configurations. EXP00–06 use cells A–E.
EXP07 uses cells A, B, and D. Fresh runs use the
`tango_reproduction_final` project. Historical runs retain their original
tracking records. [Tracking and source pinning](wandb_tracking.md)

The README lists public access checks and execution evidence for each saved
Colab notebook. Local fresh-kernel execution, hosted historical review, and
hosted execution each document their own environment and workflow.
[Colab and W&B verification](../README.md#colab-and-wb-verification)

## Open and configure a notebook

1. Publish the notebook, `src/`, `scripts/`, `experiments/`, `configs/`,
   `references/`, and `requirements-colab.txt` from the same revision.
2. Upload the `.ipynb` file or use **File → Open notebook → GitHub** in Colab.
   Select a CPU runtime. Save a working copy to Drive to retain outputs.
3. In **Cell A**, set `SOURCE_REF` to the full 40-character SHA of the
   published commit that contains `src/notebook_controls.py` and the notebook.
4. Keep the preset `EXPERIMENT` where shown. Set the workflow, scope, label, and storage in Cell A.
5. Select **Runtime → Run all**. If dependency setup calls for a restart,
   restart the session and run all cells again from Cell A.

The setup cell retrieves modules and configurations from the pinned checkout.
Colab requires the full commit SHA. In local Jupyter, use the `.venv` kernel.
With `SOURCE_REF=""`, the local receipt records the actual HEAD and working tree status.

| Cell A field | Purpose |
|---|---|
| `WORKFLOW` | `fresh` and `resume`. Historical bundles use `historical_review` in notebooks that support that workflow. |
| `RUN_SCOPE` | EXP00: `smoke`. EXP01–04, EXP06, and EXP07: `smoke` or `full`. EXP05A/B: `smoke`, `core`, or `extended`. |
| `BENCHMARK_STAGE` | EXP02: `reported` or `grid` |
| `RUN_LABEL` | Use a new label for a fresh run and the original label when resuming |
| `USE_DRIVE` | `True` mounts Drive for persistent outputs and checkpoints |
| `OUTPUT_ROOT` | Leave blank for the default or enter a separate root |
| `WANDB_MODE` | `auto` (default), `online`, `offline`, or `disabled` |
| `WANDB_PROJECT` | Fresh runs default to `tango_reproduction_final`. Resume restores the saved project |
| `WANDB_ENTITY` | Fresh runs default to `nhnhi2436-faculty-of-it-university-of-science-vnuhcm`. Resume restores the saved entity |
| `BUNDLE_ID`, `BUNDLE_SOURCE`, `BUNDLE_LOCATION` | Required for historical review |

Use distinct labels for EXP05A and EXP05B. The debug notebook supports fresh
smoke execution. To verify the pipeline quickly, select the smoke scope with
the supplied neighborhood grids, seeds, normalization, and evaluation rules.

## `Checkout directory exists` errors

After a restart, the working directory may return to `/content` while the
checkout remains in `/content/TANGO_Project`. Bootstrap locates
`TANGO_CHECKOUT_DIR` (which defaults to that path) and verifies that `HEAD`
matches `SOURCE_REF` before importing helpers.

In an older notebook already open in Colab, add the following line after
`import os` in **Cell A**. Keeping it in that cell restores the path on Run All.

```python
os.environ["TANGO_PROJECT_ROOT"] = "/content/TANGO_Project"
```

Select **Restart session → Run all**. Use the actual path if you cloned
elsewhere. If `src/model.py` or `requirements-colab.txt` is missing, check the
checkout contents. For `Checkout differs from SOURCE_REF`, check out the
published commit identified by `SOURCE_REF`. Editing the setting alone leaves
the existing checkout at its current revision.

## `Restart runtime: imported packages differ` errors

`pip` can install the expected package version on disk while the kernel still
holds an older version in memory. Colab can also preload libraries before the
first cell. The setup message lists the `imported`, `installed`, and `require`
versions for each affected package. [Colab explanation](https://github.com/googlecolab/colabtools/issues/5197)

1. After installation, select **Runtime → Restart session** (or **Restart runtime**).
   This retains the VM and installed files.
2. Select **Runtime → Run all** to rerun from Cell A with the selected configuration.
   Restarting clears the older modules from memory.
3. If the error recurs, retain the latest version list for diagnosis. Keep the
   version check enabled and restart the kernel to reload NumPy or SciPy.

`requirements-colab.txt` pins the experimental dependencies, including the
numerical libraries and W&B. Colab manages Jupyter and the kernel. The local
tools `ipykernel`, `nbformat`, `nbclient`, and `nbconvert` are pinned in
`requirements.txt`. To preserve existing results and tracking records, resume
with a compatible configuration or use a new label for a fresh run.

## Notebook execution order

EXP00–06 use the sequence below. EXP07 has its own setup and execution
instructions. [EXP07 reproduction guide](exp07_reproducibility.md)

- **A** sets the workflow and output path before shared setup.
- **B** locates or clones the pinned source, mounts Drive if selected, and checks the workflow.
- **Shared setup** installs `requirements-colab.txt`, checks Python 3.11 or later, verifies pinned versions and thread settings, and prepares the exact data assets.
- **C** verifies the archive, manifest, and producer chain for historical review. Fresh and resumed runs skip bundle loading.
- **D** configures W&B, checks the actual model import, source, and environment, and saves a session receipt.
- **Experiment cells** call the shared runners.
- **E** displays the tracking mode, counts, receipts, and `.wandb` binaries. It leaves earlier runs intact.

See `src/notebook_controls.py` for the helpers and
`scripts/notebook_control_cells.py` for the templates. The builders regenerate
the controls. Local validation tools can pass `TANGO_NOTEBOOK_CONFIG` as JSON.
For an interactive run, edit the fields at the top of Cell A.

## Fresh execution and datasets

Fresh smoke runs work without historical bundles. EXP01–04 prepare 20 data
assets from a fixed upstream revision and verify their checksums. EXP05 generates
data from frozen configurations. EXP06 uses Wine (178 × 13) and full Optdigits
(5,620 × 64, combining `.tra` and `.tes`). The scikit-learn Digits subset contains
1,797 samples. [Dataset provenance](dataset_and_baseline_provenance.md)

Dataset preparation checks the cache using the SHA256 registry, Git blob hashes,
and the pinned source revision. It keeps verified data and provenance and only
downloads missing payloads or metadata. It rejects modified cache data and
preserves it for inspection.

Select Full, Core, or Extended explicitly in Cell A. Smoke execution verifies the
pipeline at a reduced scope. See the [scope and limitations](results_and_limitations.md)
before interpreting failed, invalid, or unavailable records or making paper comparisons.

## Historical review

Set `WORKFLOW="historical_review"` and specify the upload, Drive path, or direct
HTTPS URL in Cell A. The eight bundles have an index and checksums. Their public
`download_url` fields are pending. Fresh execution works independently of bundle
publication.

| Notebook | Bundle ID |
|---|---|
| 01 | `exp01_full` |
| 02 | `exp02_reported` or `exp02_grid` |
| 03 | `exp03_full` |
| 04 | `exp04_full` |
| 05a / 05b | `exp05_core` or `exp05_extended` |
| 06 | `exp06_full` |
| 00 debug | No bundle |

Cell C verifies the archive checksum before extraction, checks the manifest
anchor in the local bundle index `reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json`,
and validates the producer, configuration, data, and artifacts. Existing
extractions are checked in place. The review reads producer source for
provenance, while execution imports the current checkout. Select the full
bundles for EXP03 and EXP04 historical review.

For EXP01–04, Cell C prepares the datasets referenced by the selected bundle.
With verified local assets, the review runs without GitHub API access. If a
required resource is missing and the network is unavailable, the error identifies
the resource to restore. Keep the published checksums and provenance checks.

Successful scientific review requires the actual rows or figures and verified
provenance. Pending or withheld results and a zero exit code with missing
artifacts provide insufficient evidence. Historical review reads saved results.

## Storage and resume

The default Colab output is `/content/tango_runs/<RUN_LABEL>`. With Drive it is
`/content/drive/MyDrive/TANGO/colab_runs/<RUN_LABEL>`. The local default is
`results/colab_runs/<RUN_LABEL>`. Tracking and session receipts use separate
directories under the same root. `/content` is temporary. Save the executed
notebook and artifacts before leaving the VM.

Fresh runs reject existing output directories. Select a new `OUTPUT_ROOT` for
each campaign, separate from historical outputs. Result caching searches that
campaign root. Moving from the reported EXP02 stage to the grid stage can reuse
compatible results, which are recorded as cached. Dataset caches retain their
existing verification rules.

For resume, change `WORKFLOW="resume"` and retain the original source pin, scope,
stage, label, output root, cache, and numerical environment. EXP06 keeps
`RUN_SCOPE="smoke"` or `"full"`. Runners verify source, configuration, and data
identity. Use a single writer per output directory and keep runs bound to their
original platform fingerprints. The tracking refactor introduced new
source-dependent fingerprints and configuration IDs with the same scientific
formulas and validation guards. Each checkpoint requires its matching
revision. Resume restores the project and entity from the saved destination or
receipts. Supply the original destination for legacy runs that lack it.

The CLI validation adapter honors the selected `TANGO_WORKFLOW_MODE` even when
execution is enabled. `TANGO_EXP06_MODE` remains the `smoke` or `full` scope.
`TANGO_NOTEBOOK_CONFIG` from Cell A is passed through. Resuming an older
fingerprint requires its exact producer revision. Historical review uses the
separately verified producer snapshot.

## W&B and execution evidence

In Colab, open **Secrets** (the key icon), add `WANDB_API_KEY`, and enable
**Notebook access** for each notebook that needs it. In Cell A, keep
`WANDB_MODE="auto"` and choose `WANDB_PROJECT` and `WANDB_ENTITY` (the team
slug). Blank values use the fresh defaults or the saved resume destination.
Select **Run all**. In local Jupyter, set the key through the environment.

After dependency installation, Cell D reads the key from the environment or
Colab Secrets. An isolated subprocess has a total of 20 seconds to check
authentication. Receipts omit the key. Successful authentication enables
online mode. A missing or invalid key, denied Secrets access, or a lost
connection selects offline tracking while the experiment continues. Explicit
`online` also falls back to offline if authentication fails. In `offline`
and `disabled` modes, setup skips Secrets and authentication. If initialization
fails after the online check, the runner tries offline tracking and retains
checkpoints.

EXP01–06 and the debug notebook receive the project, entity, and effective
mode automatically. EXP01–04 log each configuration after its result is
available. EXP05 logs by study after execution, and EXP06 logs a batch at the
end of the runner. Metadata is available at initialization. Resume skips
tracking observations the ledger marks complete. A new study snapshot is
created only when its results change. Interrupted offline runs are retained
for recovery. [Recovery rules and limits](wandb_tracking.md#authentication-offline-behavior-and-recovery-limits)

Tracking is recorded at the configuration, study, or batch boundaries rather
than streamed during a fit. Cell E shows the mode, tracking receipts, URLs
returned by the SDK, and offline binaries. Verify public access separately.
Set `USE_DRIVE=True` to retain outputs and tracking records across Colab sessions.

Tracking automation applies to new runs. Historical review is read-only
and skips W&B authentication. Historical bundles contain receipts.
Synchronizing an offline run requires its original W&B directory and
`wandb sync`.

Cell D produces a `session_setup_only` receipt. Verify Run All from an
executed `.ipynb` with outputs, record the actual workflow (local fresh-kernel
execution, hosted fresh smoke or full execution, or hosted historical review),
and use its sharing URL for evidence.

Run the local validator.

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_notebook_controls
```

The validator writes executed notebooks, HTML, logs, and validation hashes
to a new evidence directory under `results/notebook_controls_validation/`.
`--structure-only` checks schema, syntax, control order, and scientific logic.
It allows documented W&B wiring changes and localization of display text,
while checking interpolated calculations and the rest of the code.
Validation uses offline tracking and writes new outputs. Local validation
documents local execution.
