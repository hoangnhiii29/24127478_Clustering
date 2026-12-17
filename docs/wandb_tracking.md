# W&B tracking for the fresh experimental campaign

This is the execution guide for the source tracking refactor approved on
2026-12-17. It supersedes the *blocked* status of the historical
[preflight audit](wandb_tracking_refactor_audit.md), which is retained unchanged.
The old `tango_reproduction` project and Option F journals/backups are historical
evidence. No bulk rename, rollback, historical upload or remote project operation
is part of this workflow.

## Architecture and identities

`src/wandb_tracking.py::tracking_metadata()` returns an immutable
`TrackingMetadata(name, group, tags, job_type)`. Notebook controls and runners
share its supported scientific scopes. It validates experiment/scope/stage
agreement, uses verified configuration fields, and never mutates scientific
records. The resulting kwargs go into SDK initialization, without a Public API
rename or an extra metadata run. The
[SDK initializer reference](https://docs.wandb.ai/ref/python/init/) documents
these arguments and distinguishes display names from run IDs.

| Execution path | Tracking unit | Initialization |
|---|---|---|
| Notebook 00 | Debug execution | Debug notebook cell through `init_wandb_run` |
| EXP01–04, including both EXP02 stages | Completed/failed configuration observation | `WandbTracker.log` in `src/experiment_store.py` |
| EXP05A / EXP05B | Whole study result snapshot | `experiments/exp05_ablation.py::track_results` |
| EXP06 | Batch of unlogged result signatures | `experiments/exp06_new_datasets.py::_track` |
| Explicit result exporters | Aggregate export, separate from original execution | `scripts/log_reproduction_wandb.py`, `scripts/log_exp05_wandb.py`, job type `result-export` |

Verification-only legacy scripts retain their separate, offline verification
groups. They are not part of the fresh notebook campaign. Option F maintenance
is neither invoked nor required. Exporters are opt-in utilities, not notebook
steps, and reject `historical_review`.

Scientific `config_id`, EXP01–04 `computation_id`, source/package fingerprints,
and layered provenance still use their original formulas and inputs. They include
producer source bytes. The approved new source revision therefore has new hashes,
IDs and checkpoint paths. Tracking fields are not added as scientific hash inputs.
The existing EXP06 frozen config already contains historical W&B defaults; those
bytes remain unchanged, while the execution destination is passed separately.

W&B immutable IDs remain SDK-created for configurations and studies. EXP06 keeps
its original explicit ID: the first 16 hex characters of the hash of pending
record signatures. Display names never decide completion, cache reuse or resume.
`RUN_LABEL` selects an output directory; session receipts identify individual
notebook setup sessions. Neither is a substitute for scientific identity.

## Names, groups, tags and job types

Configuration names have this shape:

```text
EXPERIMENT_SCOPE[_STAGE]_DATASET_METHOD[_kN][_sqQ][_dtD][_betaB][_seedN]_idCONFIG16_obsRESULT10_LABEL
```

`sq` is similarity quantile and `dt` is density threshold, both used in the
verified EXP01 grids. The method uses the verified variant, so
`TANGO-typicality`, `TANGO-a`, `TANGO-b` and `TANGO-c` remain distinguishable.
Spaces/punctuation become readable tokens (`QuickShift`, `MNIST-AE`,
`synthetic-1`). Complete parameters remain in scientific config. The config
suffix distinguishes settings even when a parameter is omitted from the name;
the observation suffix distinguishes different outcomes/retries of the same
configuration. A new output label distinguishes fresh executions. Names are
bounded to 255 characters, retaining suffixes; long labels retain a digest.
Names are descriptive, not globally unique database keys.

```text
EXP05A_SCOPE_DependencyWeight_idSNAPSHOT16_LABEL
EXP05B_SCOPE_DensityWeight_idSNAPSHOT16_LABEL
EXP06_SCOPE_BenchmarkBatch_idBATCH16_LABEL
DEBUG_smoke_moons_TANGO_k15_seed42_idSOURCE16_LABEL
```

Study names do not imply a single family, strategy, dataset seed or algorithm
seed. Their suffix binds the frozen config hash and the actual sorted study
records. EXP06 names do not imply one method or dataset. Debug uses the actual
default Moons/k15/seed42 configuration, not an invented example.

| Experiment | Supported groups | Job type |
|---|---|---|
| DEBUG | `DEBUG_smoke` | `debug` |
| EXP01 | `EXP01_smoke`, `EXP01_full` | `configuration` |
| EXP02 | `EXP02_smoke_reported`, `EXP02_smoke_grid`, `EXP02_full_reported`, `EXP02_full_grid` | `configuration` |
| EXP03 | `EXP03_smoke`, `EXP03_full` | `configuration` |
| EXP04 | `EXP04_smoke`, `EXP04_full` | `configuration` |
| EXP05A | `EXP05A_smoke`, `EXP05A_core`, `EXP05A_extended` | `ablation-study` |
| EXP05B | `EXP05B_smoke`, `EXP05B_core`, `EXP05B_extended` | `ablation-study` |
| EXP06 | `EXP06_smoke`, `EXP06_full` | `benchmark-batch` |

Groups combine experiment, scientific scope and EXP02 stage. They are not nested
folders and contain no session/resume identity. Job types describe granularity;
`resume` is never a scientific scope, tag or job type.

Tags are deduplicated filters: lowercase experiment; scope; EXP02 stage;
`reproduction` (EXP01–03), `ablation` (EXP04–05), `evaluation` (EXP06), or `debug`;
the tracking unit; and the configuration's verified method/variant. Study and
batch runs receive no misleading individual-method/variant tag. `local` or
`colab` is added only from the execution context established by notebook
bootstrap/controls. Standalone callers without that context omit a platform tag.
No tag asserts scientific success or substitutes for provenance/status fields.

Concrete metadata examples from actual repository specifications, along with
before/after hashes, are in [validation evidence](wandb_tracking_validation.json).
These are generated previews, not claimed remote runs or experimental results.
Final observation/study/batch suffixes depend on records produced during execution.

## Before and after initialization

Previously the configuration tracker explicitly passed
`name=record['config_id'][:16]` and `group=record['experiment']`; it passed no tags
or job type. That explicit argument caused the old SHA-prefix display names.

The configuration tracker now uses this structure:

```python
metadata = tracking_metadata(experiment, scope, record=record, stage=stage,
                             run_label=output.name, observation=record_signature)
with init_wandb_run(
    project=resolved_project, entity=resolved_entity,
    mode=mode, dir=str(output), **metadata.init_kwargs(),
    config=existing_scientific_config,
    settings=wandb.Settings(init_timeout=30),
) as run:
    ...
```

The actual code retains scientific config fields, environment logging, settings,
output paths, scalar metrics, status and error summaries. Study and batch initial
configs also retain their previous scientific contents. Known online recovery
uses its recorded immutable ID with `resume="must"` and omits presentation kwargs
so existing metadata is retained. Fresh runs still use the original ID allocation
policy. No metadata is patched after a run finishes.

## Coverage, caching and receipt preservation

EXP02 reported and grid share the configuration tracker, and the notebook passes
the stage explicitly. The previous cache branch saved a reused result and
continued before tracking. It now calls the same tracker after the existing
copy/checkpoint operations. It does not change the fit decision, cache validation,
metrics, grids or hyperparameters.

Reused runs carry `tracking_provenance.result_origin="cached"`, the original
producer output/config reference, implementation identity, runtime source and
current experiment/scope/stage association. Their inherited duration is logged
as `producer_runtime_seconds`; it is not reported as newly measured runtime.
Scientific checkpoints retain their original `reused_from`, `runtime_source`,
metrics, timings and artifact hashes. Absolute producer references work when
campaign storage is outside the source checkout, as on Colab/Drive.

Notebook controls restrict result-cache lookup to the selected `OUTPUT_ROOT`
campaign via `TANGO_REPRODUCTION_CACHE_ROOT`. Choose a **new empty campaign root**.
Historical output directories are outside this cache. The first fresh results
are recomputed; later experiments may legitimately reuse validated results with
identical computation ID and numerical environment within the campaign. In
particular Reported→Grid reuse is allowed and now tracked as Grid. CLI retains
the original `results/reproduction` cache default; set the campaign environment
variable explicitly, or use existing `--no-cache` for deliberate recomputation.
Raw dataset caches are separate and may be shared if their existing validation
passes. Reusing data assets does not mean reusing experimental predictions.

Configurations and EXP05 use a small `tracking_ledger.json`, separate from all
scientific hashes. It journals pending, initialized and completed observations.
Completed entries prevent duplicate SDK calls and restore a missing receipt
without recreating a run. A failure before initialization can be retried on
resume without refitting. Configuration retry coverage runs after the original
source/config/data/checkpoint guards, including for valid completed records.
Invalid/unavailable records retain the existing scientific status behavior and
do not acquire fabricated scores or successful runs.

EXP05 signatures sort the actual study records by config ID. Reordering an
unchanged table does not create a run. New scientific observations after a
partial execution legitimately create a new study snapshot; completed snapshots
remain in the receipt history. The table still covers the whole study with all
its statuses/variants/seeds. EXP06 retains its original batch signature ledger.

`tracking.json` appends distinct receipts, retaining earlier entries and their
project/entity, signatures, names and provenance. Existing legacy receipt files
without the new ledger/schema are left byte-for-byte unchanged, without replay
or rename. A standalone legacy configuration lacking reliable scope retains its
old hash display name and receives a `legacy-metadata` marker; normal fresh
runner records always have the required scope and readable metadata.

## Authentication, offline behavior and recovery limits

Notebook authentication is unchanged: `auto`/`online` reads an environment key or
Colab Secret after dependency setup and runs a bounded verification probe.
Missing credentials/authentication/network select offline. Explicit offline or
disabled does not fetch Secrets. Fresh online init failures fall back offline,
and subsequent fresh inits in that process avoid repeated network waits.
Secrets and SDK exception text are not serialized into new tracking errors.

Scientific resume and W&B resume are separate. A known unfinished online tracking
run uses its saved ID with `resume="must"`; if online recovery is unavailable,
it is retained without creating an offline duplicate. Other newly initialized
observations can continue using the normal offline fallback. A known unfinished
offline SDK run is preserved and is not automatically replayed: offline SDK
history cannot safely be resumed in place. Tracking errors do not delete or
invalidate scientific checkpoints.

Keep the original `.wandb` directory and ledger for such interrupted tracking
attempts. Diagnose/recover the original tracking evidence or explicitly export
verified **current-campaign** results as a separate `result-export`; neither
operation certifies the original tracking attempt as complete. Do not delete
the ledger or modify original receipts to force a retry. There remains an
unavoidable crash window between SDK allocation and saving its returned ID;
cross-system exactly-once delivery is not claimed. Normal successful resume,
pre-init retry and known-ID online recovery are covered by regression tests.

Online SDK completion means logging succeeded, not public visibility or scientific
success. Offline completion means a local record exists, not that it was synced.
Only an authorized later `wandb sync` of the selected original directories can
upload offline evidence. The real offline SDK test fixtures are marked as tests
and **must never be synced as experimental results**.

## Fresh configuration for all eight notebooks

Use one newly committed/pushed `SOURCE_REF` for the whole campaign. In Cell A set
`WORKFLOW="fresh"`, `WANDB_MODE="auto"`, `USE_DRIVE=True`, and choose a new empty
`OUTPUT_ROOT`, for example `/content/drive/MyDrive/TANGO/final_20261217_a` if unused.
Set `WANDB_PROJECT="tango_reproduction_final"` and
`WANDB_ENTITY="nhnhi2436-faculty-of-it-university-of-science-vnuhcm"`, or leave both
blank to use these centralized fresh defaults. Both remain configurable. The
user creates/selects the remote project and supplies Colab Secrets; no project
creation, deletion or visibility change is automated here.

| Notebook / fixed experiment | Supported `RUN_SCOPE` | `BENCHMARK_STAGE` | Suggested labels, each used once |
|---|---|---|---|
| `00_algorithm_debug.ipynb` / DEBUG | `smoke` | Leave `reported` | `final_debug_smoke_a` |
| `01_synthetic_datasets.ipynb` / EXP01 | `smoke`, then `full` | Leave `reported` | `final_exp01_smoke_a`, `final_exp01_full_a` |
| `02_real_world_benchmark.ipynb` / EXP02 | `smoke` and `full` | Each of `reported`, `grid` | `final_exp02_smoke_reported_a`, `final_exp02_smoke_grid_a`, `final_exp02_full_reported_a`, `final_exp02_full_grid_a` |
| `03_parameter_sensitivity.ipynb` / EXP03 | `smoke`, then `full` | Leave `reported` | `final_exp03_smoke_a`, `final_exp03_full_a` |
| `04_original_ablation.ipynb` / EXP04 | `smoke`, then `full` | Leave `reported` | `final_exp04_smoke_a`, `final_exp04_full_a` |
| `05a_dependency_weighting.ipynb` / EXP05A | `smoke`, `core`, `extended` | Leave `reported` | `final_exp05a_smoke_a`, `final_exp05a_core_a`, `final_exp05a_extended_a` |
| `05b_density_weighting.ipynb` / EXP05B | `smoke`, `core`, `extended` | Leave `reported` | `final_exp05b_smoke_a`, `final_exp05b_core_a`, `final_exp05b_extended_a` |
| `06_new_dataset_evaluation.ipynb` / EXP06 | `smoke`, then `full` | Leave `reported` | `final_exp06_smoke_a`, `final_exp06_full_a` |

Scope record counts are unchanged: EXP01 8/536; EXP02 reported 11/176 and grid
13/3312 (smoke/full, including unavailable records); EXP03 6/612; EXP04 4/32;
EXP05A smoke/core/extended 20/450/600; EXP05B 8/160/400. EXP06 starts with 12/434
search candidates across both datasets before its existing selected repeats.
These are planned records, not successful fit counts or W&B run counts.

Run smoke for every supported family/stage first. Full/Core/Extended require
explicit selection after smoke verification. Keep requirements-colab.txt,
scientific configs, seeds, data, normalization and original evaluation unchanged.
Do not run multiple writers against the same label/output. Sequential campaign
execution also makes cache producers clear. Keep `_tracking`, `_sessions`, run
outputs and offline W&B directories on Drive across interrupted Colab sessions.

For interruption, restart with the **same committed source, environment, original
scope/stage, label, root and cache**. Set only `WORKFLOW="resume"`; project/entity
may be blank to recover the saved destination. Conflicting destinations are
rejected. Legacy sessions without a saved destination require explicit original
project/entity, not a guess based on `tango-reproduction` versus
`tango_reproduction`. Old checkpoints require their original source revision;
new checkpoints require this new revision. No cross-revision resume or migration
is supported or needed.

Historical review remains `WORKFLOW="historical_review"`, read only, using the
original trusted producer/config/data/artifact chain. It obtains no credentials,
creates no W&B runs and never uploads historical results.

## Verification checklist

After every real Colab smoke and experiment:

- Verify the executed notebook's source SHA, actual platform and numerical pins.
- Check original scope/stage, planned/completed/pending/failed/invalid/unavailable
  counts and scientific warnings; a finished W&B run is not proof all fits passed.
- Confirm names, groups, tags, job types and resolved project/entity in receipts.
- Compare configuration/study/batch tracking counts with their eligible units;
  distinguish cached Grid records and partial/new study snapshots.
- Resume the same smoke once: no completed fits or successful tracking units
  should be duplicated. Preserve predictions, producer references and receipts.
- Inspect tracking errors and keep any offline binaries/recovery evidence.
- Save the executed `.ipynb` and actual share/run URLs when available. Public
  visibility needs independent verification; a source-opening link is insufficient.

The completed local validation and its limits are recorded in
[the validation report](wandb_tracking_validation.md). Hosted execution and real
online tracking remain unverified until the user performs Colab smoke tests.

## Commit, push and obtain SOURCE_REF

The implementation does not commit or push. Review the task's changed-file list
in the validation report. There are also separately staged historical Option F
files and `AGENTS.md`; leave them staged unless deliberately including them in a
separate review. A selective commit can use the exact task paths:

```powershell
$trackingFiles = @(
  'README.md', 'docs/google_colab_setup_guide.md', 'docs/reproduction_execution.md',
  'docs/wandb_tracking.md', 'docs/wandb_tracking_validation.md', 'docs/wandb_tracking_validation.json',
  'docs/wandb_tracking_refactor_audit.md',
  'src/wandb_tracking.py', 'src/experiment_store.py', 'src/notebook_controls.py',
  'experiments/common.py', 'experiments/exp05_ablation.py', 'experiments/exp06_new_datasets.py',
  'scripts/build_debug_notebook.py', 'scripts/notebook_control_cells.py',
  'scripts/notebook_common.py', 'scripts/validate_notebook_controls.py',
  'scripts/log_reproduction_wandb.py', 'scripts/log_exp05_wandb.py',
  'notebooks/00_algorithm_debug.ipynb', 'notebooks/01_synthetic_datasets.ipynb',
  'notebooks/02_real_world_benchmark.ipynb', 'notebooks/03_parameter_sensitivity.ipynb',
  'notebooks/04_original_ablation.ipynb', 'notebooks/05a_dependency_weighting.ipynb',
  'notebooks/05b_density_weighting.ipynb', 'notebooks/06_new_dataset_evaluation.ipynb',
  'tests/test_wandb_tracking.py', 'tests/test_notebook_controls.py',
  'tests/test_notebook_execution_infrastructure.py', 'tests/test_tracking_metadata.py',
  'tests/test_tracking_execution.py', 'tests/test_tracking_offline_sdk.py',
  'tests/test_tracking_identity.py', 'tests/fixtures/tracking_identity_contract.json'
)
git add -- $trackingFiles
git diff --cached --stat -- $trackingFiles
git diff --cached --check -- $trackingFiles
git commit --only -m "Standardize experiment tracking for fresh Colab execution" -- $trackingFiles
git push
git rev-parse HEAD
```

Copy that full 40-character published SHA into Cell A `SOURCE_REF` in all eight
working Colab notebooks. Do not commit source notebooks again merely to replace
their empty source-pin placeholder with their own commit SHA. Retain the original
preflight audit unchanged; local detailed report directories remain
ignored evidence and are not necessary to run the notebooks. Review the diff
before executing the commit commands and include no keys or runtime W&B data.
