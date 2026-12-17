# Tracking refactor ? post-change validation

Local Windows validation on 2026-12-17. The source refactor is implemented; a new commit/push and user-run Colab smoke tests are still required. No full experiments, complete notebook execution, remote W&B run/project mutation, commit or push was performed.

## Scientific equivalence and identity policy

The user approved new source-dependent fingerprints, computation IDs, configuration IDs and checkpoint paths. The fingerprint/ID formulas, inventories, scientific inputs, strict resume guards and provenance trust policy remain unchanged. Tracking source remains in the hash inventory; no historical hash substitution or exclusion was added.

Validation checks 27 frozen function contracts (AST equality with explicitly reviewed tracking calls/cache-location/provenance-path/EXP06 destination-default normalization), 30 byte-exact scientific/config/reference files, and all 16 supported EXP01?05 specification enumerations. No algorithm, data, preprocessing, parameter grid, seed, metric or frozen config was changed. EXP06 grid and selection checks are included in its existing scientific test suites.

The independent before/after worker comparison uses the existing 180-point Moons/k15/seed42 test fixture. All 19 saved numerical arrays, including KNN, sparse similarity, density, leaders, typicality, subclusters, PBSim and labels, match exactly; all evaluated metrics match. Runtime is not compared. This bounded result does not establish universal bitwise repeatability for every dataset/platform; existing spectral limitations remain.

Full machine-readable inputs, hashes and previews: [validation JSON](wandb_tracking_validation.json). Detailed local evidence is retained under `reports/wandb_tracking_refactor_20261217/`.

| Fingerprint | Before | After |
|---|---|---|
| EXP01_to_EXP05 | `ba65386e4b8b44d837d2e04274fa456d021cb53cdb351705aecaf646519f409e` | `9ab6f38301c7b94c63d5286d84c33383a3b75ced4bfaae4d795c4d39a4ad63ba` |
| EXP06 | `ebbe56869542c9da609ccfd2485228c6e9de8aa939992294d93d82ff10536cba` | `92052b3038114b3f73324ad40f503d466670237536dfefc45d4f138e46c0ce1d` |

Representative identities hold every non-source scientific input constant:

| Family | Before configuration ID | After configuration ID |
|---|---|---|
| EXP01 | `974e8d58366c409565c2519873f9293586eb80de4fc2c58c6e7a61b541b8b257` | `2e6ff8a27417fd83d171d8109befe9c5294f0c010e760cf9f450f64601ae7145` |
| EXP05A | `f0c6f33c40b5c7837ef20ec55096c082ab0a1ef25c3cbc99e259792b115af202` | `849377a50ded040c4eee9e6fa28f6f36f09e1a17b6cf656833795eb90cb7c00f` |
| EXP06 | `845d9d83f7995494a1a750ba7c8e826579d2c152a02538ad9f5a4951a98ee488` | `d75eef29c9c4b8618de744f3dab02a0e290e4b6138cfd69433d09726d46b03d1` |

EXP01 computation-ID and all six layered computation comparisons are recorded in JSON. Changes are expected consequences of the new producer source; canonical scientific configuration hashes remain equal when their inputs remain equal. These calculated IDs are comparison evidence, not claims that fresh experiments have already executed.

## Fresh/resume and tracking validation

- Configuration, study, batch and debug names/groups/tags/job types are validated against actual supported scopes and stages. Exhaustive configuration-plan naming checks find no collisions in the tested grids; suffixes distinguish scientific settings, observations and output labels.
- Fresh execution uses a new output and namespace; existing directories remain protected. Compatible current-revision resume skips completed fits and successful tracking observations. Interrupted/running checkpoints, explicit failed-fit retry and corrupt-data/checkpoint/source rejection remain covered.
- Cross-revision resume is deliberately rejected. Old checkpoints use their original source and compatible environment; new checkpoints use this revision. No checkpoint/manifest migration was added.
- EXP02 Grid cached predictions are tracked with Grid association, cached-origin/producer provenance and producer runtime. Mocked integration proves no additional fits occur, no fresh runtime is fabricated, and resume/retry does not duplicate successfully tracked observations.
- EXP05 deduplicates sorted study snapshots, preserves old receipts and permits new snapshots only for changed scientific records. Tests cover pre-init failure, online-to-offline fallback, repeated resume, legacy receipts, partial/new results and recovery by saved online ID.
- EXP06 retains its original batch-ID/signature formulas and normal ledger skipping. Its initial scientific config is preserved while presentation fields are standardized.
- Online SDK tests are mocked. An isolated real pinned-SDK offline test checks supported kwargs, metadata and the resulting `.wandb` binary without credentials or remote execution. Test binaries are fixture evidence and must not be synced as experiments.
- Historical review guards prevent initialization/exports and tracking writes. Legacy receipts remain byte-exact in the compatibility tests. Authentication/Secrets/fallback tests verify no credential leakage.
- Explicit exporters use `result-export` metadata and report the actual mode after fallback. They are not invoked by notebooks or this task.

## Historical preservation

The preservation inventory checks 106,126 original files across results, historical W&B organization reports and references. SHA-256 was rechecked for 45,912 JSON/JSONL/CSV/Markdown files; all original file sizes and nanosecond modification timestamps were checked. No changes were found. Binary content hashes were not inventoried, so the binary evidence is size/timestamp preservation rather than a claim of a full binary rehash.

Pre-existing staged `AGENTS.md`, Option F maintenance script/tests/documentation and the original preflight report were left unchanged. Historical output writers were not invoked. No remote inventory or public-visibility assertion is inferred from local tests.

## Test results

**Final full suite: 711 passed, 1 skipped, 9 expected warnings in 153.44 seconds.** The JUnit result is `reports/wandb_tracking_refactor_20261217/verified_tests.xml`. The one skip is the Windows native symlink-privilege test. Expected disconnected-graph and SDK deprecation warnings do not change scientific behavior. This includes scientific regression, existing maintenance tests, mocked SDK integration, offline SDK and all new tracking tests. A final test-only parser portability adjustment was followed by 3/3 passing identity-contract tests; production source fingerprints are unchanged. Python 3.12/hosted execution itself was not run.

All eight notebooks pass schema, syntax, control order and scientific-cell equivalence validation, permitting only the explicit W&B wiring changes. Source notebooks remain unexecuted. Local structural checks, mocked SDK integration and offline fixtures do not certify local fresh-kernel Run All, hosted Colab execution or real online tracking.

An earlier full-suite attempt had 22 bootstrap-fixture failures because the chosen temp root was inside this repository and 7 resume-fixture failures because legacy fixtures had no original destination. Tests now use an OS temp root, and CLI adapter tests supply/verify their original project/entity. The production adapter forwards both fields for every notebook. The initial collection indentation error was corrected before passing runs; earlier JUnit files remain in the local report directory.

## Actual-configuration metadata previews

These strings were generated by the shared metadata builder from actual repository configurations. They are not remote run names or experimental results. Configuration previews use actual dataset identities and projected current-source configuration IDs; real logging adds its actual observation suffix. Study/batch previews use frozen configuration identity; real suffixes bind actual result snapshots/pending records. The fixed label `preview` marks their illustrative execution context.

| Experiment / scope | Generated preview name | Group | Job type |
|---|---|---|---|
| EXP01 / full | `EXP01_full_synthetic-1_TANGO-typicality_k20_seed42_id2e6ff8a27417fd83_preview` | `EXP01_full` | `configuration` |
| EXP01 / full | `EXP01_full_synthetic-1_TANGO_k20_seed42_id137feb2e52d75fa6_preview` | `EXP01_full` | `configuration` |
| EXP01 / full | `EXP01_full_synthetic-1_QuickShift_k20_sq0.0_seed42_id1da10a055a522328_preview` | `EXP01_full` | `configuration` |
| EXP01 / full | `EXP01_full_synthetic-1_DPC_k20_sq0.0_dt0.0_seed42_id4e9f6d4f0604bc3d_preview` | `EXP01_full` | `configuration` |
| EXP02 / full | `EXP02_full_reported_wdbc_TANGO_k86_seed42_id4e000eedded4e7e6_preview` | `EXP02_full_reported` | `configuration` |
| EXP02 / full | `EXP02_full_grid_wdbc_TANGO_k20_seed42_id54e6cc888154d636_preview` | `EXP02_full_grid` | `configuration` |
| EXP03 / full | `EXP03_full_wdbc_TANGO_k20_seed42_id8ed7373425896661_preview` | `EXP03_full` | `configuration` |
| EXP04 / full | `EXP04_full_heartEW_TANGO-a_k35_seed42_id45e2447427533ad9_preview` | `EXP04_full` | `configuration` |
| EXP04 / full | `EXP04_full_heartEW_TANGO-b_k35_seed42_idd505b92be65a31d2_preview` | `EXP04_full` | `configuration` |
| EXP04 / full | `EXP04_full_heartEW_TANGO-c_k35_seed42_id73cffb00b6ae58bd_preview` | `EXP04_full` | `configuration` |
| EXP04 / full | `EXP04_full_heartEW_TANGO_k35_seed42_id80351970ae7f3ab9_preview` | `EXP04_full` | `configuration` |
| EXP05A / smoke | `EXP05A_smoke_DependencyWeight_id3035e720dd98926e_preview` | `EXP05A_smoke` | `ablation-study` |
| EXP05A / core | `EXP05A_core_DependencyWeight_idd4ad0528adc8199d_preview` | `EXP05A_core` | `ablation-study` |
| EXP05A / extended | `EXP05A_extended_DependencyWeight_id9c6d7f48d31323cc_preview` | `EXP05A_extended` | `ablation-study` |
| EXP05B / smoke | `EXP05B_smoke_DensityWeight_id3035e720dd98926e_preview` | `EXP05B_smoke` | `ablation-study` |
| EXP05B / core | `EXP05B_core_DensityWeight_idd4ad0528adc8199d_preview` | `EXP05B_core` | `ablation-study` |
| EXP05B / extended | `EXP05B_extended_DensityWeight_id9c6d7f48d31323cc_preview` | `EXP05B_extended` | `ablation-study` |
| EXP06 / smoke | `EXP06_smoke_BenchmarkBatch_id395e74ed3c202f86_preview` | `EXP06_smoke` | `benchmark-batch` |
| EXP06 / full | `EXP06_full_BenchmarkBatch_id6b23478b8ac4b3a0_preview` | `EXP06_full` | `benchmark-batch` |
| DEBUG / smoke | `DEBUG_smoke_moons_TANGO_k15_seed42_id9ab6f38301c7b94c_preview` | `DEBUG_smoke` | `debug` |

## Changed files in this implementation

Production source and notebook/build wiring:

- `src/experiment_store.py`
- `src/notebook_controls.py`
- `src/wandb_tracking.py`
- `experiments/common.py`
- `experiments/exp05_ablation.py`
- `experiments/exp06_new_datasets.py`
- `notebooks/00_algorithm_debug.ipynb`
- `notebooks/01_synthetic_datasets.ipynb`
- `notebooks/02_real_world_benchmark.ipynb`
- `notebooks/03_parameter_sensitivity.ipynb`
- `notebooks/04_original_ablation.ipynb`
- `notebooks/05a_dependency_weighting.ipynb`
- `notebooks/05b_density_weighting.ipynb`
- `notebooks/06_new_dataset_evaluation.ipynb`
- `scripts/build_debug_notebook.py`
- `scripts/log_exp05_wandb.py`
- `scripts/log_reproduction_wandb.py`
- `scripts/notebook_common.py`
- `scripts/notebook_control_cells.py`
- `scripts/validate_notebook_controls.py`

Documentation and tests added/updated:

- `README.md`
- `docs/google_colab_setup_guide.md`
- `docs/reproduction_execution.md`
- `docs/wandb_tracking.md`
- `docs/wandb_tracking_validation.md`
- `docs/wandb_tracking_validation.json`
- `tests/test_notebook_controls.py`
- `tests/test_notebook_execution_infrastructure.py`
- `tests/test_wandb_tracking.py`
- `tests/test_tracking_metadata.py`
- `tests/test_tracking_execution.py`
- `tests/test_tracking_identity.py`
- `tests/test_tracking_offline_sdk.py`
- `tests/fixtures/tracking_identity_contract.json`

The unchanged `docs/wandb_tracking_refactor_audit.md` was created in the preceding preflight turn and remains part of the task history. Local report scripts, snapshots, inventories, XML and fixture outputs are retained under the ignored report directory; they are not deployment dependencies.

## Remaining limits and next actions

No full experimental results or hosted/online evidence were produced. Real Colab smoke tests must confirm credentials, project access, runtime package compatibility and actual tracking before Full/Core/Extended execution. Existing unavailable baselines, invalid configurations, spectral repeatability and statistical limitations were not changed.

A known unfinished offline SDK record is preserved for recovery instead of duplicated; a known online record requires online recovery using its saved ID. A crash before the SDK-returned ID can be journaled cannot be guaranteed exactly once across local/remote systems. Preserve original directories/receipts and use the documented recovery boundaries, rather than deleting evidence or weakening guards.

[The tracking guide](wandb_tracking.md) contains the final conventions, before/after initialization, full eight-notebook fresh configuration table, smoke/post-experiment checklists, cache policy, resume instructions and exact selective commit/push/SOURCE_REF commands. Nothing was committed or pushed automatically.
