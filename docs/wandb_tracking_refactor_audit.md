# W&B tracking refactor: preflight audit and identity blocker

Date: 2026-12-17. Status: **implementation blocked by the identity/resume
constraints in the requested task, section 20**. This is an audit, not a claim
that the refactor or Colab preparation is complete.

No production Python source, notebook, scientific configuration, original
manifest, checkpoint, receipt or remote W&B record was changed by this audit.
The pre-existing changes to `AGENTS.md` and the untracked Option F maintenance
files were left alone. No maintenance command, experiment, notebook execution,
remote W&B operation, commit or push was performed.

## Blocking finding

The existing implementation does not separate tracking presentation source from
computation identity. Consequently, changing tracking code while retaining all
existing identity values and cross-revision resume compatibility is not an
ordinary metadata-only change under the current identity policy.

1. `src/experiment_store.py::implementation_version()` hashes complete top-level
   `src/*.py` files (except `experiment_artifacts.py`) and all `experiments/*.py`
   files, plus numerical package versions. This includes `wandb_tracking.py`,
   `experiment_store.py`, `notebook_controls.py`, and all the experiment runners.
2. `experiments/common.py::_run_locked()` includes that implementation digest
   in the computation payload, hashes it into `computation_id`, and includes the
   computation payload in `config_id`. The latter also determines checkpoint and
   prediction paths. It rejects a resume if the implementation digest changes.
3. `experiments/exp05_ablation.py::execute()` includes the same source digest in
   each configuration identity. Its resume guard requires the recorded source
   digest to equal today's digest before continuing.
4. `experiments/exp06_new_datasets.py::computation_version()` separately hashes
   all top-level `src/*.py` files except rendering, its own runner, and EXP06
   dataset/evaluation modules. `build_plan()` includes this source digest in
   each plan entry before hashing its `config_id`; checkpoint validation rejects
   a different source digest.
5. `src/provenance.py::layered_identity()` also records byte-exact global source
   and transitive import closure identities. `validate_layered()` compares them
   strictly. Its documented policy explicitly says it never relaxes the legacy
   resume guard. The tracking module belongs to every experiment's computation
   closure.

Thus even a tracking-only source edit changes existing hash inputs. Moving the
helper to a new top-level `src/` module also changes the inventory. Editing only
notebook templates cannot correct the configuration-level run initialization
inside experiment subprocesses. Runtime patching, substituting historical source
hashes, or silently excluding files from provenance would change the trust policy
or misrepresent the executed source; none was implemented.

## Reproducible evidence

The [probe source](../reports/wandb_tracking_refactor_preflight_20261217/probe_identity.py)
and [machine-readable results](../reports/wandb_tracking_refactor_preflight_20261217/identity_probe.json)
demonstrate this without modifying production source. The probe appends one
comment to the bytes of `src/wandb_tracking.py` **in memory only**, replaces that
file's hash in a copied inventory, and applies the existing canonical hashing
formulas. It uses scientific inputs from an actual EXP01 checkpoint, the frozen
EXP05 smoke configuration, and an actual EXP06 plan entry. No models are fitted.

| Identity | Current source | Hypothetical comment edit |
|---|---|---|
| EXP01–05 implementation | `ba65386e4b8b44d837d2e04274fa456d021cb53cdb351705aecaf646519f409e` | `afdd2a9e4449c6cb1d92854b5c02709a1f089b02883b832d842f3dcc5d558f2d` |
| EXP06 computation | `ebbe56869542c9da609ccfd2485228c6e9de8aa939992294d93d82ff10536cba` | `3621282c85e5757251c549457fc5ff8c55696091be68495b378588d334a789a9` |

| Representative configuration | Current-source ID | ID after hypothetical edit |
|---|---|---|
| EXP01 | `974e8d58366c409565c2519873f9293586eb80de4fc2c58c6e7a61b541b8b257` | `be3c28895fbdcb04b725b4fd3f4db216225f58a002d9993223e30909f03d10e4` |
| EXP05A | `f0c6f33c40b5c7837ef20ec55096c082ab0a1ef25c3cbc99e259792b115af202` | `e10e5d085f06b5aefe804ebf69c9dedff0b04c5291df6bad5527285f09195fbe` |
| EXP06 | `845d9d83f7995494a1a750ba7c8e826579d2c152a02538ad9f5a4951a98ee488` | `3b0b1ed16162314c6bbfc2464a39bf628f038046b23545e11f9d91af9134ef8a` |

These are calculated sensitivity examples for the current working tree, not
historical run IDs and not new experimental results. All other scientific
payload fields were held constant. The probe verifies that the actual source
fingerprints are identical before and after the probe. The JSON records the
HEAD and complete input payloads; hashes are specific to these source bytes and
installed numerical versions.

To repeat locally, choose a new JSON filename because the probe uses exclusive
creation:

```powershell
.\.venv\Scripts\python.exe -B reports/wandb_tracking_refactor_preflight_20261217/probe_identity.py reports/wandb_tracking_refactor_preflight_20261217/identity_probe_repeat.json
```

## Current tracking entry points

| Entry point | Actual tracking unit | Current presentation/identity behavior |
|---|---|---|
| Notebook 00, generated by `scripts/build_debug_notebook.py` | Debug execution | Group `DEBUG`, name `algorithm-debug`; SDK creates run ID. Debug source identity additionally includes notebook/builder bytes. |
| `src/experiment_store.py::WandbTracker.log`, invoked by `experiments/common.py` for EXP01–04 | One newly executed completed/failed configuration | Name `config_id[:16]`, group experiment identifier, no tags/job type; SDK creates run ID. |
| `experiments/exp05_ablation.py::track_results` | One study run per represented EXP05A/B study per tracking invocation | Name study/scope/config-hash prefix; group study; broad EXP05/scope tags; no job type; SDK creates run ID. |
| `experiments/exp06_new_datasets.py::_track` | One batch of records whose signatures have not been logged | Name mode plus batch digest; group from frozen config; explicit run ID derived from pending record signatures; ledger prevents normal duplicate batch logging. |
| `scripts/log_reproduction_wandb.py` | Retrospective aggregate per saved experiment output | Direct SDK init, output-directory name, experiment group. Separate from execution-time configuration tracking. |
| `scripts/log_exp05_wandb.py` | Retrospective complete-metadata export per study | Direct SDK init, separate export naming/tags, appends export history and updates manifest. Must not be used for historical review in this task. |
| `scripts/verify_exp01_equivalence.py::log_wandb` | Selective verification report | Direct offline SDK init, verification-specific group. Local-only legacy verification utility. |
| `scripts/verify_exp02_exp06_evidence.py::track` | Selective verification report | Direct offline SDK init, verification-specific group. Local-only legacy verification utility. |

`src/wandb_tracking.py::init_wandb_run` wraps SDK initialization and online to
offline fallback for execution-time entry points. It preserves the other kwargs.
Logging uses run methods (`run.log`, `run.summary`, `run.log_artifact`), and context
managers finish runs. No metric-definition or explicit SDK resume argument was
found in the execution-time initializers inspected here. Local checkpoints and
ledgers, rather than display names, control execution resume.

`scripts/organize_wandb_runs.py` and the historical Option F reports/journals are
maintenance surfaces. They were not executed or modified. This audit does not
verify the user-reported count of 1,220 remote runs or any remote project state.

## Identity distinctions

- Scientific config ID: content hash used for planned configurations and local
  checkpoint/prediction paths. It currently incorporates producer source identity.
- Computation fingerprint: byte-exact source/package inventory digest, plus
  additive transitive/global source provenance. EXP01–04 also have a per-record
  `computation_id` for computational reuse.
- W&B run ID: SDK-provided ID for most families; EXP06 explicitly supplies the
  pending-batch digest prefix. This is separate from `config_id[:16]` display text.
- W&B display name/group/tags/job type: presentation/filtering fields. The current
  hash-based display name is caused by the explicit `name=record['config_id'][:16]`
  argument in `WandbTracker.log`, not W&B's default random naming.
- Experiment run label: Cell A `RUN_LABEL`, which selects the output directory
  under `OUTPUT_ROOT`. It must remain stable for resume.
- Execution session: individual setup/session receipts under `_tracking` and
  `_sessions`, distinct from scientific scope and W&B run identity.

## Scope, project and EXP02 findings

`src/notebook_controls.py::SCOPES` supports DEBUG smoke; EXP01–04/06 smoke/full;
EXP05A/B smoke/core/extended. EXP02 additionally supports reported/grid stages.
Resume recovers the original scientific scope, not a scope named `resume`.

All eight Cell A templates/notebooks currently default to project
`tango-reproduction` and empty entity. This differs from the user's stated remote
project `tango_reproduction` (underscore). Project/entity remain configurable;
neither remote project was contacted. A later implementation must use
`tango_reproduction_final` only for fresh execution and preserve the deliberately
chosen original destination for resume. Do not infer the original project from
the old default spelling.

EXP02 reported and grid both use the shared configuration tracker. The generated
notebook forwards `BENCHMARK_STAGE` as `--stage`, and configurations record
`protocol_stage`, so the code already has verified stage information for naming.
However, `experiments/common.py` reuses valid cached predictions via
`_reuse_predictions(...)` followed by `continue` **before** reaching
`tracker.log(...)`. Therefore a fresh Grid output can contain completed reused
configurations without corresponding Grid W&B runs, particularly after Reported
execution populates the cache. Invalid/unavailable and already-terminal records
also do not pass through the normal tracking call. This is a source-level coverage
finding, not proof of why a particular remote historical run is missing.

EXP05 tracking currently runs again after execution/resume and writes its
`tracking.json`; there is no study-ledger deduplication analogous to EXP06 in
`track_results`. This needs explicit receipt preservation and duplicate handling
in the refactor. Neither issue was patched across the identity blocker.

Authentication/fallback already lives in `configure_tracking()` and
`init_wandb_run()`: notebook Secrets/environment lookup after dependency setup,
bounded authentication probe, offline fallback, no Secret access for explicit
offline/disabled or historical review. These behaviors should be preserved.

## Validation performed

The existing, unmodified suites passed:

```text
tests/test_wandb_tracking.py
tests/test_layered_provenance.py
tests/test_notebook_controls.py
50 passed in 6.35s
```

The [JUnit result](../reports/wandb_tracking_refactor_preflight_20261217/baseline_tests_retry.xml)
and fixture outputs are under a new preflight report directory. The first test
invocation encountered 39 fixture setup errors because the new `--basetemp`
parent did not yet exist; 11 tests passed. After the report parent existed, the
same suites passed all 50 tests using a separate new base directory. The first
JUnit result is retained as `baseline_tests.xml`.

These are baseline tracking/provenance/control checks. They do not validate a
completed refactor, scientific equivalence across a refactor, fresh-kernel Run
All, hosted Colab execution, or actual online W&B tracking. No full experiments,
remote test runs, maintenance tests, or scientific fits were run.

## Decision needed to continue

The smallest policy adjustment is to allow the new source revision to receive
its own honest source fingerprints and source-dependent config IDs, while keeping
all identity-generation formulas, scientific inputs and strict resume checks.
Fresh/resume within the new revision would be tested; old checkpoints would remain
usable with their exact original source revision and environment. Historical
review would remain read only, and no old evidence would be migrated or renamed.
This requires an explicit exception to the requested cross-refactor fingerprint
and ID invariance; it is not already authorized by the current task.

If byte-identical IDs across this source refactor remain mandatory, a separately
approved redesign of computation/source identity and legacy compatibility is
needed before implementation. It cannot be silently included as presentation
metadata work. Until that choice is made, naming conventions, eight-notebook
fresh configuration updates, Grid tracking fixes and final execution-readiness
claims remain pending.
