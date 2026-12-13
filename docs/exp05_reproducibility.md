# EXP05 reproduction and implementation record

EXP05A changes only dependency weights. EXP05B changes only endpoint density
weighting on existing inter-sub-cluster edges. Both retain Typicality-aware
Mode-seeking and spectral aggregation, unlike the three Appendix C.6 removals.
All new algorithm code was derived from the local paper and existing independent
implementation. No author source was downloaded or copied in this task.

## Mathematical decisions

Definition 1, Equations (3)–(6), the ascending propagation in Algorithm 2 and its
`T_source >= T_leader` cut are unchanged. Rank is one-based among all positive
neighbors sorted by decreasing A, with point-index ties. Global R_max excludes
roots. Raw SNN A is an unnormalized sum and can exceed one. Density uses top-k
similarities divided by the maximum top-k sum. All-zero distance or density
denominators remain explicitly undefined; partial duplicates are accepted.

Custom dependency weights use the identical initial leader forest:

| Strategy | Weight on i → leader(i) |
| --- | --- |
| Rank | exp(-(rank(i)/R_max)^2), original Equation (6) |
| Similarity | A[i,leader(i)] / max(A), global rather than per-point normalization |
| Uniform-Matched | Mean of Rank weights over the initial edge set, separately for each data/k |
| Uniform | 1, the no-attenuation extreme control |
| Similarity-Scale-Matched | Monotone min/max mapping of initial edge A to the observed Rank weight range |

The scale-matched control uses mean Rank weight when all edge similarities tie.
Roots have zero weight and an empty forest returns zero weights. These controls
never read labels. Unit weights are explicitly enabled for Similarity/Uniform;
the original lower-level rank API retains strict (0,1) validation by default.
Uniform gives T_leader > T_source on every strict-density edge in exact arithmetic,
so it cannot cut any original edge. The finite DAG still has a unique solution;
Appendix B's B<1 distributional tail assumptions do not transfer to Uniform.

The original estimator defaults to raw contracted aggregation, preserving its
documented interpretation of Algorithm 3/Appendix A.2. Literal Definition 5
mode-to-mode paths with intra C=1 can differ when raw inter C>1. EXP05 explicitly
uses a normalized experimental formulation, `s=max(1,max(A))`, common to both
arms, without modifying the upstream A:

* Internal positive-A edges retain C=1, providing connected sub-cluster trees.
* Density inter edges have C=A/s × rho_i × rho_j.
* NoDensity inter edges have C=A/s.
* Existing edge support and unequal sub-cluster membership identify inter edges;
  an edge of weight exactly one is retained. Absent A edges are never invented.
* Maximum parallel edge contraction and descending Kruskal compute max-min
  connectivity. W is PBSim with zero diagonal; disconnected pairs are zero.

Now cross C<=1, making contraction equal to literal point-graph max-min paths.
For a fixed partition, normalized contracted PBSim equals raw PBSim/s. Tests
verify affinity scaling and Normalized Cut invariance; raw default snapshots
remain unchanged. This policy is documented, rather than silently correcting the
existing baseline. See [full audit](exp05_paper_audit.md) for the ambiguity and
the 13-stage source map.

For q=K, aggregation is the identity partition. For q<K, the run is
`insufficient_subclusters`: q, K, sub-clusters, Typicality and PBSim are saved,
but no final labels or ARI/NMI/ACC are created. There is no k/K change or fallback.

## Frozen design and inference

`configs/exp05_core.json` was fixed before final seeds were evaluated:

* 200 core samples per class; K=2, k=20, spectral seed42, bootstrap seed90210.
* Dataset seeds100–109; development/smoke seeds7–8 are separate.
* A: Gaussian ratios1,2,4,8,16,32; surrounding ratios8,32,64; all five weights.
  This is450 configurations including the custom range-matched sensitivity.
* B: nuisance bridge ratios0,.01,.025,.05,.1,.2; legitimate corridor ratios.05,.1;
  Density and NoDensity. This is160 configurations; total Core610.

Synthetic geometry is not normalized. Gaussian sigma_low=sqrt(r)*sigma_high in
2D; centroid distance/(sigma_high+sigma_low) is held constant and population
nearest-centroid error is recorded. Unequal covariance still changes classwise
overlap. Surrounding is inspired by C.7.2, not an exact Figure12 reproduction;
its stated ratio is Gaussian peak/uniform-annulus density. None of these ratios
is identical to the realized TANGO density ratio.

Bridge and background counts use n_nuisance/n_core; generated counts are rounded
and both requested and realized ratios are recorded. Core RNG streams are fixed
as nuisance levels vary. Unlabeled bridge/noise samples participate in every
clustering stage, but are masked only for evaluation. Legitimate corridors have
class labels and remain scored. K is a design input, never inferred from a mask.
The bridge density and its inter-sub-cluster support are measured rather than
assumed. No per-variant tuning or seed selection is performed.

ARI is primary; arithmetic NMI and Hungarian ACC are secondary. False merging
is FP/(FP+TN) and false splitting FN/(TP+FN), on unordered evaluated point pairs,
computed from contingency counts. Purity/majority-assignment ACC_upper is an
indivisible-subcluster ceiling, not Hungarian ACC. Undefined denominators are
JSON null/CSV blank. Pure and majority-labeled PBSim comparisons report coverage.
Representative spanning forests have deterministic tie-breaking; no unique
optimal path is claimed. Density weighting acts directly on inter-edge endpoints,
not every sparse intermediate point, and cannot split an already mixed sub-cluster.

Statistics match dataset and algorithm seeds, average algorithm repeats within
each realization, then bootstrap independent dataset means/differences (2000
draws, 95% percentile intervals). Paired two-sided sign permutation is exact for
at most15 replicates; larger designs use10000 draws. Cohen dz is undefined when
paired SD is zero. Holm covers all settings/comparisons/three metrics separately
within A and B. With10 replicates, the smallest two-sided exact p is.001953;
Core A's108-test family cannot attain Holm p<.05. Intervals and effect sizes
therefore matter; no post-hoc shrinking of the test family is allowed. Failure
counts and paired coverage accompany every conditional-success comparison.

`configs/exp05_extended.json` fixes an additional1000 configurations: dataset
seeds110–119, k10/20/30/50, A Gaussian/surrounding/moons and B four background
noise ratios plus legitimate corridors. Real-world external validation, further
geometries and larger datasets remain separate optional work unless explicitly
reported as executed in [findings](exp05_findings.md).

## Install and run in PowerShell

Run from `D:\TANGO_Project`. Existing `.venv` dependencies are already installed.
For a new environment, the repository's original full snapshot or this portable
subset may be used; only the subset avoids Windows-only notebook dependencies:

```powershell
uv venv --python 3.11.14 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements-exp05.txt
.\.venv\Scripts\python.exe -m pytest -q
```

Configure W&B directories inside the workspace before offline execution:

```powershell
$exp05Root = Join-Path (Get-Location).Path 'results\exp05_custom_ablation\wandb_local'
$env:WANDB_DATA_DIR = Join-Path $exp05Root 'data'
$env:WANDB_CACHE_DIR = Join-Path $exp05Root 'cache'
$env:WANDB_CONFIG_DIR = Join-Path $exp05Root 'config'
```

The Windows launcher retries transient WinError5/32 on atomic `os.replace` only,
with a bounded wait. This addresses reader/scanner sharing conflicts; it does
not rerun numerical operations or change source/config identity. On other
platforms use `-m experiments.exp05_ablation` with the same arguments.

Existing result directories are preserved. Resume requires the same recorded
source/package/config identity; choose a new output after a source change.

```powershell
# Smoke (development evidence only); use a fresh name if this directory exists.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode smoke --output results/exp05_custom_ablation/my_smoke --wandb offline

# Entire predeclared Core: both studies.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode core --output results/exp05_custom_ablation/my_core --wandb offline

# Independent study execution: different output directories for each scope.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --study A --mode core --output results/exp05_custom_ablation/my_core_a --wandb offline
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --study B --mode core --output results/exp05_custom_ablation/my_core_b --wandb offline

# Optional Extended, only after validating Core.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode extended --output results/exp05_custom_ablation/my_extended --wandb offline

# Resume a run created by the current checkout; valid raw artifacts are reused.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode resume --output results/exp05_custom_ablation/my_core --wandb disabled
```

`--max-configurations` and `--time-budget-seconds` leave remaining specifications
pending and permit later resume. Resume restores the saved study selection and
config, rejects source/package or config changes, and rejects edited finalized
checkpoint JSON. Corrupt numerical assets are recomputed rather than trusted.
The finalized artifact inventory is invalidated before repair writes and rebuilt
after generation, so an interrupted repair can resume. Locks use PID plus process
creation time. Run directories require a single writer. A process interruption
does not become a failed clustering observation; its last valid checkpoints are reused.

Regenerate tables/plots without fitting, and independently verify a run created
by the current checkout. Replace `my_core` with that run's actual directory:

```powershell
.\.venv\Scripts\python.exe -m src.ablation_artifacts --output results/exp05_custom_ablation/my_core
.\.venv\Scripts\python.exe -m scripts.plot_exp05_supplement --output results/exp05_custom_ablation/my_core
.\.venv\Scripts\python.exe -m scripts.verify_exp05_outputs --output results/exp05_custom_ablation/my_core --report results/exp05_custom_ablation/verification/my_core.json
.\.venv\Scripts\python.exe -m scripts.snapshot_exp05_baseline --compare
# Review the delivered historical Core through the notebook's verified source selection.
.\.venv\Scripts\python.exe -m scripts.validate_exp05_notebooks --run-dir results/exp05_custom_ablation/core --output results/exp05_custom_ablation/jupyter_notebook_validation
.\.venv\Scripts\python.exe -m jupyterlab notebooks/05a_dependency_weighting.ipynb
.\.venv\Scripts\python.exe -m jupyterlab notebooks/05b_density_weighting.ipynb
```

The two notebooks load verified Core by default. `TANGO_EXP05_OUTPUT` selects
another scope. Missing/invalid artifacts show pending; data are withheld when
hash/source checks fail. `TANGO_EXP05_EXECUTE_SMOKE=1` enables their separate
lightweight execution mode. Default Run All never launches a full benchmark.
The validator checks the Jupyter notebook schema and executes all cells in a
fresh kernel, saving executed `.ipynb` files and logs. These are local execution
evidence; hosted execution must be verified separately. Superseded exports from
the former platform have been removed. Equivalence records and the notebook
source archive remain in the [migration record](notebook_platform_migration.md).

### Exact historical source for artifact review

Removing the obsolete platform-version field from `src/experiment_store.py`
changes its byte-exact source fingerprint even though numerical formulas and
scientific settings are unchanged. The exact pre-cleanup source was verified
against the delivered Core manifest and preserved at
`results/source_snapshots/87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572/`.

The EXP05 bootstrap uses `scripts/preserve_result_source.py` to select a matching
snapshot **for artifact review only**. It verifies all original source hashes,
config hashes and numerical package versions, prints the actual review root,
then imports the unchanged historical `load_bundle`. The loader retains its
strict manifest, source, config and output checks. No metric/manifest is
rewritten and no hash comparison is relaxed. Missing snapshots leave the normal
source mismatch visible; modified snapshots fail explicitly.

Restart the kernel before switching review roots. A smoke/full execution request
always runs the cleaned current checkout through a subprocess, with a new output
directory after source changes. The historical snapshot is not used to create a
new run. Its old optional package-version field is retained solely to preserve
source bytes; an absent obsolete package is accepted by metadata collection.
The cleaned `requirements-colab.txt` supports both review and new execution.
The existing frozen EXP01–EXP04 source/support tree and continuation supervisor
remain unchanged. See the [cleanup record](platform_cleanup.md).

## Results and tracking

`results/exp05_custom_ablation/{smoke_verified,core,extended}` contain:

* `manifest.json`: frozen protocol, source/package/config hashes, environment,
  planned count, complete status counts and artifact inventory.
* `configurations/*.json`: atomic records, errors, timings, metrics and diagnostics.
* `arrays/*.npz`: X, labels, masks, roles, sparse A buffers, all upstream vectors,
  modes/sub-clusters, contracted edges, PBSim and final labels only if feasible.
* `EXP05A/` and `EXP05B/`: raw/summary/mechanism/statistical/failure CSVs,
  generated `report.md`, and original PNG/PDF figures.
* `tracking.json`, `tracking_complete.json` and `wandb/offline-run-*`: actual offline tracking metadata.

`runtime_seconds` is observed incremental work with cache reuse. The separately
saved `stage_timings`/`pipeline_runtime_seconds` include shared-stage costs for
interpretability; they are not independent runtime benchmarks. Concurrent
verification can change available memory/timing. No runtime superiority is claimed.

Source fingerprints include numerical `src` and runner modules plus numerical
package versions. The Windows I/O launcher, documentation and notebook/export
scripts are separate non-numerical assets. Old development smoke directories
retain their original fingerprints; only `smoke_verified` is final-source smoke.
`results/` is ignored by the preexisting `.gitignore`; preserve or explicitly
package generated artifacts for hand-in. No prior EXP01–EXP04 output was replaced.

The existing tracking convention is project `tango-reproduction`; no verified
account/entity was configured. Delivered W&B data are offline and **not synced**.
Each study/scope run has a table containing every configuration (including
failures), scalar history, protocol/environment, and generated figures. A history
step is a configuration, not an independent dataset replicate. Online upload
requires selecting the actual project/entity and authentication; do not commit keys.
The comprehensive verified export adds row-level generation parameters, all
scalar diagnostics, CSV artifacts and the supplemental figures. To reproduce it
after generating all local figures (with W&B workspace directories configured):

```powershell
.\.venv\Scripts\python.exe -m scripts.log_exp05_wandb --output results/exp05_custom_ablation/my_core --mode offline
.\.venv\Scripts\python.exe -m scripts.log_exp05_wandb --output results/exp05_custom_ablation/my_extended --mode offline
```

This creates additional real offline runs and records their IDs/directories in
`tracking_complete.json` and the manifest; it never refits the algorithm. Use the
latest complete export paths listed in [delivery record](exp05_delivery.md) when
syncing. Offline export does not authenticate or publish a dashboard.
The concrete offline paths for syncing are listed in `tracking.json` and the
delivery report, rather than invented dashboard links. Example using an existing
verified path from final smoke:

```powershell
.\.venv\Scripts\python.exe -m wandb sync --project YOUR_PROJECT --entity YOUR_ENTITY results/exp05_custom_ablation/smoke_verified/wandb/offline-run-20261213_101842-36lrdrmj
```

## Google Colab setup

The instructor approved Jupyter Notebook + Google Colab because the former platform's waitlist
cannot meet the deadline. This decision supersedes the original rubric's
platform requirement. Open either EXP05 `.ipynb` notebook in Colab and make the
full checkout available in the runtime, including `src/`, `experiments/`,
`scripts/`, configs and results to inspect. Set `TANGO_PROJECT_ROOT` to that
checkout or switch cwd to its root before Run All. Install the portable
`requirements-colab.txt`; do not install the Windows-only requirements snapshot.
Restart the runtime after setup if needed, then select Run All.

Artifact-review mode preserves existing Core/Extended results, verifies their
identity and reports missing/invalid data honestly. The optional smoke mode
runs into its separate output scope and retains fixed seeds and W&B support.
Changing numerical package versions can invalidate old run provenance; retain
the old outputs and create a fresh run rather than relabel them as compatible.

No public Colab URL or hosted execution has been verified. Record only an actual
sharing link after execution in Colab; local validation is separate evidence.
