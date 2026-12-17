# EXP07 — Official Implementation Comparison

EXP07 compares Table 2's published TANGO scores, an execution of the authors'
pinned implementation, and the project's independent estimator. It adds
`notebooks/07_official_implementation_comparison.ipynb`, a standalone
`experiments.exp07_official_implementation_comparison` runner, and separate
adapter/data/analysis/orchestration modules. It does not change the scientific
logic, settings or saved results of EXP01–EXP06. The notebook has all 17 requested
sections, from introduction and setup through discrepancy analysis and discussion.

This is a research-assistance working document. Students must review proposed
interpretations and defend the evidence in the report and oral examination.
Smoke observations establish pipeline behavior, not full-scope reproducibility.

## Files and integration

| Path | Change | Purpose and reason |
|---|---|---|
| `src/official_tango_adapter.py` | Created | Call pinned official public APIs in a separate interpreter; preserve original checkout and import isolation |
| `src/exp07_data.py` | Created | Paper references, immutable dataset provenance, ordered fingerprints and prior-result audit |
| `src/exp07_analysis.py` | Created | Three-way differences/agreement/runtime eligibility, diagnostics and original figures |
| `src/exp07_runner.py` | Created | Orchestrate controlled/native protocols, verifiable checkpoints and W&B |
| `experiments/exp07_official_implementation_comparison.py` | Created | Standalone CLI consistent with experiment runner layout |
| `scripts/build_exp07_notebook.py` | Created | Deterministically build the explained 17-section notebook |
| `notebooks/07_official_implementation_comparison.ipynb` | Created | Local/Colab configuration, orchestration, inspection and student discussion prompts |
| `scripts/validate_exp07_notebook.py` | Created | Reuse isolated-kernel validation while keeping execution evidence separate |
| `tests/test_official_tango_adapter.py` | Created | Verify pinned source isolation, input transport, scale conversion and failure handling |
| `tests/test_exp07_analysis.py` | Created | Verify all paper values, dataset identity, deviations, agreement, cohort matching and exports |
| `tests/test_exp07_runner.py` | Created | Verify checkpoints, retries, retained failures, numeric configuration identities and real offline SDK tables |
| `docs/exp07_reproducibility.md` | Created | Protocol/audit/run/resume/output/limitations reference |
| `README.md` | Modified | Add EXP07 experiment index and entry instructions; scope earlier independence claims to the unchanged core |

EXP07-specific tests verify adapter boundaries, data/analysis contracts and runner
checkpoint/failure behavior. Scientific outputs are created under the explicitly
selected `results/exp07/` output, separate from old experiments and source files.

## Protocol and reference audit

The [original PDF](../paper/TANGO.pdf), Table 1 (page 8), Table 2 (page 14),
Section 5.2, Appendix C.1 and the existing reference CSVs were inspected before
implementation. All 16 dataset specifications, 16 TANGO k values and 48 Table 2
TANGO scores were checked. Primary configuration uses the reported k without a
2–100 sweep. Paper scores remain static reference data with `PAPER_EXPLICIT`
provenance. They are not assigned experimental run IDs.

| Dataset | n | d | C | k |
|---|---:|---:|---:|---:|
| wdbc | 569 | 30 | 2 | 86 |
| heartEW | 270 | 13 | 2 | 35 |
| segmentation | 2100 | 19 | 7 | 98 |
| semeion | 1593 | 256 | 10 | 19 |
| semeionEW | 1593 | 256 | 10 | 21 |
| ver2 | 310 | 6 | 3 | 13 |
| synthetic-control | 600 | 60 | 6 | 18 |
| waveform | 5000 | 21 | 3 | 50 |
| CongressEW | 435 | 16 | 2 | 9 |
| mfeat-zer | 2000 | 47 | 10 | 40 |
| ionosphereEW | 351 | 34 | 2 | 15 |
| banknote | 1372 | 4 | 2 | 66 |
| isolet1234 | 6238 | 617 | 26 | 48 |
| Leukemia | 72 | 3571 | 2 | 10 |
| MNIST(AE) | 10000 | 64 | 10 | 33 |
| Umist(AE) | 575 | 64 | 20 | 6 |

Table 2 banknote is ARI 96.53%, NMI 93.59%, ACC 99.13%; Figure 5 is 96.24%,
93.17%, 99.05%. EXP07 retains Table 2 as the primary reference and preserves
the existing [discrepancy record](../references/paper_discrepancies.md). This
choice does not establish which published source is more accurate.

Protocol B, `controlled`, is primary: use the pinned authors' dataset bytes,
featurewise Min-Max normalization in float64, known C, reported k and seed 42.
Both workers receive exactly the same ordered X and y. Fingerprints include
dtype, shape and ordered values; feature and label hashes permit sample-alignment
checks. Both outputs are rescored with `src.metrics.evaluate_clustering`: raw ARI,
arithmetic-mean NMI and Hungarian ACC. Labels are used for evaluation and known C,
not supplied to clustering. Missing/failed records remain exported.

Protocol A, `native`, is optional and official-only. The committed `main.py`
casts features to float32 and leaves normalization commented out. This protocol
therefore uses **raw float32**, distinct from the paper's Section 5.2 Min-Max
policy. It adapts the supplied public API to each selected Table 2 dataset/k/C;
it is not a byte-for-byte execution of the demo's DS1/k20 example. Native results
are useful protocol evidence but do not alone establish reproduction of the
paper's preprocessing. A separate `--protocols controlled native` run retains
both policies without conflating them.

Every metric CSV uses raw units: ARI can be negative; NMI/ACC are in [0,1].
Absolute difference ×100 is a percentage-point difference. Relative deviation
is `abs(reference-observed)/abs(reference)*100`; zero/near-zero reference values
are marked undefined or unstable rather than divided directly. Undefined cells
are not converted to zero in tables or figures. Seed/repeat summaries must be
distinguished from paper best tuned scores; no claim that these aggregation
protocols are identical is warranted.

## Official repository audit

| Item | Verified observation |
|---|---|
| Existing checkout | `D:\TANGO_code`, read-only for EXP07 |
| Upstream | [SWJTU-ML/TANGO_code](https://github.com/SWJTU-ML/TANGO_code) |
| Audited commit | `8ce4d380293b29853f4e4cbb13679e8e1f6722aa` |
| Initial working tree | Modified `TANGO.py` and `main.py`; these are not exact committed source |
| Executed source | Pinned Git object bytes, materialized temporarily outside the original checkout |
| Public final API | `TANGO.tango(data, cluster_num, k)` → one integer label per sample |
| Public intermediates | `compute_similarity(data,k)`; `compute_threshold_matrix(data,k)` returns threshold affinity, leader points and core-index mapping |
| Evaluation | `evaluation.compute_score(predicted_labels, true_labels)` returns percentages; EXP07 converts once and independently rescales with common metrics |
| Dataset storage | 16 text assets under `Datasets/Real-world`, features followed by label column |
| Author environment | Python 3.11; NumPy 1.26.1, sklearn 1.3.2, Matplotlib 3.8.0, SciPy 1.13.1 |
| Actual experiment environment | Recorded in each `environment.json`; project/Colab numerical pins retained |
| Parallelism | Committed `compute_similarity` uses `Pool(cpu_count()-1)`, unchanged |
| Spectral | `SpectralClustering(n_clusters=C, affinity='precomputed')`; other arguments are installed-library defaults |
| Randomness | No native seed parameter; adapter seeds Python/NumPy global state before the public call |

The local dirty demo adds Min-Max normalization and changes the example; the
dirty algorithm changes process count. EXP07 records those changes but never
executes them as though they were the audited commit. The adapter reads committed
code through Git without checking out/resetting/editing the supplied repository.
It uses separate subprocesses and `-B`/`PYTHONDONTWRITEBYTECODE` to avoid module
collisions and bytecode writes. Source/data audits before and after execution
must agree. Per-command `git -c safe.directory=...` handles local ownership
without changing global Git configuration.

The official algorithm is neither copied into our estimator nor imported by its
production path. Temporary execution snapshots remain run infrastructure, not a
vendored repository. Our independent core is preserved; potential differences
are findings for investigation, not authorization to alter the algorithm.

Our spectral stage explicitly uses ARPACK, K-means labels, n_init=20 and the
requested seed. The official stage relies on sklearn defaults, including
`random_state=None`; its global NumPy RNG receives the requested outer seed.
This is partial control, not proof of determinism across multiprocessing start
methods, ties, OS, BLAS or numerical-library versions. The older author pins
are not installed into the project environment. Results from the present stack
cannot be described as an exact recreation of the authors' software environment.

## Dataset and result reuse audit

All 16 official real-world assets are present in this local checkout. The local
project dataset files and the official assets have identical file hashes,
including sample/feature order and both 64-dimensional AE matrices. Run-time
validation repeats the relevant checks and records shapes, classes, finite/missing
values, duplicates, normalization, labels, data hashes and availability reasons.
Unavailable files are retained in `dataset_validation.csv`, never silently dropped.

AE asset provenance identifies exact supplied matrices. The authors do not supply
the training recipe, weights or seed needed to independently regenerate those
embeddings. Equal supplied matrices do not establish reproducibility of the AE
training process. Different embeddings in a later run would require separate
provenance before interpreting a score gap as an implementation issue.

The existing EXP02 reported run has 16 completed TANGO configurations at seed 42
with prediction `.npy` files. Nevertheless, recorded producer bytes differ from
the current `model.py`, `dependency.py`, `typicality.py` and `path_similarity.py`.
No reviewed logic-equivalence proof is present. The safe EXP07 policy is to
produce fresh current-core predictions, with the audit explaining why historic
records are not accepted merely by dataset name or matching k. Previous outputs
and tracking directories remain untouched. Prior runtimes are not reused for a
direct comparison on a different hardware/protocol.

EXP07 resume reuses only compatible verified EXP07 predictions. Configuration
identity binds data fingerprints, source identities/version, protocol, k/C/seed,
repeat and relevant settings. Completion requires intact prediction artifacts
and their recorded hashes, not just an existing CSV or checkpoint. Incomplete
and invalid checkpoints rerun independently while valid results remain retained.
`result_provenance.csv` distinguishes `fresh_run`, `reused`, `failed` and
`unavailable`; the execution manifest records resumed configurations separately.

## Local commands

Use Python 3.11 from the existing project environment. Do not install or downgrade
global dependencies. Select a new output for the first execution:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --output results/exp07/my_smoke --official-repo D:\TANGO_code --wandb offline
```

Smoke defaults to wdbc/heartEW, seed 42, controlled protocol, one repeat and one
native numerical thread per process. A smaller explicit selection is supported:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --datasets Leukemia --output results/exp07/my_leukemia --official-repo D:\TANGO_code --wandb offline
```

Full readiness means configuration is available, not that 16 datasets have already
been executed. Run full only after reviewing resources and smoke outcomes:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode full --output results/exp07/my_full --official-repo D:\TANGO_code --wandb offline
```

Resume the same output with its original scientific settings and sources. Retain
mode, datasets, seed schedule, protocols, repeats, thread policy and thresholds.
Compatible resume requires the same computation source and Python/numerical
package identity. A new host may continue compatible configurations; saved
runtimes retain their original environment and are never paired across hardware:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --output results/exp07/my_smoke --official-repo D:\TANGO_code --wandb offline --resume
```

Optional native protocol and explicit repeat/seed settings use a new output:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --protocols controlled native --seeds 42 123 2025 --repeats 3 --threads 1 --timeout 600 --metric-threshold 0.05 --agreement-threshold 0.95 --output results/exp07/my_protocol_check --official-repo D:\TANGO_code --wandb offline
```

Use `--help` to inspect the implemented CLI. All Table 2 k/C values remain frozen.
This command does not conduct a k sweep. Diagnostic thresholds are explicit
EXP07 heuristics, not a standard defined by the paper or instructor.

## Google Colab and notebook execution

Open/upload [the notebook](../notebooks/07_official_implementation_comparison.ipynb)
in a CPU Colab runtime. In the first code cell:

1. Set `SOURCE_REF` to a real published SHA40 that contains these EXP07 modules
   and notebook; keep the repository URL or supply the actual published source.
2. Keep `WORKFLOW="fresh"`, `RUN_SCOPE="smoke"` and choose a new `RUN_LABEL`.
3. Set `USE_DRIVE=True` to use `/content/drive/MyDrive/TANGO/colab_runs`, or choose
   an explicit persistent `OUTPUT_ROOT`. `/content/tango_runs` is temporary.
4. Keep `OFFICIAL_REPO=""` for the external pinned `/content/TANGO_code_exp07`
   clone. Local Windows paths are not used on Colab.
5. Set W&B project/entity as appropriate. For automatic online tracking, add
   `WANDB_API_KEY` to Colab Secrets and enable Notebook access; do not put the key
   in a cell. `WANDB_MODE="auto"` falls back offline without authentication/network.
6. Run All. Setup uses `requirements-colab.txt`; if loaded and installed versions
   differ, choose Restart session then Run all. The original older official pins
   are never installed into the shared project kernel.

For full execution choose `RUN_SCOPE="full"`, a fresh label and optionally an
explicit seed/repeat schedule. Keep `DATASETS=[]` for all 16. For resume keep the
same source, output label/root, scope and all scientific controls, then change
only `WORKFLOW="resume"`. Moving between hosts still requires compatible
source/Python/numerical packages and complete prediction artifacts; copying
an output directory alone is insufficient. Runtime pairing requires the same
recorded measurement environment regardless of scientific resume compatibility.

The notebook uses the standalone runner once; later sections inspect artifacts,
so Run All does not accidentally fit twice. Section 6 explains validation,
Section 8 performs preparation/execution, Sections 9–16 display actual tables,
figures, diagnostics and metadata. Section 17 supplies evidence-based discussion
prompts rather than attributing an AI-written conclusion to the student.
When a runner records individual failures and completes exports, notebook review
continues to display those failures. This is not successful scientific completion;
the validator checks the manifest status separately from kernel execution.

No public notebook or W&B URL is invented. Hosted Colab execution remains a
separate verification step after the EXP07 source is actually published. Local
fresh-kernel execution, static portability and source-opening URLs are not
substitutes for a shared executed Colab notebook.

## Outputs, figures and tracking

Each selected output contains these machine-readable exports:

| Output | Purpose |
|---|---|
| `paper_results.csv` | Static verified Table 2 references |
| `official_results.csv`, `our_results.csv` | Per-configuration measured scores/status/provenance |
| `comparison_results.csv`, `relative_deviation.csv` | Three-way scores, absolute and relative differences |
| `clustering_agreement.csv` | Prediction-partition ARI/NMI after ordered data matching |
| `runtime_comparison.csv` | Runtime summaries, ratios and speedup eligibility |
| `dataset_validation.csv` | Data availability, specs, fingerprints and provenance checks |
| `result_provenance.csv` | Fresh/reused/failed/unavailable origins |
| `diagnostic_summary.csv` | Heuristic flags and epistemic classification |
| `experiment_config.json`, `environment.json` | Frozen settings and actual numerical/hardware context |
| `execution_manifest.json` | Execution state, source audit and artifact identities |
| `checkpoints/`, `predictions/` | Independent verifiable configuration artifacts |
| `diagnostics/`, `figures/` | Supporting evidence and PNG/PDF exports |

Plot names are `performance_{protocol}_{ARI,NMI,ACC}`,
`relative_deviation_{protocol}_{paper_vs_official,paper_vs_ours,official_vs_ours}`,
`clustering_agreement_{protocol}` and `runtime_comparison_{protocol}`, each in
PNG/PDF. PNGs are high resolution and PDFs are vector exports. Missing or
ineligible pairs retain their status; ARI axes allow negative scores.

W&B uses the configured project (notebook default `tango_reproduction_final`)
with EXP07 scope/group/tags. It logs configuration/source/data identities, common
metrics, runtime/status/provenance, relative deviations and agreement, plus tables
and figure artifacts. Missing credentials select offline; no hard-coded keys,
invented run IDs or URLs are used. Actual tracking receipts and `.wandb` binaries
identify the recorded directories. Preserve them before a Colab VM terminates.

To sync an offline run later, use the actual directory printed by W&B/the
tracking receipt and authenticate in your own environment:

```powershell
$receipt = Get-Content -Raw results/exp07/my_smoke/tracking.json | ConvertFrom-Json
$latestOffline = $receipt.runs | Where-Object mode -eq offline | Select-Object -Last 1
$offlineDirectory = Split-Path -Parent $latestOffline.directory
.\.venv\Scripts\wandb.exe sync $offlineDirectory
```

The command resolves the actual SDK-created directory from the run's receipt.
Sync is a user action; EXP07 does not automatically resend previous experiments.
An online URL returned by the SDK does not by itself prove public visibility.

## Interpretation and runtime limits

RQ1 asks how closely official measurements approach the published scores under
the stated protocol, data and environment. RQ2 uses direct partition agreement
on identical controlled matrices. RQ3 distinguishes observations, tested
explanations, hypotheses and unresolved differences. RQ4 permits a ratio only
when measurement conditions match. None makes the official implementation an
absolute correctness oracle or assumes TANGO superiority.

`perf_counter` measures full clustering calls, excluding subprocess launch/imports,
download/setup, common preprocessing, evaluation, artifact I/O and tracking.
The official algorithm's internal Pool policy remains unchanged. Native numerical
threads per process are limited, but that does not make its total CPU allocation
equal to our serial algorithm. Such runs must be marked ineligible for a strong
controlled-speedup claim; report measured runtimes and the resource asymmetry.
Repeated measurements yield median/spread, and extra seeds yield mean/std where
appropriate. Previously stored runtimes from other hardware are not paired.

Threshold flags guide inspection, not causal attribution. Inspect data/version,
sample/feature order, normalization, AE provenance, hyperparameters, RNG/library
versions and precision first. Public intermediate outputs can support targeted
similarity/density/leader/mode/path/spectral checks; no author internals are copied
to manufacture diagnostics. A discrepancy may have multiple explanations. Our
core is not modified within EXP07 to make scores match.

Full-run memory/runtime cannot be inferred reliably by scaling a tiny smoke fit.
The official Pool may copy data and allocate sparse intermediates per worker,
particularly costly for high-dimensional isolet1234/Leukemia and large MNIST(AE).
Review actual recorded profiling and available RAM before the full campaign.
Timeouts/failures are reportable outcomes, not grounds for silent exclusion.

## Validation record and remaining work

The implementation provides syntax/notebook-schema checks, adapter integration,
paper/data/scales/deviation/agreement tests, checkpoint/resume and failure-path
checks, followed by local end-to-end smoke and fresh-kernel notebook validation.
Actual outcomes and artifact paths are recorded in the final delivery report;
this list of validation levels is not itself a passing execution claim.

Google Colab execution, full 16-dataset execution, public W&B visibility and
independent regeneration of the AE embeddings are not established by local
validation. The official uncommitted changes remain preserved, author dependency
versions differ from the current project stack, and cross-platform bitwise
determinism is not guaranteed. The full experiment and student-reviewed causal
discrepancy analysis remain separate from implementation-readiness evidence.

To rebuild the source notebook without fitting:

```powershell
.\.venv\Scripts\python.exe -B -m scripts.build_exp07_notebook
```

Local notebook execution can set `TANGO_EXP07_NOTEBOOK_CONFIG` to a JSON mapping
of the first cell's controls, with a new `OUTPUT_ROOT`/`RUN_LABEL`. Validation
must execute a copy in a fresh kernel and save logs/outputs separately from the
source notebook and historical experiment artifacts.

## Verified local evidence — 17 December 2026

The final frozen implementation was executed in a fresh local Jupyter kernel
using the notebook's smoke workflow: wdbc/heartEW, controlled Min-Max float64,
seed 42, one repeat, one numerical thread per process. All four configurations
completed. This establishes local execution, not hosted Google Colab execution.

| Dataset | Source | ARI | NMI | ACC |
|---|---|---:|---:|---:|
| wdbc | Paper Table 2 | 0.850100 | 0.773500 | 0.961300 |
| wdbc | Official | 0.850116 | 0.773461 | 0.961336 |
| wdbc | Ours | 0.850116 | 0.773461 | 0.961336 |
| heartEW | Paper Table 2 | 0.394000 | 0.307000 | 0.814800 |
| heartEW | Official | 0.393966 | 0.307043 | 0.814815 |
| heartEW | Ours | 0.357221 | 0.281683 | 0.800000 |

For these two configurations, official scores match Table 2 after rounding to
the paper's displayed precision. This observation does not establish reproduction
of the remaining datasets or the authors' original seed/selection environment.
WDBC partitions are identical (agreement ARI=NMI=1). HeartEW agreement is
ARI=0.884212 and NMI=0.830279: the partitions differ, despite reasonably close
external metrics. These are confirmed observations; their cause is unresolved.

Final measured official/ours wall times were 6.849/1.772 seconds for WDBC and
6.440/0.270 seconds for heartEW. They are individual validation measurements,
without repeated timing estimates. The original official code used 15 worker
processes on this 16-logical-CPU host; ours used one process. The exported runtime
ratio remains undefined and speedup eligibility is false. These timings do not
support an equal-resource speedup conclusion.

The following source differences are confirmed observations from the pinned
official source and unchanged independent modules. None has been isolated as
the cause of the observed heartEW gap:

| Component | Official pinned source | Independent primary configuration |
|---|---|---|
| KNN membership | Explicit-query k-neighbor call does not filter self; duplicate ties can affect which samples appear | Explicitly removes self and selects k other neighbors with deterministic tie ordering |
| Similarity | Global maximum normalization; positive diagonal near 1 | Unnormalized similarity with zero diagonal |
| Mode affinity | Positive diagonal and a small positive addition to every affinity entry | Zero diagonal; disconnected affinities preserved and reported |
| Spectral initialization | Unspecified `n_init`; executed sklearn default is 10 | Explicit `n_init=20` |
| Randomness | No seed parameter; EXP07 seeds process-global NumPy/Python | Explicit estimator `random_state=seed` |

Source locations: official `TANGO.py` at the audited commit, lines 50–54,
72–73 and 276–287; independent `src/similarity.py`, `src/path_similarity.py`
and `src/model.py`. These differences are investigation candidates. No algorithm
was changed to make metrics agree, and no causal explanation is asserted.

Additional actual API/CLI smoke evidence on Leukemia completed controlled
official/ours and native official runs. All yielded ARI=0.837186,
NMI=0.739931, ACC=0.958333. The native Ours row is explicitly unavailable by
protocol design. This one dataset does not establish that raw float32 and
normalized float64 are generally interchangeable.

| Validation | Actual outcome / evidence |
|---|---|
| Original paper extraction | Fresh `pdftotext -layout` comparison verified 48 Table 2 metric cells and 16 k values; `results/exp07_validation/paper_table2_validation.json` |
| Dataset audit | All 16 available; raw bytes, normalized matrices and ordered fingerprints match; `results/exp07_validation/all_dataset_validation.csv` |
| Historical reuse | All 16 EXP02 prediction artifacts exist; four core source files differ, so none reused; `results/exp07_validation/all_reuse_audit.csv` |
| EXP07 final tests | 35 passed; `results/exp07_validation/exp07_final.xml` |
| Project regression | 727 passed, 1 skipped; bundle-dependent `test_exp06_historical_provenance.py` excluded as in README; `results/exp07_validation/regression_final.xml` |
| Final local fresh-kernel Run All | Passed; `results/exp07/release_validation_20261217/validation.json` |
| Executed notebook and HTML | Saved separately under `results/exp07/release_validation_20261217/` |
| Real resume | Four configurations resumed, zero fits, original predictions retained; final manifest under the run output below |
| W&B offline | One genuine SDK run and receipt; resume produced no duplicate; zero final tracking errors |
| Independent rescoring/integrity | Four predictions rescored; 28 derived artifact hashes verified; `results/exp07_validation/final_verification.json` |
| Preservation | All 50 preexisting scientific source/config/reference/notebook hashes checked unchanged; original official non-Git bytes, HEAD and dirty status unchanged |
| Native smoke | Three completed and one intentional unavailable row; `results/exp07/native_smoke_20261217/` |
| Hosted / full campaign | Google Colab, full 16-dataset algorithm execution, author dependency environment and public W&B visibility remain unverified |

Final main smoke exports, eight PNG/PDF figure pairs, predictions, checkpoints,
diagnostics and offline tracking live in:

```text
results/exp07/release_validation_20261217/runs/exp07_smoke/
```

The fresh-kernel manifest printed in the executed notebook was archived as
`execution_manifest_at_runall.json`; its byte hash matches the original
validation receipt. The live manifest subsequently records the real resume.
The final verification report records both hashes, so these two evidence states
are not confused.

Earlier validation attempts are retained. In particular,
`results/exp07/smoke_validation_01/` has four completed scientific records but
an interrupted W&B export: missing numeric cells were initially represented as
strings, which the typed SDK table rejected. The current implementation preserves
JSON nulls, isolates tracking paths, and has a real SDK regression for this case.
Initial notebook control-tag regression failures were also corrected. These
validation faults and their earlier logs were not removed or converted into
successful execution claims. Do not sync fixture or interrupted diagnostic runs
as the final experiment.

The test suite covers missing/corrupt/NaN checkpoints, mandatory artifact inventory,
failed/pending configurations, retained failure history, changed source/settings,
cross-host scientific resume with original timing provenance, worker-observed
input hashes, equivalent numeric CLI settings, permutation-invariant agreement,
near-zero references, unequal successful seed cohorts, and offline SDK table
typing/deduplication. No failing final EXP07 test remains.

To repeat the final local notebook validation with a new evidence directory:

```powershell
.\.venv\Scripts\python.exe -B -m scripts.validate_exp07_notebook --output results/exp07/my_notebook_validation --official-repo D:\TANGO_code --wandb offline
```

No full campaign, online sync, Git commit or push was performed. Full execution
requires deliberate scope/storage selection; Colab additionally requires a real
published source SHA containing EXP07. The source remains uncommitted for review.

Use the dedicated wrapper for fresh-kernel local smoke evidence in a new workspace
directory. It reuses the existing shared executor and stores the executed `.ipynb`,
HTML, execution log, structure report and `validation.json` without modifying the
source notebook. The validation returns failure if the scientific manifest does
not complete, even when the kernel was able to display retained failure records.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.validate_exp07_notebook --output results/exp07/my_notebook_validation --datasets Leukemia --official-repo D:\TANGO_code --wandb offline
```

Omit `--datasets Leukemia` for default wdbc/heartEW smoke. `--structure-only`
checks schema, syntax and the 17 sections without starting a kernel or experiment.
