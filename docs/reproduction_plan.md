# EXP01–EXP04 reproduction plan

Audit date: 2026-12-13 (Asia/Saigon). Platform correction: 2026-12-14.
Scientific specifications come from the complete local `paper/TANGO.pdf`
(19 pages) and `clustering-paper.md`. The instructor-approved correction in
`AGENTS.md` overrides the original platform requirement: all experimental
notebooks use Jupyter `.ipynb`, with Google Colab as the hosted platform.
The original experiment design, parameters, seeds, results and W&B remain intact.

## Current repository status

The initial working tree already contained modified `.gitignore`, `README.md`,
`requirements.txt`, and untracked `src/`, `tests/`, `scripts/`, `docs/`,
`notebooks/`, `results/`. Preserve all of this work and previous results.
Core modules implement sparse weighted SNN, density/rank-based dependencies,
one-pass typicality, dependency cutting, contracted widest paths, and normalized
spectral aggregation. Existing validation covers 101 tests, generated synthetic
smoke data, WDBC at k=86, and a Jupyter debug notebook. Those old artifacts are
historical evidence, not EXP01–EXP04 outputs.

`.venv/Scripts/python.exe` is Python 3.11.14. NumPy 2.4.6, SciPy 1.17.1,
scikit-learn 1.9.1, pandas 3.1.2, matplotlib 3.11.2,
wandb 0.31.3, pytest 9.2.0 and psutil 7.2.2 are installed. The uv environment
has no pip module. No dependency installation is necessary for initial work.
Initially `data/` contains extracted paper text, no benchmark data assets.
There are no experiment configs/runners or benchmark baseline integrations.
These statements describe the original audit snapshot. The former notebook
platform is no longer used. Use `requirements-colab.txt` for hosted setup and
the [migration record](notebook_platform_migration.md) for current validation.

## Paper requirements and specifications

| Experiment | Datasets | Methods | Parameters | Reference |
|---|---|---|---|---|
| EXP01 | Four Figure 4 toy datasets, original coordinates preferred | Quick Shift, DPC, TANGO typicality, TANGO final | TANGO k=20,30,70,30 | §5.1, Fig.4 |
| EXP02 reported | All 16 Table 1 datasets | 10 baselines and TANGO | Table 2 reported settings | §5.2, C.1–2 |
| EXP02 grid | Same 16 | Same 11 | Complete C.1 grids; TANGO 2..100 | Fig.5, Table2 |
| EXP03 | wdbc,CongressEW,heartEW,isolet1234,mfeat-zer,MNIST (AE) | DPC-DBFN,QKSPP,CPF,TANGO | k=2..100; beta=.7/.5 fixed | C.5, Fig.9 |
| EXP04 | heartEW,segmentation,semeion,semeionEW,waveform,ionosphereEW,isolet1234,Umist (AE) | TANGO-a,b,c,full | Shared Table2 k (controlled decision) | C.6, Fig.10 |

`PAPER_EXPLICIT`: benchmark min-max preprocessing; true class count for methods
that require it; ARI/NMI/ACC. `IMPLEMENTATION_DECISION`: seed=42, arithmetic NMI,
Hungarian ACC, ARI-primary oracle selection with NMI/ACC from that same setting,
single native thread, scikit-learn spectral affinity=precomputed,
eigen_solver=arpack, assign_labels=kmeans, n_init=20.

## Implementation gaps and evidence labels

Verify and extend the existing math tests, including an independent linear solve
for typicality, max-min oracle for widest paths and normalized spectral checks.
Do not rewrite correct core modules. Build shared standalone runners, atomic
checkpoints, content-based cache/provenance validation, dataset manifests,
baseline availability registry, W&B modes, plots and four Jupyter notebooks.

`UNRESOLVED`: exact TANGO-b mode rule, Figure10 k per variant, Figure4 baseline
search ranges, seeds, tie-breaking, AE training details if features unavailable,
CPF presets and USPEC k interpretation until verified in their own sources.
`IMPLEMENTATION_DECISION`: TANGO-b retains the original strict-density leader
forest and chooses its roots without typicality cuts; mark it approximate.
`PAPER_INFERRED`: this isolates typicality cuts while retaining the other stages.

`UNRESOLVED` paper discrepancies: Definition5 C(intra)=1 versus Algorithm3
contraction when A*rho*rho>1; numeric `C!=1` versus endpoint-based inter-edges;
Table2 DPC-DBFN wdbc=198 and KNN-SC ver2=190 exceed C.1's 100; TANGO banknote
Fig5=96.24/93.17/99.05 and Table2=96.53/93.59/99.13. Keep both references.

## Data and baseline availability

Inspect only repository metadata and data assets of the authors' repository;
never use original TANGO algorithm source for implementation. Verify all shapes,
labels, file SHA256, asset commit/version and min-max representation. EW variants
are distinct datasets. Exact AE features are preferable to invented embeddings.
Keep unavailable datasets/methods as explicit records; do not substitute algorithms
or fill missing experiment cells with paper scores. Original code has not been
read or run. KNN-SC can use the cited scikit-learn implementation. Additional
baseline availability depends on source/license/runtime verification.

## Reproducibility strategy and computational risks

Every run has a unique output directory, scope (smoke/full), environment, config
IDs, semantic code hashes, input hashes, timestamps, statuses, errors and artifact
hashes. Save outputs before marking completed. Resume validates files/hashes and
does not repeat valid completions. Compatible TANGO results may be reused across
EXP02/03/04 only when all computation inputs agree. W&B defaults disabled;
offline and explicitly configured online are supported without storing keys.

Full mode retains all nominal configurations, including k>=n as invalid. A
configuration failure must not discard other results. Do not launch a grid before
reported-parameter discrepancy inspection. Sparse point graphs avoid dense n²;
TANGO-a needs dense n² affinity and spectral workspace and therefore requires a
memory preflight. High-dimensional exact KNN and 1,584 TANGO grid settings may
take substantial time. No approximate-neighbor fallback or silent range reduction.
Unavailable adapters with unresolved nonenumerable grids remain explicit missing
scope and prevent FULL_REPRODUCTION.

## Execution and acceptance

1. Audit/read sources, record this plan, verify core and tests.
2. Retrieve/verify data assets and references; prepare feasible baseline adapters.
3. Execute all four smoke pipelines and checkpoint/resume integration checks.
4. Run EXP01 full assets; inspect Figure4.
5. Run EXP02 Stage A, inspect discrepancies before Stage B.
6. Run feasible full grids with checkpointing; reuse exact matches in EXP03.
7. Run controlled EXP04 and memory checks.
8. Validate provenance, actual counts, generated figures/tables, notebooks and W&B;
   record a Vietnamese report and exact PowerShell continuation commands.

An experiment is complete only after its required scope, relevant tests, verified
data, actual raw predictions/metrics, figures, comparisons, valid provenance and
clean notebook execution. Report FULL_REPRODUCTION, PARTIAL_REPRODUCTION,
APPROXIMATE_REPRODUCTION, SMOKE_TEST_ONLY or NOT_COMPLETED honestly. Keep counts
of completed/failed/invalid/unavailable/pending separate. Missing baselines or
material substitutions prohibit FULL_REPRODUCTION. Do not publish a public
resource, commit, push, reset, or overwrite previous experiments.
