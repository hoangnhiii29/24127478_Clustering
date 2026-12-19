# Experimental results and interpretation limits

Snapshot dated 15 December 2026 (Asia/Saigon). The counts describe the historical
artifacts available at that date. Repository organization preserved the original
algorithm, configurations, seeds, metrics, manifests, producer identities, and
W&B records. See the [current submission README](../README.md) for later Colab,
W&B, and report evidence.

## Scope and saved results

| Study / scope | Saved records | Interpretation |
|---|---|---|
| EXP01 full | 536 completed | Approximate Figure 4 reconstruction on four retrieved synthetic datasets |
| EXP02 reported | 32 completed, 144 unavailable | Target coverage of 16 datasets × 11 methods. Only TANGO and KNN-SC have executable adapters |
| EXP02 grid | 2,919 completed, 190 failed, 58 invalid, 145 unavailable | 3,312 records. Failed `q<K` outcomes are retained. Unavailability includes missing methods and one resource-limited case |
| EXP03 full | 586 completed, 7 failed, 19 unavailable | 612 records covering TANGO sensitivity. Three comparison methods were unavailable |
| EXP04 full | 32 completed | Eight datasets × four variants in a controlled reconstruction of Appendix C.6 |
| EXP05 Core | 610 completed | 450 dependency-weighting + 160 density-weighting configurations |
| EXP05 Extended | 998 completed, 2 insufficient_subclusters | Multi-k and noise sensitivity using a seed cohort separate from Core |
| EXP06 full | 448 completed, 26 invalid | 434 search and 40 repeat records on Wine and full Optdigits |

The project chose EXP01/02 as its core scope, supplemented by EXP03/04,
the custom ablations EXP05A/B, and the additional dataset evaluation EXP06.
The acceptability of the baseline coverage remained open at this snapshot.
The assignment allows a core reproduction scope.

The [public tables and figures](../results/submission/README.md) are byte-exact
copies from selected runs. The [source map](../results/submission/source_map.json)
records original paths, SHA256 checksums, manifests, and producer fingerprints.
The export date applies to packaging. The local bundle index `reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json` lists the full bundles for reviewing records and predictions. The [numerical comparison](../reports/paper_fidelity_verification/NUMERICAL_COMPARISON.csv)
contains 387 rows.

## Provenance and execution evidence

The [historical run registry](../references/historical_runs.json) has 16
anchors, including the three full EXP02-grid, EXP03, and EXP04 manifest
hashes conditionally approved after revalidation. The approval applies to
those manifest bytes.

| Producer | Source revision | Family |
|---|---|---|
| `a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583` | `3812d7c5c44db356dee0f35e1315f5a9242739fb` | EXP01–04 |
| `87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572` | `345da7d7c2800e675144cea7ab362cb17e19d239` | EXP05 |
| `81851d96125c2946b6c5f6cb22340f3664eb3b6bc04794ed57676c254bb27465` | `92af1b89dfb277e3a2635f56bc674653fbbd573b` | EXP06 |

The current checkout supplies the reader and runner. Producer trees are read
for byte verification. Historical review requires an independently trusted
manifest, the exact producer inventory, configuration and dataset identities,
and an artifact hash chain. EXP06 binds canonical records through
`record_checksum` in manifest-hashed `all_runs.csv`, then verifies prediction
bytes against those records. The record's own checksum is one link in that chain.

Hash-chain validation establishes artifact integrity within its scope. The
project covers a partial reproduction. Older local reports are snapshots and
may describe the state before approval.

Earlier fresh-kernel local reviews inspected saved artifacts, including the
three full EXP02/03/04 reviews after approval. At this snapshot, hosted Colab
execution and public W&B access had yet to be verified. Pending or withheld
reviews can exit with code 0, so review success requires verified artifacts.
Regression evidence retains the scope and counts of its original test run.

## Mathematical formulation and repeatability

The main implementation uses raw weighted SNN and the contracted formulation
in Algorithm 3 and Appendix A.2. Literal Definition 5 uses intra-subcluster
weight `C=1`, while the inter-subcluster weight `A(i,j) rho_i rho_j` can
exceed 1. Contraction can remove a unit bottleneck. With modes 0 and 2 and
weights `C01=1` and `C12=2`, literal PBSim is 1 and contracted PBSim is 2.
The implementation retains legitimate inter-subcluster edges of weight 1
using the endpoint condition from the appendix and keeps raw weights.
[Implementation decisions](implementation_notes.md)

EXP05 uses shared global-maximum normalization during aggregation and retains
raw upstream affinities, densities, and leaders. Those results apply to the
normalized ablation protocol. Positive scaling invariance in exact arithmetic
can still admit different floating-point partitions in degenerate eigenspaces.

WDBC at `k=2`, seed 42, produced 414 modes and 367 connected components.
Independent processes with the same source, PBSim, and ARPACK starting vector
produced different partitions. This observation establishes a numerical
repeatability limit under those conditions. Its cause remains unresolved.
Both outcomes are retained under the same spectral solver and thread policy.

The proposed hosted diagnostic uses two fresh current-source WDBC/k2
workers, a 60-second timeout per worker, one numerical thread, and a new
output directory. Use `scripts/diagnose_exp02_04_spectral.py --worker --source ... --prefix ...`
for that diagnostic. The default coordinator targets historical evidence.
Memory preflight estimates workspace, while process RSS has its own limits.
This hosted diagnostic remained pending at the snapshot.

## Coverage, configuration outcomes, and paper references

Nine original baselines lack validated adapters: LDP-SC, DCDP-ASC, LDP-MST,
NDP-Kmeans, DEMOS, CPF, QKSPP, DPC-DBFN, and USPEC. EXP06 adds scikit-learn
K-means, DBSCAN, and agglomerative clustering under their own names.
[Dataset and baseline provenance](dataset_and_baseline_provenance.md)

Unsuccessful `q<K` or `insufficient_subclusters` outcomes remain unscored.
Resource limits, invalid hyperparameters, and unavailable implementations
retain their original statuses. Winner tables cover eligible completed
configurations. The default EXP03 checkpoint has 297 completed, 302 pending,
one saved running, and 12 unavailable records. Default EXP04 smoke has four
records. The full scopes are shown separately above. A saved running status
records the prior checkpoint state.

The paper's Table 2 and Figure 5 disagree for TANGO on banknote.
They list ARI/NMI/ACC of 96.53/93.59/99.13% and 96.24/93.17/99.05%,
respectively. Table 2 is the primary comparator. DPC-DBFN on wdbc at
`k=198` and KNN-SC on ver2 at `k=190` are outside the written grid of
2–100. The stated multiples-of-100 rule leaves USPEC's count of 70
representatives for Leukemia (`n=72`) unexplained.
[Reference discrepancies](../references/paper_discrepancies.md)

Signed and absolute differences use percentage points. Relative deviation is
`abs(reproduced-paper)/abs(paper)*100` and is undefined for a missing or zero
reference. ARI can be negative. The custom studies have no published baseline
from the original paper. Large ARI gaps on CongressEW, ionosphereEW, waveform,
and ver2 are retained. Tie handling, ordering, solvers, and search settings
are possible explanations that require further evidence.

Friedman and Nemenyi calculations use published results. The inferred
missing-as-worst policy gives Friedman 96.366221 and `p≈2.90068e-16`.
The paper's `q=1.96` gives `CD≈2.2983`. The standard
studentized-range/√2 convention gives approximately 3.7742
(11 methods, 16 datasets). Rank gaps to QKSPP, USPEC, and LDP-SC
fall below that critical difference. The complete-case analysis
uses 14 datasets and gives Friedman 86.265843 and `CD≈4.0348`.
Independent significance testing across the 11 methods requires
broader baseline coverage.

## Study-specific limitations

- EXP01 uses the retrieved synthetic data and `k=20/30/70/30`. The quantile grids, eligibility interval `[C,2C]`, DS3 noise category, and interpretation of Figure 4 are adopted choices. Ineligible QS/DPC results remain NA.
- EXP04 uses the uncut strict-density forest for TANGO-b. All variants share the Table 2 neighborhood size. These choices define a controlled reconstruction.
- EXP05 controls can still differ in path-product distributions. Overlap, covariance, and bridge geometry limit causal interpretation. No Holm-adjusted p-value was below .05. Core seeds 100–109 and Extended seeds 110–119 form separate cohorts. Algorithm repeats use the same datasets, and outcome-selected panels are descriptive.
- EXP06 covers two datasets with known `C`, finite and unequal search grids, and sampled Silhouette. Protocol B locks selection before external scoring. Protocol A selects by ARI, NMI, and ACC using the reference labels. Seeds 42/123/2025/2026/3407 repeat the locked settings. Two interruption-affected runtime observations retain their raw timings and annotations. The comparisons cover the recorded hardware.

See the frozen configurations and full bundles for details.
[EXP05 findings](exp05_findings.md) · [EXP06 findings](exp06_findings.md)

## Submission requirements at the snapshot

At this snapshot, the deliverables pending were the 10–15-page IEEE
`Report.pdf`, student information and work allocation, public Colab and
W&B links, and public artifact URLs. The report requirements included
Part A, equations and captions, at least five related references, and
the experimental scope described above.

The author-code comparison was also pending at the snapshot. The planned
protocol freezes the independent implementation, pins the author revision
in a separate environment, runs the original interface on bounded
representative cases with matched data and preprocessing where supported,
and exports predictions, settings, and environment receipts for common
rescoring. The independent estimator uses its own implementation and
predictions. The comparison retains failures and environment differences.
[Authors' repository](https://github.com/SWJTU-ML/TANGO_code)
