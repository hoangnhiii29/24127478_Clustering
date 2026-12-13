# Dataset and baseline provenance

## Exact data acquisition

`PAPER_EXPLICIT`: all 16 benchmark datasets were obtained from the authors'
public [data directory](https://github.com/SWJTU-ML/TANGO_code/tree/main/Datasets),
at immutable revision `8ce4d380293b29853f4e4cbb13679e8e1f6722aa`. The four
synthetic files `DS1.txt` through `DS4.txt` were obtained from its Synthetic
subdirectory. Only files under `Datasets/` were downloaded; no TANGO algorithm
or evaluation source was downloaded or read. `data/official/source_tree.json`
records the filtered GitHub tree, and `download_manifest.json` records immutable
URLs, file sizes, Git blob SHA1, SHA256 and actual verification timestamps.

All 16 benchmark `(n,d,c)` tuples match Table 1 automatically. This includes the
authors' exact MNIST `(10000,64)` and Umist `(575,64)` AE assets; no independently
trained or substitute autoencoder was needed. The paper's AE training details
remain unpublished, but are not necessary to load the published representations.
Original ground-truth labels and sample order are preserved. Numeric final-column
labels are validated against the expected distinct-class counts.

`PAPER_EXPLICIT`: benchmark features receive Min-Max normalization. The published
numeric assets are already close to `[0,1]`; the loader consistently applies
`sklearn.preprocessing.MinMaxScaler((0,1))` to every benchmark asset, including
constant features. No feature selection, imputation, or dimensionality reduction
is performed. Non-finite values cause explicit rejection. SHA256 is rechecked
on every load, including when in-memory arrays have been cached.

`IMPLEMENTATION_DECISION`: synthetic coordinates receive no normalization. Their
sizes are DS1=306, DS2=174, DS3=1200, DS4=600. DS3 contains 47 points with the
original label `-1`; all labels, including this noise label, remain unchanged.
The declared metrics include `-1` as a separate ground-truth category, and the
default requested final cluster count is eight distinct labels (seven positive
classes plus noise). Figure 4 does not publish its treatment of noise or target
cluster count: exact equivalence of this policy is `UNRESOLVED`.

The EW suffixes were verified against their own distinct author assets, not
inferred from similarly named standard datasets. After Min-Max scaling,
semeion and semeionEW are not rowwise equivalent: 169,820 feature entries differ,
and their ordered label vectors also differ. This observation supports keeping
separate identities, checksums and results; it does not establish what additional
processing produced the EW asset.

Run `python -m scripts.prepare_datasets` to acquire missing files. Existing
files with differing Git blob hashes are preserved and rejected. Run
`python -m scripts.extract_paper_references` after producing the supplied PDF's
layout text (`pdftotext -layout -enc UTF-8 paper/TANGO.pdf data/paper_extracted.txt`)
to rebuild the source references and verified dataset manifests. Data are
kept in the existing ignored `data/` directory; reproducible URLs and hashes
are stored in small manifests.

## Baseline feasibility audit

The availability status means **validated executable integration in this
repository**, not whether the method exists publicly. Nine specialized methods
remain unavailable to the runners. They were researched; none was replaced by
an unrelated clustering method, and no paper score is treated as a run result.

| Method | Source examined | Finding and remaining integration work |
|---|---|---|
| KNN-SC | [scikit-learn SpectralClustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.SpectralClustering.html) | Available through the installed scikit-learn version recorded in baseline/environment manifests. BSD-3-Clause. Uses the paper's cited library, nearest-neighbor affinity, ARPACK, K-means labels, `n_init=20`, seed 42, `n_jobs=1`. The library includes the self-neighbor. Unpublished spectral/neighbor conventions are implementation decisions. |
| LDP-SC | [author's paper](https://zhiguolong.github.io/file/LDP-SC-accepted-version.pdf) and [author homepage](https://zhiguolong.github.io/) | The exact method was identified; no validated executable source package or license was located in this audit. A separate implementation or an author-provided release is still needed. |
| DCDP-ASC | Paper bibliography and source searches for the exact title | No validated executable adapter located. TANGO Appendix C.1 also requires best-performing manual core selection, whose choices are unpublished. |
| LDP-MST | [official repository](https://github.com/DongdongCheng/LDP-MST) | Author release is MATLAB in a RAR archive. MATLAB/Octave executables and Python MATLAB/Octave bridges are absent in the current environment. License and executable bridge still need validation. |
| NDP-Kmeans | [official repository](https://github.com/DongdongCheng/NDP-Kmeans) | Author release uses MATLAB files in a source archive. No MATLAB/Octave runtime is available. License, bridge and parameter conventions remain to be validated. |
| DEMOS | [official repository](https://github.com/Guanjunyi/DEMOS) | Source repository located. No validated Python adapter integrated. Best-performing manual core selection required by TANGO Appendix C.1 remains unrecoverable from the published text. |
| CPF | [official CPFcluster repository](https://github.com/tobinjo96/CPFcluster) and [PyPI](https://pypi.org/project/CPFcluster/) | The maintainer labels the 2024 PyPI version outdated. The current documented API uses `min_samples`, `rho`, `alpha`, and optional merging parameters, without the paper's named `beta` argument. Mapping beta to rho and recovering the exact preset combinations/version used by TANGO have not been validated. Installing the newest package and silently assuming equivalence would be unjustified. PyPI lists MIT licensing; no package was installed. |
| QKSPP | [official Google Quickshift++ repository](https://github.com/google/quickshift) | Apache-2.0, archived release. Documented dependencies are Python 2.7 and scikit-learn; implementation includes Cython/C++. Neither Cython, a validated compiler setup, nor QuickshiftPP is installed. No compatibility port was attempted in the present reproduction. This is an integration gap, not proof that a port is impossible. |
| DPC-DBFN | [official repository](https://github.com/abdulrahmanlotfi/DPC-DBFN) | MATLAB `.m` release located. Current environment lacks MATLAB/Octave. License, manual center selection and bridge need validation. |
| USPEC | [official repository](https://github.com/huangdonghere/USPEC_USENC) | Author provides MATLAB. A [third-party Python port](https://github.com/xibosun/clustering-algorithms-implementation) was located, but mathematical equivalence, license and parameter endpoint conventions were not validated or used. |

No baseline package installation was attempted after these unresolved scientific
and runtime requirements were identified. The full C.1 grid remains in
`configs/paper_protocol.json` regardless of availability. CPF's unpublished preset
list and USPEC's ambiguous small-dataset upper bound/endpoints remain explicit
unknowns rather than invented full grids. Manual core choices are not replaced
by automated selections while claiming the original benchmark protocol.

## Reference extraction checks

`references/paper_table_2.csv` contains all 176 dataset/algorithm records and 528
metric cells (six cells empty for the two explicitly unproduced combinations).
The CSV stores raw metric scores, while the paper displays percentages. Reported
parameter strings are preserved exactly; `parameters_json` supplies decoded
values. The extractor asserts every dataset/algorithm column and all 16 reported
TANGO k values. Tests additionally verify the two NA rows and out-of-range
reported parameter values. `paper_figure_5.csv` remains separate and retains
Figure 5's conflicting banknote values. These are reference facts, never generated
experimental results.
