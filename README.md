# TANGO Clustering — Independent Implementation

An independent Python implementation of **TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization** for the Clustering and Applications project. The implementation follows the equations and pseudocode in the [original paper](paper/TANGO.pdf) and uses NumPy, SciPy, and scikit-learn. EXP07 calls the authors' reference implementation in a separate subprocess for comparison.

The instructor approved **Jupyter Notebook and Google Colab** for this project. Shared modules live in `src/` and experiment runners in `experiments/`. W&B can record runs offline when authentication is unavailable. [Platform requirements](AGENTS.md)

## Submission

**Group 53** · Nguyễn Hoàng Nhi · Student ID 24127478 · Class 24KHMT1.

- [IEEE report](Report.pdf) · [Original paper](paper/TANGO.pdf)
- [Colab notebooks and W&B runs](#experiments) · [W&B workspace](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/workspace)
- The nine executed Colab notebooks are pinned to [`565238a`](https://github.com/hoangnhiii29/24127478_Clustering/tree/565238a5e076f918cb363f1ea4749ee2de1e9cdc).

## Work allocation

| Task | Owner | Deliverables |
|---|---|---|
| Review and analyze TANGO | Nguyễn Hoàng Nhi | Methodology, assumptions, limitations, and PBSim analysis in the [report](Report.pdf) |
| Implement the algorithm and prepare data | Nguyễn Hoàng Nhi | [Source modules](src/), [experiment runners](experiments/), and [dataset manifest](references/dataset_manifest.csv) |
| Reproduce and evaluate experiments | Nguyễn Hoàng Nhi | EXP01–04, custom ablations EXP05A/B, Wine and Optdigits evaluation in EXP06, and reference implementation comparison in EXP07 |
| Document reproducibility and write the report | Nguyễn Hoàng Nhi | [Notebooks](notebooks/), Colab and W&B links, tables, figures, and the IEEE report |

## Experiments

| Study | Repository notebook | Saved Colab notebook | Executed scope · code cells marked `ok` | W&B |
|---|---|---|---|---|
| EXP00 | [Pipeline demonstration](notebooks/00_algorithm_debug.ipynb) | [Open Colab](https://colab.research.google.com/drive/1srdd_DqoLIo6Uw5hTEdaPkXloy8FVOtr?usp=sharing) | `fresh` smoke · 22/22 | [Debug smoke](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/54dtifwx) |
| EXP01 | [Synthetic datasets](notebooks/01_synthetic_datasets.ipynb) | [Open Colab](https://colab.research.google.com/drive/1Yb3JERk0Mb64v_Bma5WT5CAZ57OK9QH5?usp=sharing) | `fresh` full · 14/14 | [DS2 sample](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/i73g52ry) |
| EXP02 | [TANGO and KNN-SC benchmark](notebooks/02_real_world_benchmark.ipynb) | [Open Colab](https://colab.research.google.com/drive/1AQux9Z8TyUr9zwAHI91z6SefqWdz75Kc?usp=sharing) | `resume` full, Oracle Grid · 13/13 | [Reported k sample](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/x5uq2hf0) · [Oracle Grid sample](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/wysmpr80) |
| EXP03 | [Neighborhood sensitivity](notebooks/03_parameter_sensitivity.ipynb) | [Open Colab](https://colab.research.google.com/drive/17B5DR18zLsRpv84xiTSwFSRWswQmW6eF?usp=sharing) | `resume` full · 13/13 | [WDBC sample](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/3z4jlrxp) |
| EXP04 | [Original ablation reproduction](notebooks/04_original_ablation.ipynb) | [Open Colab](https://colab.research.google.com/drive/1jBcBm2NEe8Fnpr55-xv_UPo3i-UbMRf_?usp=sharing) | `fresh` full · 13/13 | [IonosphereEW sample](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/z7yasdgl) |
| EXP05A | [Dependency weighting](notebooks/05a_dependency_weighting.ipynb) | [Open Colab](https://colab.research.google.com/drive/1OhKwp9dKFo6EKnYkxV3QiVZAZJ0w0vfS?usp=sharing) | `fresh` Extended · 17/17 | [Core](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/3a5ozkzq) · [Extended](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/srxfwajp) |
| EXP05B | [Endpoint-density weighting](notebooks/05b_density_weighting.ipynb) | [Open Colab](https://colab.research.google.com/drive/11wRC9hFTnD3d19w80WwN9ZgJx-2_3cYf?usp=sharing) | `fresh` Extended · 17/17 | [Core](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/4w3q4jw8) · [Extended](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/xhu8n24a) |
| EXP06 | [Wine and full UCI Optdigits](notebooks/06_new_dataset_evaluation.ipynb) | [Open Colab](https://colab.research.google.com/drive/1RL-ebAD5GtZLwZpXZ7Fud01Uf7-eWVLW?usp=sharing) | `fresh` full · 23/23 | [Full batch](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/16223ae7059d608e) |
| EXP07 | [Reference implementation comparison](notebooks/07_official_implementation_comparison.ipynb) | [Open Colab](https://colab.research.google.com/drive/1O2PeYM4EvcjxbPtgx2BaEJRaGnYRQL4E?usp=sharing) | `fresh` full · 16/16 | [16-dataset batch](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/qki1l3p0) · [Smoke](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/runs/jd0nrh1r) |

EXP00 illustrates the pipeline. EXP01–04 reproduce selected evaluations from the paper. EXP02 compares TANGO and KNN-SC across 16 datasets and includes published scores for nine additional methods. Oracle Grid selects `k` by ARI on the evaluation labels with a known cluster count `K`. EXP05A/B are custom ablations, EXP06 evaluates two additional datasets, and EXP07 compares implementations. [Scope, results, and limitations](Report.pdf)

### Colab and W&B verification

- **Public access, checked 19 December 2026.** All nine Colab links resolved, and anonymous Drive downloads returned the expected `.ipynb` files. The W&B workspace was reachable, and the project and all 13 linked runs were readable through the anonymous W&B API. [W&B workspace](https://forge.coreweave.com/wandb/nhnhi2436-faculty-of-it-university-of-science-vnuhcm/tango_reproduction_final/workspace)
- **Hosted Run All evidence.** The notebooks saved on 17–18 December 2026 UTC contain their final outputs. All 148 code cells have consecutive execution counts within their respective notebooks, ordered timestamps, and Colab status `ok`. The public notebook sources differ from the pinned revision only in the configuration cell. EXP02 and EXP03 continued from Drive checkpoints. Infeasible settings and unavailable adapters are recorded as outcomes of the corresponding experiment configurations. Verification applies to the saved runs listed above.
- **Run a fresh copy.** Make a copy, select a CPU runtime, and retain the pinned `SOURCE_REF` to use the same version. Set `WORKFLOW="fresh"`, `RUN_SCOPE="smoke"`, and a new `RUN_LABEL`. For a temporary run, set `USE_DRIVE=False` and leave `OUTPUT_ROOT` blank. Then select **Runtime → Run all**. Resuming a saved run requires its original checkpoint directory. [Colab guide](docs/google_colab_setup_guide.md)

## Installation and execution

The local environment uses Python 3.11.14. The notebooks require Python 3.11 or later. Use [`requirements.txt`](requirements.txt) on Windows and [`requirements-colab.txt`](requirements-colab.txt) on Google Colab or Linux.

```powershell
uv venv --python 3.11.14 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler
from src.model import TANGO
from src.metrics import evaluate_clustering

X, y = make_moons(n_samples=300, noise=0.05, random_state=42)
X = MinMaxScaler().fit_transform(X)
model = TANGO(k=15, n_clusters=2, random_state=42)
labels = model.fit_predict(X)
print(evaluate_clustering(y, labels))
```

The notebooks support three workflows. [EXP01–04 guide](docs/reproduction_execution.md) · [EXP05](docs/exp05_reproducibility.md) · [EXP06](docs/exp06_reproducibility.md) · [Colab setup](docs/google_colab_setup_guide.md)

- `historical_review` reads saved artifacts and checks the hashes of their producer source. Review is read-only.
- `fresh` runs the current checkout using the frozen protocol and writes to a new output directory.
- `resume` continues a run with matching source, configuration, data, and numerical environment fingerprints.

The repository notebooks default to `fresh` and `smoke` with W&B set to `auto`. EXP00–06 use cells A–E. EXP07 uses cells A, B, and D. When opening a notebook from a different revision, set `SOURCE_REF` to the full published commit SHA that contains the matching notebook and helpers. Keep the preset `EXPERIMENT` where shown. For `resume`, reuse the original label, scope, and stage.

Fresh runs default to `tango_reproduction_final` and set names, groups, tags, and job types at initialization. Resume retains the saved destination and source revision. Earlier tracking records remain in `tango_reproduction`. [Tracking guide](docs/wandb_tracking.md) · [Validation](docs/wandb_tracking_validation.md)

To log new results to W&B, add `WANDB_API_KEY` to **Colab Secrets** and enable **Notebook access** for each notebook. Select `WANDB_PROJECT` and `WANDB_ENTITY` in cell A. Cell D authenticates and configures the runner. If the key or connection is unavailable, tracking records are saved offline. Historical review keeps tracking read-only. [W&B setup](docs/google_colab_setup_guide.md#wb-and-execution-evidence)

To inspect historical results, select `WORKFLOW="historical_review"` and the corresponding bundle in cell A. EXP03 and EXP04 use their full bundles. A successful review requires the artifacts and their verification chain. Run `python -m scripts.validate_notebook_controls` for local validation. The validator saves executed notebooks, logs, HTML, and scientific outputs in a separate evidence directory.

## EXP07 — Reference implementation comparison

EXP07 compares the published scores and both implementations. It reports prediction agreement, deviations, and runtime eligibility. The adapter reads committed Git objects from the authors' implementation at commit `8ce4d380293b29853f4e4cbb13679e8e1f6722aa` and runs it in a separate subprocess. [EXP07 notebook](notebooks/07_official_implementation_comparison.ipynb) · [Reproduction guide](docs/exp07_reproducibility.md) · [Reference source](https://github.com/SWJTU-ML/TANGO_code)

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --output results/exp07/my_smoke --official-repo D:\TANGO_code --wandb offline
# Reuse the same settings and output path with --resume.
```

Smoke uses wdbc and heartEW, seed 42, and Min–Max-scaled float64 inputs. Select `--mode full` and a new output directory to compare all 16 datasets at the `k` values from Table 2. The native raw float32 mode is a separate diagnostic with different preprocessing. The linked Colab notebook records the full controlled run.

## Data and artifacts

To retrieve the datasets EXP01–04 use from the pinned upstream data revision, run the dataset preparation script.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_datasets
```

EXP05 generates datasets from the frozen configurations. EXP06 uses Wine (178 × 13) and full UCI Optdigits (5,620 × 64), pooling the `.tra` and `.tes` files. [Dataset and baseline provenance](docs/dataset_and_baseline_provenance.md) · [Dataset manifest](references/dataset_manifest.csv)

The submission exports contain the original tables, figures, and a source map with SHA256 checksums. [Selected results](results/submission/README.md)

The eight reproducibility bundle entries list paths, contents, and SHA256 checksums. Public `download_url` fields are pending. Historical review requires the matching archives on local storage or Drive. [Bundle index](reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json)

## Testing

Run the tracked tests that work without historical bundles.

```powershell
$trackedTests = git ls-files 'tests/test_*.py' |
    Where-Object { $_ -ne 'tests/test_exp06_historical_provenance.py' }
.\.venv\Scripts\python.exe -B -m pytest -q $trackedTests
```

For the bundle integration tests, extract **EXP06 full and EXP05 Core and Extended** with their exact producer trees at the paths in the bundle inventories.

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_exp06_historical_provenance.py -q
```

Local tests cover the local environment. Refer to [Colab and W&B verification](#colab-and-wb-verification) for hosted evidence. [Algorithm design](docs/algorithm_design.md) · [Implementation decisions](docs/implementation_notes.md) · [EXP05 audit](docs/exp05_paper_audit.md) · [EXP06 audit](docs/exp06_paper_audit.md)

## Scope and academic integrity

AI assisted with code and documentation. The student is responsible for verifying the results and explaining the method in the oral examination. The report limits its conclusions to the evaluated scope and distinguishes published scores, independent results, and results from the authors' code.

## Citation

Haowen Ma, Zhiguo Long, Hua Meng. *TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization*. ICML 2025, PMLR 267:42062–42080. [Paper page](https://proceedings.mlr.press/v267/ma25n.html), [PDF](paper/TANGO.pdf).
