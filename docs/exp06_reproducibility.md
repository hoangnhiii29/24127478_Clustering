# EXP06 — Chạy, tiếp tục và kiểm chứng thực nghiệm

Notebook: `notebooks/06_new_dataset_evaluation.ipynb`. Runner:
`experiments.exp06_new_datasets`. Frozen config: `configs/exp06.json`.
Đây là external dataset evaluation; smoke xác minh pipeline, không phải final
benchmark. Local Run All không thay cho bằng chứng Google Colab đã chạy.

## Thiết kế cố định

| Thành phần | Giá trị |
|---|---|
| Wine | UCI Wine recognition qua sklearn, 178×13, C=3; counts 59/71/48 |
| Optdigits | Full UCI `.tra` 3.823 + `.tes` 1.797, 5.620×64, C=10 |
| Input | Toàn numerical features; featurewise Min-Max [0,1]; không PCA input/AE |
| TANGO | Default raw contracted Algorithm 3/A.2, giữ core dùng chung |
| Full TANGO/KNN-SC grid | k=2,…,100, bước 1, 99 candidates/algorithm/dataset |
| K-means | K-means++, n_init=20, known C |
| Agglomerative | Ward, complete, average; Euclidean |
| DBSCAN | min_samples=5,10,20; eps quantiles=0.5,0.7,0.8,0.9,0.95 của khoảng cách đến min_samples-th neighbor gồm self, chỉ dùng X scaled |
| Silhouette | Euclidean; cùng sample indices cố định seed 42; tối đa 2.000, Wine dùng toàn bộ 178 |
| Protocol B | Max Silhouette; tie theo candidate order; known C; khóa trước A |
| Protocol A | Max ARI, tie NMI rồi ACC rồi candidate order; cùng eligible pool |
| Noise | DBSCAN eligibility: coverage≥90%, ≥2 non-noise clusters và Silhouette hợp lệ; ARI/NMI giữ toàn n; ACC không match noise và chia toàn n |
| Seeds | Search=42; repeated=42,123,2025,2026,3407 cho selected stochastic configurations |
| Resources | CPU, 1 worker, numerical threadpool 1 trong runner |
| W&B | Project mặc định `tango-reproduction`, group `EXP06-New-Dataset-Evaluation`, offline nếu chưa xác thực |

Mỗi dataset có 217 planned search configurations (99 TANGO + 99 KNN-SC + 1
K-means + 3 Agglomerative + 15 DBSCAN), tổng 434 trước repeats. Nếu quantiles cho
eps trùng nhau thì giữ candidate order/metadata theo plan thực tế; không tự thay
grid sau khi xem nhãn. Smoke có 6 candidates/dataset: TANGO k5/20, KNN-SC k10,
K-means, Ward và DBSCAN min_samples5/quantile0.9. Kiểm tra completion table để
biết chính xác số đã chạy; invalid không được tính successful.

## Local PowerShell

Use a new output name for a current-source run; do not target delivered `full`/`smoke` directories. W&B remains explicitly offline.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode smoke --output results/exp06/my_smoke --cache-dir data/exp06 --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode full --output results/exp06/my_full --cache-dir data/exp06 --wandb offline
# Compatible resume of your own current-source full run.
.\.venv\Scripts\python.exe -B -m experiments.exp06_new_datasets --mode full --output results/exp06/my_full --cache-dir data/exp06 --datasets optdigits --wandb offline
```

Resume is enabled by default; completed/invalid records are retained, failed records require explicit `--retry-failed`. `--only-config` takes a real saved ID. `--no-resume` requires a new destination. Do not silently clip k or turn q<C into a score. Manual full Optdigits acquisition can use `--manual-path` and `--no-download`; do not replace it with sklearn digits.

## Historical review

Use `exp06_full` from the [bundle index](../reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json), verify/extract it into a new root, and use its exact producer tree. Current-source CLI `--mode load_results --output ACTUAL_EXTRACTED_RUN` is read-only: no fitting, lock, rendering or tracking mutation. Notebook review uses `TANGO_WORKFLOW_MODE=historical_review`, `TANGO_EXP06_MODE=load_results`, explicit `TANGO_EXP06_OUTPUT_DIR` and `TANGO_HISTORICAL_SOURCE`.

Strict validation binds 474 records through manifest-hashed CSV record checksums and 448 prediction hashes, plus dataset/config/selection/derived identities. Self-checksums alone are insufficient. Historical internal Silhouettes retain their original evidence scope; external rescoring does not prove the entire historical chronology.

## Google Colab

Follow [the shared setup and bundle guide](google_colab_setup_guide.md). In the first cell **before shared setup**, set `TANGO_SOURCE_REF` to a real published SHA. The shared setup requires Python>=3.11 and `requirements-colab.txt`. An unpublished local snapshot with an empty source pin is not the supported Colab release workflow.

- Review: use the `exp06_full` bundle and explicit run/source overrides.
- Fresh: `TANGO_WORKFLOW_MODE=fresh`, `TANGO_EXP06_MODE=smoke` or `full`, new `TANGO_EXP06_OUTPUT_DIR`.
- Resume: `TANGO_WORKFLOW_MODE=resume`, retain original smoke/full mode and saved output path. Require compatible source/config/data/numerical environment; do not relabel a Windows historical run as Linux-compatible.

Set workflow before setup; restart and Run All after changing it. Drive is optional. Persist outputs and offline W&B before runtime termination; saving a notebook alone does not save runtime files. Actual hosted execution remains unverified.

## Saved outputs, verification and tracking

Full artifacts include all configurations, predictions, dataset snapshots, selections, repeated metrics, failure/completion tables, figures and runtime event annotations. [Selected tables/figures](../results/submission/README.md) are partial immutable exports; use complete bundles for strict review. Findings remain in [exp06_findings.md](exp06_findings.md) and methodological decisions in [exp06_paper_audit.md](exp06_paper_audit.md).

```powershell
# Verify your own current-source run; save a new report outside delivered evidence.
.\.venv\Scripts\python.exe -B -m scripts.verify_exp06_outputs --output results/exp06/my_full --report results/exp06/my_full_verification.json
# Execute a review copy in a fresh local kernel; not hosted Colab evidence.
.\.venv\Scripts\python.exe -B -m scripts.validate_exp06_notebook --mode load_results --output results/exp06/full --destination results/exp06/my_review_validation
```

For the last example, first prepare the canonical historical bundle/source or change the output to the actual extracted run. W&B project defaults to `tango-reproduction`, group `EXP06-New-Dataset-Evaluation`. Keep offline records when unauthenticated; sync only actual selected offline directories after authorization. Bundles exclude raw W&B directories. No public notebook/project/run URL is fabricated.
