# EXP06 — Hồ sơ bàn giao

## Phạm vi

EXP06 là external dataset evaluation trên Wine recognition (178×13, C=3) và
full UCI Optdigits (5.620×64, C=10), không phải tái lập Figure 5/Table 2 hay
supervised held-out evaluation. Source độc lập TANGO hiện có được giữ nguyên.
Notebook sử dụng Jupyter/Google Colab; module Python và runner vẫn dùng chung.

## Trạng thái đã kiểm chứng

- Implementation: completed.
- Smoke: 12/12 configurations completed; comprehensive verification passed.
- Tests: 269 passed, gồm tests cũ và 31 tests EXP06.
- Full local experiment: completed. Đủ 434 search configurations: 408 completed,
  26 mathematical invalid, 0 failed/pending; đủ 40 repeat runs, đều completed.
  Tổng full scope có474 checkpoints:448 completed,26 invalid,0 failed/pending.
  Wine217 search:191 completed/26 invalid; Optdigits217 search:217 completed.
- Final result validation: passed. Đã kiểm tra474 checkpoint, tính lại448
  internal scores cùng external metrics, full-dimensional preprocessing,
  shared sampling, frozen grid, B/A selections và đủ từng seed của mọi cohort.
- Local fresh-kernel: smoke, load-results và final full-artifact review đều
  passed. Notebook bàn giao giữ outputs thật từ final local load-results Run All;
  config mặc định vẫn là smoke cho lần Run All mới. Bằng chứng có tại
  `results/exp06/notebook_final_validation/validation.json` và HTML/executed ipynb.
- Google Colab hosted execution: chưa xác minh.
- W&B: smoke và full đã lưu offline; chưa sync, chưa xác minh public visibility.

## Files và thành phần tái sử dụng

Thêm `src/exp06/{datasets,evaluation,artifacts}.py`,
`experiments/exp06_new_datasets.py`, `configs/exp06.json`, notebook
`notebooks/06_new_dataset_evaluation.ipynb`, builder/validator/verifier/delivery
scripts và bốn nhóm tests EXP06. Tài liệu gồm paper audit, reproducibility,
IEEE integration và hồ sơ này. README thêm chỉ mục EXP06; `.gitignore` thêm
cache dữ liệu EXP06. Không sửa thuật toán dùng chung hoặc artifacts EXP01–EXP05.

Tái sử dụng `src.model.TANGO`, KNN-SC trong `src.baselines`, arithmetic NMI và
Hungarian ACC trong `src.metrics`, atomic JSON/hash/lock/environment utilities
trong `src.experiment_store`, cùng notebook execution utilities hiện có.
Noise-aware ACC chỉ thêm trong EXP06, không đổi metric cũ.

Danh sách source files mới:

- `configs/exp06.json`.
- `src/exp06/__init__.py`, `datasets.py`, `evaluation.py`, `artifacts.py`.
- `experiments/exp06_new_datasets.py`.
- `notebooks/06_new_dataset_evaluation.ipynb`.
- `scripts/build_exp06_notebook.py`, `validate_exp06_notebook.py`,
  `verify_exp06_outputs.py`, `build_exp06_delivery.py`.
- `tests/test_exp06_data_metrics.py`, `test_exp06_runner.py`,
  `test_exp06_resume_verifier.py`, `test_exp06_artifacts.py`.
- `docs/exp06_paper_audit.md`, `exp06_reproducibility.md`,
  `exp06_ieee_summary.md`, `exp06_findings.md`, `exp06_delivery.md`.

Files có sẵn được chỉnh sửa chỉ gồm `README.md` và `.gitignore`.

## Thiết kế thực nghiệm

Full plan cố định 217 candidates/dataset: TANGO 99 k, KNN-SC 99 k,
K-means một cấu hình (k-means++, n_init20), Agglomerative ba linkages và
DBSCAN 15 tổ hợp. Hai dãy k đều là 2,…,100 bước 1. DBSCAN eps lấy từ
quantiles .5/.7/.8/.9/.95 của khoảng cách tới min_samples-th neighbor gồm self,
với min_samples5/10/20. Không chỉnh grids sau khi xem kết quả.

Tất cả dùng full Min-Max features, không AE/PCA input, không xóa sample hay
constant feature. Wine không có duplicates/constants; Optdigits không có
duplicates, giữ hai cột hằng 0/39. Silhouette dùng full Wine và cùng 2.000
Optdigits indices được lấy từ X độc lập nhãn, seed42, lưu trong dataset artifact.

Protocol B khóa max Silhouette trước external evaluation; tie theo thứ tự
candidate. Protocol A chọn ARI rồi NMI/ACC/thứ tự từ cùng eligible candidates.
DBSCAN cần coverage≥90% và ≥2 non-noise clusters. ARI/NMI giữ noise; ACC không
match noise và chia toàn n. NMI dùng arithmetic normalization. Search seed42;
selected stochastic configurations dùng seeds42/123/2025/2026/3407, tái sử dụng
quan sát seed42 và không chọn lại tham số từ repeated runs. Deterministic
methods giữ một quan sát và SD=NA. Một worker, numerical threadpool1, CPU.

KNN-SC là paper baseline khả dụng; K-means/DBSCAN/Agglomerative là additional
standard baselines. LDP-SC và các specialized baselines chưa có adapter xác minh
không được giả lập. TANGO giữ default raw contracted Algorithm3/A.2; điểm mơ hồ
scale so với literal Definition5 được ghi trong paper audit. Đây là qualification
của implementation hiện có; EXP06 không dùng normalized EXP05 variant.

## Outputs, provenance và giới hạn

`results/exp06/smoke/` và `full/` tách riêng. Manifest giữ plan, cấu hình, source
hashes, dataset hashes và environments. Checkpoint mỗi configuration giữ
status/runtime/warnings/metrics/diagnostics, record checksum và prediction hash.
Stable IDs giữ source split/row; y tách riêng khỏi features. Resume từ chối
source/data/config/package/prediction đã thay đổi, bỏ qua completed/invalid,
retry failed chỉ khi được chỉ định. Resume smoke đã được kiểm tra giữ nguyên
12 checkpoint hashes và không tạo W&B batch trùng.

Artifacts bao gồm selection-stage tables, repeated mean±SD tables, hai loại
selection gap, modes/compression, stage runtimes, search completion/failures,
class mixing/fragmentation, matched contingency, sub-cluster purity ceiling và
PNG300DPI/PDF có captions. Purity ceiling không phải Hungarian ACC.

Local timing là wall time của implementation trên máy này; một số kiểm thử và
notebook smoke chạy trong thời gian đầu của full sweep. Không coi máy là
benchmark hardware được cô lập, không suy speedup từ timing paper C.4 khác
implementation/hardware/20threads. Peak memory không được đo, giữ NA.

Tool-host interruption xảy ra qua hai fits Optdigits k87/88. Raw wall times
10824.57s/18454.50s và các partitions được giữ nguyên; hai ID được ghi rõ trong
`runtime_events.json` trước protocol selection và chỉ loại khỏi so sánh timing.
Raw/comparable tuning totals và exclusion count đều có trong efficiency CSV;
không loại những partitions này khỏi quality evaluation.

Có16 CSV tables,28 PNG300DPI và28 PDF, đầy đủ captions, dataset arrays,
predictions, checkpoints và per-seed metrics. Source fingerprint thực tế là
`81851d96125c2946b6c5f6cb22340f3664eb3b6bc04794ed57676c254bb27465`.
Source/archive manifests và SHA256 nằm tại `results/exp06/delivery/`:
`exp06_computation_source.zip`, `exp06_full_artifacts.zip`,
`artifact_index.json` và `delivery_status.json`. Không cần một Git commit
chưa tồn tại để nhận diện working tree đã thực thi.

## Kết quả có thể dùng trong báo cáo

TANGO A/B trên Wine chọn k47/k56, ARI91.49%/88.37%; Ward tốt hơn với93.10%.
TANGO A/B trên Optdigits chọn k24/k73, ARI88.87%/83.22%, đứng đầu các baseline
đã chạy. Năm seeds của selected TANGO configurations cho cùng external scores
ở độ chính xác báo cáo; Wine q=C không dùng stochastic spectral merging.
Đọc [phân tích RQ1–RQ6](exp06_findings.md) và
[bảng IEEE từ actual full artifacts](exp06_ieee_summary.md) để phân biệt
selection-stage, repeated means/SD, class mixing, limitations và runtime incident.
Không có Wine DBSCAN candidate đạt eligibility, dù đủ15 candidates đã chạy.

Known C, oracle label use, finite/unequal grids, hai dataset và variation qua
seeds giới hạn suy luận. Không dùng Friedman/Nemenyi để khẳng định ưu thế phổ
quát; chưa xác minh Colab, Google Drive persistence hay W&B public visibility.
Nguồn working tree chưa commit được nhận diện bằng source fingerprint, không
chỉ Git HEAD. Không tự push hay tạo URL notebook/W&B chưa tồn tại.

## Chạy và tiếp tục

Xem [hướng dẫn từng cell trên Google Colab](exp06_reproducibility.md) để clone
commit thật chứa EXP06, cài `requirements-colab.txt`, chọn CPU, mount Drive,
đặt output/cache, chạy smoke rồi full, resume runtime reset và sync W&B.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --datasets optdigits --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --datasets optdigits --retry-failed --only-config ACTUAL_CONFIG_ID --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode load_results --output results/exp06/full
.\.venv\Scripts\python.exe -m scripts.verify_exp06_outputs --output results/exp06/full --report results/exp06/verification/full.json
.\.venv\Scripts\python.exe -m scripts.build_exp06_delivery --output results/exp06/full --destination results/exp06/delivery
```

W&B full run thực tế cần sync sau khi login:

```powershell
.\.venv\Scripts\python.exe -m wandb sync results/exp06/full/wandb/offline-run-20261214_105833-7ab40aecc3e694d8
```

Không chạy cùng output trong hai processes; run lock ngăn ghi đồng thời.
Sau hosted execution thật, lưu notebook outputs/evidence và kiểm tra sync thật
trước khi đổi trạng thái Colab/W&B sang verified. `results/` bị ignore theo
convention cũ: giữ artifacts cùng bản nộp hoặc phục hồi bằng cấu hình và source
đã ghi, không giả định GitHub tự chứa kết quả local.
