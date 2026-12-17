# Chạy EXP01–EXP04

Runners và frozen [paper protocol](../configs/paper_protocol.json) dùng chung cho Windows và Google Colab. Notebook mặc định fresh smoke; fresh execution luôn dùng checkout hiện tại và output mới. Xem [Colab setup](google_colab_setup_guide.md), [tracking campaign mới](wandb_tracking.md) và [scope/limitations](results_and_limitations.md).

## Môi trường và dữ liệu

Windows: Python3.11.14, `.venv`, `requirements.txt`. Colab/Linux: Python>=3.11, `requirements-colab.txt`. Không đổi numerical pins để resume lịch sử.

```powershell
.\.venv\Scripts\python.exe -B -m scripts.prepare_datasets
```

Downloader chỉ lấy exact data assets từ upstream commit cố định; không tải thuật toán tác giả. Giữ Min-Max/full features, seeds, metrics, grids và unavailable method records như protocol.

## Fresh smoke

Các tên dưới đây phải chưa có run. Nếu đã dùng, chọn tên mới. W&B được bật offline rõ ràng vì EXP01–04 CLI mặc định disabled.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp01_synthetic --mode smoke --output results/reproduction/my_exp01_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode smoke --stage reported --output results/reproduction/my_exp02_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp03_sensitivity --mode smoke --output results/reproduction/my_exp03_smoke --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp04_ablation --mode smoke --output results/reproduction/my_exp04_smoke --wandb offline
```

Smoke, checkpoint và full scopes không được gộp. `--max-configurations`/`--time-budget-seconds` tạo partial execution được ghi rõ; không thay frozen full plan.
CLI chọn project/entity bằng `--wandb-project tango_reproduction_final` và
`--wandb-entity nhnhi2436-faculty-of-it-university-of-science-vnuhcm` khi cần.
Online vẫn yêu cầu explicit project. Với campaign CLI, đặt
`$env:TANGO_REPRODUCTION_CACHE_ROOT` tới root mới chứa các run directories của
campaign; hoặc dùng `--no-cache` khi chủ động recompute. Notebook tự đặt cache
root theo `OUTPUT_ROOT`. Cached Grid results có tracking và producer provenance,
không được gọi là newly computed results.

## Full và compatible resume

Chỉ chạy full khi cần và đã chọn resources/storage. Ví dụ EXP02 supported-method grid:

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode full --stage grid --output results/reproduction/my_exp02_grid --wandb offline
.\.venv\Scripts\python.exe -B -m experiments.exp02_benchmark --mode resume --stage grid --output results/reproduction/my_exp02_grid --wandb offline
```

EXP01/03/04 dùng runner tương ứng, `--mode full` rồi `--mode resume` và cùng output. Resume chỉ hợp lệ khi source/config/data/numerical environment giữ nguyên. Không trỏ fresh/resume vào published historical run nếu checkout identity khác. Không chạy hai writers trên cùng output. `--retry-failed` chỉ dùng sau xem error, không biến q<K thành feasible configuration.

## Historical review

Tải/verify bundle và producer tree theo [hướng dẫn Colab](google_colab_setup_guide.md). Local có thể dùng archive đã tải bằng `extract_verified`; không overwrite existing run. `scripts.review_historical_run --run RUN --source PRODUCER` strict-review mà không fit.

EXP02 chọn reported/grid rõ ràng. EXP03 default là `exp03_checkpoint`, EXP04 default `exp04_smoke`; để đọc full bundle dùng explicit `TANGO_RUN_DIR` và `TANGO_HISTORICAL_SOURCE` trước khi Run All. Current modules đọc artifacts; không import producer để chạy science. Manifest trust, dataset identities, source bytes và all recorded output hashes phải hợp lệ.

## Kiểm chứng và tracking

`scripts.validate_reproduction_outputs` rescore saved predictions; `scripts.validate_reproduction_notebooks` chạy fresh local kernels, lưu executed copies ở output mới. Chọn đúng explicit run cho mỗi notebook. Khi kiểm review phải xác nhận actual tables/figures, không chỉ exit code của pending/withheld branch.

`scripts.log_reproduction_wandb --mode offline` xuất tracking từ saved observations mà không fit. Với historical run, kiểm tra effects lên tracking/manifest trước khi xuất; không chạy exporter chỉ để kiểm cleanup. Retrospective receipts không được đổi thành tuyên bố original fits đã online-track. Giữ raw offline directories; public URL chỉ được ghi sau authorized sync và visibility check.
