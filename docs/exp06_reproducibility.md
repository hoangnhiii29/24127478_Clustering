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

Chạy từ repository root với `.venv`, không dùng Python global. Cache có thể
trỏ đến thư mục persistent khác bằng `--cache-dir`. Không cần GPU.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode smoke --output results/exp06/smoke --cache-dir data/exp06 --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --wandb offline
```

Resume mặc định bật. Lặp lại full command để bỏ qua completed/invalid records
hợp lệ và chạy pending; failed giữ nguyên tới khi chỉ định `--retry-failed`.
Chỉ tiếp tục Optdigits hoặc một failed configuration, không chạy lại Wine:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --datasets optdigits --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --datasets optdigits --retry-failed --only-config REPLACE_WITH_ACTUAL_CONFIG_ID --wandb offline
```

Lấy ID thật từ `failed_configurations.csv`, `all_runs.csv` hoặc
`configurations/*.json`. `--only-config` không sửa phương pháp hay biến invalid
q<C thành retryable score. Có thể dùng `--algorithms TANGO KNN-SC`, hoặc
`--max-runs 10` để giới hạn số configuration mới trong một invocation; phần còn
lại giữ pending. `--no-resume` chỉ dùng với output mới, không ghi đè output cũ.

Chế độ review xác minh hashes/source/config rồi tái sinh tables/figures:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode load_results --output results/exp06/full
```

Nếu automatic download thất bại, lấy ZIP chính thức UCI hoặc thư mục có cả
`optdigits.tra`/`optdigits.tes`, rồi dùng:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode smoke --output results/exp06/manual_smoke --cache-dir data/exp06 --manual-path data/exp06/manual --no-download --wandb offline
```

Không dùng sklearn `load_digits()` thay full dataset. Loader báo lỗi cụ thể
nếu thiếu file, sai shape/distribution/ranges, hoặc không tải được dữ liệu.

## Google Colab — từ source đến smoke

1. Push source EXP06 đã review lên GitHub của nhóm, ghi lại **full commit hash**
   bằng `git rev-parse HEAD`. Notebook trên GitHub/commit đó phải đi cùng `src/`,
   `experiments/`, `configs/`, `scripts/` và `requirements-colab.txt`.
2. Trong Colab, dùng **File → Open notebook → GitHub** tới repository thật hoặc
   upload notebook; chọn **Runtime → Change runtime type → CPU**.
3. Section **5**: đặt `REPO_URL` thành URL clone thật và `SOURCE_REF` thành full
   commit hash chứa EXP06. Không dùng commit cũ chưa có EXP06. Cell clone source
   vào directory mới rồi checkout detached pin. Nếu đã upload toàn repo, đặt
   `TANGO_PROJECT_ROOT` tới root đó; existing checkout không bị tự chuyển branch.
4. Chạy setup cell: cài đúng `requirements-colab.txt`. Nếu runtime đã import
   numerical packages, restart runtime sau cài đặt rồi Run All lại.
5. Section **6**: giữ `EXECUTION_MODE="smoke"`, `DATASETS=("wine","optdigits")`,
   `RESUME=True`, `RETRY_FAILED=False`, `WANDB_MODE="offline"`. W&B online chỉ
   dùng khi đã đăng nhập và project/entity đúng của nhóm.
6. Muốn persistent storage, đặt `USE_GOOGLE_DRIVE=True` và
   `DRIVE_EXPERIMENT_ROOT="/content/drive/MyDrive/TANGO/EXP06"` hoặc đường dẫn
   của bạn. Section **7** mount Drive, kiểm tra ghi/đọc output/cache.
7. Run All. Sections **8–11** kiểm tra full datasets và EDA; **14** chạy runner;
   **15–24** hiển thị tables, figures, diagnostics và summary.
8. Kiểm tra shape đúng (178,13)/(5620,64), completion counts, warnings/failures,
   predictions, figure gallery và `wandb_status.json`. Smoke metrics không phải
   kết luận cuối. Lưu notebook outputs như bằng chứng hosted thực tế nếu đã chạy.

Không có public notebook/W&B URL được tạo tự động trong tài liệu này. Local
validation records chỉ ghi `hosted_colab_verified=false`.

### Dùng source snapshot trước khi push GitHub

Source archive bàn giao nằm tại
`results/exp06/delivery/exp06_computation_source.zip`, kèm SHA256 trong
`delivery_status.json`. Archive chứa computation sources, renderer, config,
requirements và notebook; không cần GitHub commit chưa tồn tại để mô tả một
working tree chưa commit. Upload notebook vào Colab, thêm cell này trước section5,
chọn đúng archive đã đối chiếu checksum, rồi Run All notebook từ section5:

```python
from google.colab import files
files.upload()  # chọn exp06_computation_source.zip
import os, zipfile
from pathlib import Path
snapshot_root = Path("/content/TANGO_EXP06_snapshot")
if snapshot_root.exists():
    raise RuntimeError("Chọn một thư mục snapshot mới hoặc dùng checkout đã có.")
with zipfile.ZipFile("exp06_computation_source.zip") as archive:
    archive.extractall(snapshot_root)
os.environ["TANGO_PROJECT_ROOT"] = str(snapshot_root)
```

Giữ `REPO_URL` và `SOURCE_REF` rỗng khi dùng snapshot. Source fingerprint và
numerical package pins vẫn được kiểm tra. Dataset cache và results không nằm
trong archive nguồn; dùng download/cache/Drive như các cells phía dưới.

## Full, progress, resume và load_results trong Colab

Sau smoke, sửa **section 6**:

```python
EXECUTION_MODE = "full"
DATASETS = ("wine", "optdigits")
USE_GOOGLE_DRIVE = True
RESUME = True
RETRY_FAILED = False
ONLY_CONFIG = None
MAX_RUNS = None
WANDB_MODE = "offline"
```

Để `OUTPUT_DIR`/`CACHE_DIR` theo công thức của cell (đừng giữ biến output smoke
từ kernel cũ). Run All từ trên xuống; runner ghi progress từng configuration.
Artifacts mặc định ở `DRIVE_EXPERIMENT_ROOT/full`, cache ở
`DRIVE_EXPERIMENT_ROOT/data_cache`. Source/config/dataset/package fingerprint
khác thì runner từ chối dùng kết quả cũ; dùng đúng pinned source và numerical
versions hoặc chọn output mới.

Khi runtime reset: mở lại cùng notebook/commit, chạy setup, sửa lại section 6
giống lần đầu, mount cùng Drive ở section 7, giữ full output cũ và `RESUME=True`,
Run All. Không cần chạy lại Wine để tiếp tục Optdigits: đặt
`DATASETS=("optdigits",)`. Retry failed run: thêm `RETRY_FAILED=True` và
`ONLY_CONFIG="actual_config_id"`. Đọc failure trước retry; invalid toán học được
giữ nguyên, không tăng modes/đổi k/C.

Sau khi đủ evidence, đổi `EXECUTION_MODE="load_results"`, đặt `OUTPUT_DIR`
chính xác tới full artifacts, rồi Run All. Các cells dataset/EDA bỏ download;
runner xác minh evidence và tái sinh outputs. Không gọi trực tiếp rendering
module để bỏ qua provenance checks. Files artifact bị sửa/mất phải được xử lý
từ nguồn hợp lệ, không chỉnh manifest để hợp thức hóa.

Có thể chạy CLI từ Colab thay section 14, sau khi setup và mount:

```python
import subprocess, sys
subprocess.run([sys.executable, "-m", "experiments.exp06_new_datasets",
    "--mode", "full", "--output", str(OUTPUT_DIR), "--cache-dir", str(CACHE_DIR),
    "--datasets", "optdigits", "--wandb", "offline"], check=True)
```

## Artifact và provenance

Output chứa `manifest.json`, `selections.json`, `datasets/*.npz`,
`configurations/*.json`, `predictions/`, `figures/`, các CSV kết quả/diagnostics/
completion/failures, `summary.md` và W&B ledger. Dataset artifacts giữ raw/scaled
X, separate y, stable IDs và shared silhouette indices. Manifest giữ frozen
config, actual source fingerprint/commit info, dataset fingerprints/checksums,
environments và plan. Configuration record giữ seed/stage/parameters/status/
warnings/runtime/metrics/diagnostics/prediction hashes. Đọc output thực tế để
xác định tên tất cả exported tables/figures; không tạo metric cho pending runs.

Các bảng chính: `all_runs.csv`, `best_case_results.csv`, `label_free_results.csv`,
`parameter_selection_gap.csv`, `tango_diagnostics.csv`, `runtime_breakdown.csv`,
`failed_configurations.csv`, `search_completion.csv`. Figure filenames có caption
và được notebook hiển thị từ actual files. Source working tree chưa commit cần
source fingerprint, không chỉ commit hash. Rendering/docs có thể đổi mà không
đổi scientific cache key; scientific implementation/config/metrics/package đổi
thì cần nguồn cũ khớp hoặc output mới.

Protocol selection chỉ khóa sau khi toàn candidate group đã resolved; failed
hoặc pending làm group tiếp tục pending. Completed/invalid/failed/pending là các
trạng thái khác nhau. B khóa trước external scoring; A/B có thể chung prediction
mà không tạo thêm clustering run. Selected search-seed observation được tái sử
dụng ở repeats; không chọn seed hay tham số lại từ Stage 2.

## W&B offline, online và sync

`wandb_status.json` ghi thực trạng invocation và directory/ID của các tracking
runs. Offline logs vẫn phải giữ cùng artifacts. Không authentication thì giữ
offline; notebook chỉ gọi `wandb.login()` khi chọn online, không in API key.
Resume không tạo duplicate tracking cho record signature đã log. W&B project
mặc định của đồ án là `tango-reproduction`, group `EXP06-New-Dataset-Evaluation`;
override bằng `--wandb-project`/`--wandb-entity` hoặc configuration cell.

Đồng bộ sau khi đăng nhập, dùng đúng offline run path ghi trong ledger:

```powershell
.\.venv\Scripts\python.exe -m wandb login
.\.venv\Scripts\python.exe -m wandb sync results/exp06/full/wandb/offline-run-ACTUAL_RUN_DIRECTORY
```

Colab dùng cùng interpreter thay `!wandb` phụ thuộc PATH:

```python
import subprocess, sys
import wandb
wandb.login()
subprocess.run([sys.executable, "-m", "wandb", "sync",
    str(OUTPUT_DIR / "wandb" / "offline-run-ACTUAL_RUN_DIRECTORY")], check=True)
```

Thay placeholder bằng path thật từ `wandb_status.json` hoặc `wandb/` listing.
Không ghi đã synced chỉ vì có offline files; kiểm tra lệnh sync thành công và
run thật trên W&B. Public visibility/link cần được xác minh riêng.

## Kiểm chứng notebook và acceptance

Tạo notebook không thực thi, rồi kiểm tra cấu trúc hoặc fresh-kernel smoke:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_exp06_notebook
.\.venv\Scripts\python.exe -m scripts.validate_exp06_notebook --structure-only
.\.venv\Scripts\python.exe -m scripts.validate_exp06_notebook --mode smoke --output results/exp06/notebook_smoke --cache-dir data/exp06 --wandb offline
.\.venv\Scripts\python.exe -m scripts.validate_exp06_notebook --mode load_results --output results/exp06/full --destination results/exp06/notebook_full_review_validation
```

Validation lưu executed notebook, HTML, log, hashes và JSON evidence trong
destination, không ghi đè source notebook. Evidence ghi rõ local Jupyter fresh
kernel; không gọi đó là Google Colab execution. Chỉ claim full complete khi
full grid đã resolved, selected repeated runs đủ, metrics/predictions nhất quán
và final artifacts verified. Giữ audit methodology ở `exp06_paper_audit.md` và
content IEEE tạo từ actual outputs; các phần chưa chạy ghi pending/partial.
