# Chạy lại EXP01–EXP04 bằng PowerShell

Chạy tại thư mục root của repository. Dùng interpreter `.venv`, không cài vào
Python global. Môi trường hiện tại đã có đầy đủ dependency. Khi thiết lập máy mới:

```powershell
uv venv --python 3.11.14 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -V
```

Có thể kích hoạt bằng `.\.venv\Scripts\Activate.ps1`; các lệnh dưới không cần
kích hoạt và vẫn luôn dùng đúng interpreter. Freeze hiện tại dành cho Windows.

Chuẩn bị đúng 20 data assets và kiểm thử:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_datasets
.\.venv\Scripts\python.exe -m pytest tests -q
```

Downloader chỉ đọc thư mục Datasets của commit
`8ce4d380293b29853f4e4cbb13679e8e1f6722aa`, kiểm tra Git blob SHA1 và SHA256.
Files khác checksum được giữ nguyên và báo lỗi. Không đọc mã thuật toán gốc.
Đặc trưng MNIST/Umist AE là assets gốc; không cần huấn luyện AE mới.

Bốn smoke tests dưới tạo thư mục mới. Nếu tên đã tồn tại, dùng tên khác hoặc
`--mode resume`. Smoke là kiểm tra pipeline, không phải kết quả full.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp01_synthetic --mode smoke --output results/reproduction/my_exp01_smoke
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode smoke --stage reported --output results/reproduction/my_exp02_smoke
.\.venv\Scripts\python.exe -m experiments.exp03_sensitivity --mode smoke --output results/reproduction/my_exp03_smoke
.\.venv\Scripts\python.exe -m experiments.exp04_ablation --mode smoke --output results/reproduction/my_exp04_smoke
```

Chạy đầy đủ phạm vi đã định nghĩa, theo thứ tự. EXP02 reported phải được xem xét
trước grid: đọc `paper_vs_reproduction.csv`, warnings và failures, điều tra sai
lệch lớn. Tên thư mục `my_*` là cho lần chạy mới của bạn.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp01_synthetic --mode full --output results/reproduction/my_exp01_full
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode full --stage reported --output results/reproduction/my_exp02_reported
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode full --stage grid --output results/reproduction/my_exp02_grid
.\.venv\Scripts\python.exe -m experiments.exp03_sensitivity --mode full --output results/reproduction/my_exp03_full
.\.venv\Scripts\python.exe -m experiments.exp04_ablation --mode full --output results/reproduction/my_exp04_full
```

`full` giữ đủ dataset, k=2..100 và protocol gốc, nhưng chưa thể chạy các baseline
được ghi unavailable. Các phương pháp đó có scope record chứa nguyên grid, không
phải một configuration đã chạy. CPF presets/USPEC endpoints chưa xác định được
thì giữ UNRESOLVED; không tự dựng grid giả. Vì vậy full execution mode không có
nghĩa FULL_REPRODUCTION. `manifest.json` ghi riêng mức tái lập thật.

Để chia thời gian tính toán mà không giảm grid, thêm
`--time-budget-seconds 600` hoặc `--max-configurations 100`; cấu hình chưa tính
vẫn có trạng thái pending. Một fit đang chạy được phép hoàn thành; time budget
được kiểm tra trước fit tiếp theo. Native thread pools giới hạn một thread.
Mỗi output chỉ có một process ghi; lock tránh chạy trùng thư mục.

Resume checkpoint có sẵn trong phiên làm việc này:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode resume --output results/reproduction/exp02_grid
.\.venv\Scripts\python.exe -m experiments.exp03_sensitivity --mode resume --output results/reproduction/exp03_full
.\.venv\Scripts\python.exe -m experiments.exp04_ablation --mode resume --output results/reproduction/exp04_full --retry-failed
```

Không thêm giới hạn thời gian nếu muốn tiếp tục đến hết các cấu hình khả thi.
`--retry-failed` thử lại lỗi; không tự đổi k, số cụm hoặc công thức. Khi code,
package hoặc dữ liệu thay đổi làm fingerprint khác, runner yêu cầu thư mục mới,
giữ nguyên kết quả cũ. Kết quả hoàn thành được dùng lại giữa EXP02/03/04 chỉ khi
mọi input, hash, seed, parameter và implementation giống nhau; runtime có ghi
nguồn của lần tính ban đầu. TANGO-b được ghi approximate, TANGO-c không ép số cụm.
Ở TANGO-a, mỗi điểm là một affinity vertex và không có bước tìm mode. Vì vậy
`n_modes` thô là số singleton vertices; bảng ablation ghi thêm
`n_affinity_vertices`, `n_detected_modes=NA` và giải thích ý nghĩa để tránh coi
đây là số mode đã phát hiện.

Kiểm tra provenance và mở notebook:

```powershell
.\.venv\Scripts\python.exe -m experiments.exp01_synthetic --output results/reproduction/exp01_full --validate-only
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --output results/reproduction/exp02_reported --validate-only
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --output results/reproduction/exp02_grid --validate-only
.\.venv\Scripts\python.exe -m experiments.exp03_sensitivity --output results/reproduction/exp03_full --validate-only
.\.venv\Scripts\python.exe -m experiments.exp04_ablation --output results/reproduction/exp04_full --validate-only
.\.venv\Scripts\python.exe -m scripts.validate_reproduction_notebooks
.\.venv\Scripts\python.exe -m jupyterlab notebooks/01_synthetic_datasets.ipynb
.\.venv\Scripts\python.exe -m jupyterlab notebooks/02_real_world_benchmark.ipynb
.\.venv\Scripts\python.exe -m jupyterlab notebooks/03_parameter_sensitivity.ipynb
.\.venv\Scripts\python.exe -m jupyterlab notebooks/04_original_ablation.ipynb
```

Trong mỗi run, xem `manifest.json`, `results.csv`, `configurations/`,
`predictions/`, `diagnostics/`, các PNG/PDF và CSV chuyên biệt. Bảng paper dùng
raw scores trong `references/`, số phần trăm chỉ ở presentation/comparison;
signed/absolute difference là percentage points, relative error là phần trăm.
Không điền paper score vào ô kết quả chưa chạy.

W&B mặc định disabled. Có thể dùng `--wandb offline` với runner để ghi từng fit,
hoặc track toàn bộ bảng checkpoint sau khi chạy, mỗi manifest thành một run
trong group EXP01/02/03/04. Offline không cần credentials:

```powershell
.\.venv\Scripts\python.exe -m scripts.log_reproduction_wandb results/reproduction/exp01_full results/reproduction/exp02_reported results/reproduction/exp02_grid results/reproduction/exp03_full results/reproduction/exp04_full --mode offline
```

Logs nằm trong `results/reproduction_tracking/wandb/`. Khi đã cấu hình account và
project của bạn, đồng bộ từng thư mục `offline-run-*` thực sự được tạo:

```powershell
.\.venv\Scripts\wandb.exe login
.\.venv\Scripts\wandb.exe sync --project TEN_PROJECT --entity TEN_ENTITY results/reproduction_tracking/wandb/offline-run-THAY_BANG_TEN_THUC_TE
```

Có thể chạy trực tiếp `--wandb online --wandb-project TEN_PROJECT
--wandb-entity TEN_ENTITY`. Không hard-code API key hoặc ghi credentials vào Git;
không thay visibility. [W&B SDK](https://github.com/wandb/wandb/blob/main/wandb/env.py)
cung cấp biến môi trường cho thư mục config/cache/data; helper dùng thư mục local
cho các vị trí này. Online/sync gửi metrics và metadata lên project được chỉ định;
phiên hiện tại chỉ kiểm tra offline. Nền tảng hosted là Google Colab theo quyết
định đã được giảng viên xác nhận; chưa có link Colab public hoặc hosted execution
đã xác minh. Chỉ điền link thật sau khi đã thực sự kiểm tra.

Để chạy trên Google Colab, mở notebook `.ipynb`, đưa toàn bộ checkout cùng các
artifacts cần xem vào runtime và cấu hình `TANGO_PROJECT_ROOT` hoặc chuyển cwd
về project root. Cell môi trường dùng `requirements-colab.txt` cho Linux;
không dùng Windows freeze. Sau khi thiết lập môi trường, Restart Runtime nếu
cần và Run All. Mỗi notebook có configuration riêng và Markdown giải thích;
default review không chạy grid đầy đủ. Thiếu/sai provenance giữ trạng thái
pending/invalid. W&B offline không cần tài khoản; online/sync cần project/entity
thật. Xem [hồ sơ chuyển đổi](notebook_platform_migration.md) để phân biệt kiểm
tra local fresh-kernel và bằng chứng Colab.

Tiếp tục toàn bộ cấu hình khả thi mà không giữ notebook mở:

```powershell
.\.venv\Scripts\python.exe -m scripts.continue_reproduction
```

Helper lần lượt resume EXP02 grid, EXP03 và EXP04, kiểm tra provenance, chạy sạch
notebooks, ghi W&B offline và cập nhật báo cáo. Mỗi bước có stdout/stderr log và
PID trong `results/reproduction_continuation/<timestamp_pid>/state.json`.
Helper không đổi code hoặc protocol. Nó dừng khi source/data không còn tương
thích hoặc command trả lỗi, giữ nguyên mọi checkpoint đã hoàn thành. Nếu muốn
chạy ẩn trên Windows, sau khi các runner hiện tại đã dừng:

```powershell
$tangoPython = (Resolve-Path .venv\Scripts\python.exe).Path
$tangoContinuation = Start-Process -FilePath $tangoPython -ArgumentList @('-m', 'scripts.continue_reproduction') -WorkingDirectory (Get-Location).Path -WindowStyle Hidden -PassThru
$tangoContinuation.Id
```

Không chạy hai continuation cùng lúc. Các directory locks chặn việc ghi trùng.
Các grid lớn có thể mất nhiều giờ: isolet1234 ở k=48 đã đo khoảng 87 giây chỉ
cho một TANGO fit trong Stage A. Theo dõi state/logs và các manifest để biết
số lượng cập nhật; bảng trong báo cáo là snapshot có timestamp. Các baseline
unavailable vẫn cần công việc tích hợp khoa học riêng, không được helper tự thay
bằng thuật toán khác.
