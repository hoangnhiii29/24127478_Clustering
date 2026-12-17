# TANGO Clustering — Independent Implementation

Cài đặt độc lập **TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization** cho đồ án Phân cụm và ứng dụng. Thuật toán được xây từ công thức và pseudocode trong [bài báo gốc](paper/TANGO.pdf), bằng Python, NumPy, SciPy và scikit-learn. Core của nhóm không sao chép hoặc import implementation TANGO của tác giả; EXP07 gọi reference code trong subprocess riêng để đối chiếu.

Giảng viên đã chấp thuận **Jupyter Notebook + Google Colab** thay Marimo/Molab; xem [quyết định nền tảng](AGENTS.md). Các module dùng chung nằm trong `src/`, runners nằm trong `experiments/`. W&B hỗ trợ offline khi chưa xác thực.

## Thông tin nộp bài

Đồ án được thực hiện bởi sinh viên Nguyễn Hoàng Nhi - MSSV: 24127478 - Nhóm 53.

| Thông tin | Trạng thái |
|---|---|
| Họ tên / MSSV / lớp | Nguyễn Hoàng Nhi - 24127478 - 24KHMT1 |
| Báo cáo IEEE `Report.pdf` | Chưa có; yêu cầu 10–15 trang, không kể references/phụ lục |
| W&B project công khai | Chưa có URL public được xác minh |
| Google Colab | Chưa xác minh hosted execution; local Run All là evidence riêng |
| Source SHA phát hành | Cần chốt commit đã review và thực sự push; HEAD cũ không đại diện working tree hiện tại |
| Artifact bundles | 8 bundles đã có checksum; chưa upload, các `download_url` còn `null` |

## Thực nghiệm

| Study | Notebook | Vai trò / phạm vi | Google Colab | W&B |
|---|---|---|---|---|
| EXP01 | [Synthetic datasets](notebooks/01_synthetic_datasets.ipynb) | Core reproduction; approximate Figure 4 | Chưa có link/hosted evidence | Offline; chưa có public run URL |
| EXP02 | [Benchmark](notebooks/02_real_world_benchmark.ipynb) | Core reproduction; partial TANGO/KNN-SC comparison | Chưa có link/hosted evidence | Offline receipts; một số historical fit manifests ghi disabled |
| EXP03 | [Parameter sensitivity](notebooks/03_parameter_sensitivity.ipynb) | Additional reproduction; TANGO sensitivity | Chưa có link/hosted evidence | Offline; chưa có public run URL |
| EXP04 | [Original ablation](notebooks/04_original_ablation.ipynb) | Controlled approximate reconstruction | Chưa có link/hosted evidence | Offline; chưa có public run URL |
| EXP05A | [Dependency weighting](notebooks/05a_dependency_weighting.ipynb) | Custom ablation | Chưa có link/hosted evidence | Offline; chưa sync |
| EXP05B | [Density weighting](notebooks/05b_density_weighting.ipynb) | Custom ablation | Chưa có link/hosted evidence | Offline; chưa sync |
| EXP06 | [New datasets](notebooks/06_new_dataset_evaluation.ipynb) | Wine và full UCI Optdigits | Chưa có link/hosted evidence | Offline; chưa sync |
| EXP07 | [Official comparison](notebooks/07_official_implementation_comparison.ipynb) | Paper / official commit / independent core; controlled và optional native protocol | Chưa có link/hosted evidence | Auto/offline; xem receipts của từng run |

[Debug notebook](notebooks/00_algorithm_debug.ipynb) giải thích pipeline và mathematical invariants; đây là supplementary demonstration, không phải main reproduction experiment. Scope trên là phạm vi bản nộp đề xuất, chưa phải xác nhận giảng viên chấp thuận baseline coverage hiện có.

Đọc [kết quả và giới hạn](docs/results_and_limitations.md), [EXP05 findings](docs/exp05_findings.md) và [EXP06 findings](docs/exp06_findings.md). Giữ nguyên negative results, q<K, invalid/unavailable cases và sai lệch so với paper. Không tuyên bố full-paper reproduction hoặc superiority trước chín baselines chưa triển khai.

## Cài đặt và chạy

Môi trường đã dùng là Python 3.11.14. Notebook setup yêu cầu Python >=3.11 và các numerical pins. Windows dùng snapshot `requirements.txt`; Google Colab/Linux dùng **`requirements-colab.txt`**, không cài Windows-only `pywinpty`.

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

[Hướng dẫn chạy EXP01–04](docs/reproduction_execution.md), [EXP05](docs/exp05_reproducibility.md), [EXP06](docs/exp06_reproducibility.md) và [Google Colab từng bước](docs/google_colab_setup_guide.md) phân biệt ba workflows:

- `historical_review`: đọc artifacts cùng producer source đã kiểm hash; không fit và không import producer code.
- `fresh`: chạy checkout hiện tại, giữ frozen protocol, tạo output mới.
- `resume`: chỉ tiếp tục run tương thích source/config/data/numerical environment; không sửa fingerprint để nối run khác nền tảng.

Notebook đã có sẵn các cell A–E và mặc định **fresh smoke** với W&B `auto`. Mở/upload `.ipynb`, điền `SOURCE_REF` bằng SHA40 đã push chứa notebook/helper hiện tại, chọn scope/storage ở Cell A rồi Run All; không cần chèn cell thủ công. Giữ `EXPERIMENT` đã đặt sẵn, dùng `RUN_LABEL` mới cho fresh hoặc giữ label/scope/stage gốc khi resume. Seeds, grids và logic khoa học được giữ nguyên.

Fresh tracking mặc định dùng `tango_reproduction_final`, với tên/group/tags/job type có ngay lúc init. Xem [tracking guide và bảng chạy tám notebooks](docs/wandb_tracking.md) cùng [post-change validation](docs/wandb_tracking_validation.md). Resume giữ destination đã lưu và đúng source revision; project `tango_reproduction` cùng evidence cũ được bảo toàn.

Để tự gửi kết quả lên W&B, thêm `WANDB_API_KEY` vào **Colab Secrets** và bật **Notebook access** cho từng notebook. Chọn `WANDB_PROJECT`/`WANDB_ENTITY` tại Cell A. Cell D tự xác thực và truyền cấu hình cho runner; thiếu key hoặc không kết nối được thì ghi offline. Historical review không upload, các run cũ không tự sync lại. Xem [hướng dẫn W&B tự động](docs/google_colab_setup_guide.md#wb-và-bằng-chứng-execution).

Chọn `WORKFLOW="historical_review"` và bundle tương ứng ở Cell A để đọc lại kết quả; EXP03/04 dùng full historical bundles. Thiếu artifacts/trust chain thì withholding là hành vi bảo vệ, **không phải successful scientific-result review**. Kiểm local bằng `python -m scripts.validate_notebook_controls`; executed notebooks/logs/HTML và scientific outputs được lưu trong thư mục evidence mới, tách khỏi source và historical results.

## EXP07 — đối chiếu implementation chính thức

[Notebook EXP07](notebooks/07_official_implementation_comparison.ipynb) và [hướng dẫn tái lập](docs/exp07_reproducibility.md) bổ sung so sánh ba nguồn, prediction agreement, deviations, runtime eligibility, figures, W&B và checkpoint/resume. Reference source là [SWJTU-ML/TANGO_code](https://github.com/SWJTU-ML/TANGO_code), commit `8ce4d380293b29853f4e4cbb13679e8e1f6722aa`. Adapter đọc committed Git objects trong subprocess riêng; giữ nguyên dirty checkout `D:\TANGO_code`, independent core và kết quả EXP01–EXP06.

```powershell
.\.venv\Scripts\python.exe -B -m experiments.exp07_official_implementation_comparison --mode smoke --output results/exp07/my_smoke --official-repo D:\TANGO_code --wandb offline
# Giữ nguyên settings/output; thêm --resume để tiếp tục configurations hợp lệ.
```

Mặc định smoke dùng wdbc/heartEW, seed 42 và controlled Min-Max float64. Full chọn `--mode full` và output mới cho 16 datasets tại k Table 2; không tự khởi chạy full grid. Optional native raw float32 khác preprocessing paper. Colab: dùng controls riêng trong notebook EXP07, điền published `SOURCE_REF`, chọn Drive nếu cần persist, rồi Run All. Bằng chứng local và hosted vẫn được phân biệt; không có URL được tạo giả.

## Dữ liệu và artifacts

EXP01–04 tải đúng data assets tại upstream revision cố định, không tải thuật toán tác giả:

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_datasets
```

Nguồn, checksum và baseline availability: [dataset/baseline provenance](docs/dataset_and_baseline_provenance.md), [dataset manifest](references/dataset_manifest.csv). EXP05 sinh dữ liệu theo frozen configs. EXP06 dùng Wine 178×13 và full Optdigits 5.620×64 (`.tra` + `.tes`), không thay bằng sklearn digits.

[Kết quả chọn cho bản nộp](results/submission/README.md) gồm bảng/hình nguyên bản và source map có SHA256. Đây là bản xuất để đọc báo cáo, không phải complete runnable artifact bundle.

[Bundle index](reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json) và tám inventories định danh complete records, predictions, saved datasets, producer sources và checksums. Tám bundles tổng 340,05 MiB đang local; cần publish Release assets/direct HTTPS URLs trước khi người chấm tải và review từ runtime sạch. Giữ checksum được công bố độc lập với nơi host. Không mặc định local-only files hoặc downloaded caches có trong Git clone.

## Kiểm thử

Core tests không cần các historical bundles:

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests -q --ignore=tests/test_exp06_historical_provenance.py
```

Real-bundle integration tests cần giải nén **EXP06 full, EXP05 Core và Extended**, kèm exact producer trees, vào canonical project-relative paths từ bundle inventories trước khi chạy module đó. Module không tự bỏ qua khi thiếu dữ liệu. Trên local workspace có legacy tests chỉ được giữ riêng, dùng public test allowlist để kiểm đúng bộ nộp bài.

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_exp06_historical_provenance.py -q
```

Xem [thiết kế thuật toán](docs/algorithm_design.md), [implementation decisions](docs/implementation_notes.md), [EXP05 audit](docs/exp05_paper_audit.md) và [EXP06 audit](docs/exp06_paper_audit.md). Local test/kernel evidence không chứng nhận Google Colab hoặc W&B public visibility.

## Liêm chính và phần còn thiếu

Có AI hỗ trợ code/tài liệu; sinh viên cần tự kiểm chứng và giải thích mọi thành phần khi vấn đáp. EXP07 cung cấp đối chiếu author implementation ở pinned commit, tách khỏi core của nhóm, giữ source/data provenance và rescoring chung. Phạm vi đã thực sự chạy, smoke evidence và giới hạn được ghi trong [tài liệu EXP07](docs/exp07_reproducibility.md); implementation-ready không đồng nghĩa đã chạy full 16 datasets hay xác minh hosted execution.

Bản nộp còn cần `Report.pdf`, public Colab/W&B links, artifact publication và phân tích EXP07 được sinh viên kiểm chứng theo phạm vi thực sự đã chạy. Không có liên kết hoặc bằng chứng hosted được tạo giả.

## Trích dẫn

Haowen Ma, Zhiguo Long, Hua Meng. *TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization*. ICML 2025, PMLR 267:42062–42080. [Paper page](https://proceedings.mlr.press/v267/ma25n.html), [PDF](paper/TANGO.pdf).
