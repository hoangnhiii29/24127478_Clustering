# Google Colab: cấu hình có sẵn, Run All và lưu kết quả

Cả tám notebook trong `notebooks/` đã có cell A–E. **Không cần chèn cell thủ công.**
Mặc định chạy `fresh` + `smoke`, dùng W&B `auto` và giữ frozen scientific configs.
Tracking mới, bảng cấu hình đủ tám notebook và hướng dẫn commit/source pin nằm ở
[fresh tracking campaign](wandb_tracking.md). Fresh dùng project
`tango_reproduction_final`; historical project/evidence giữ nguyên.
Local fresh-kernel Run All, hosted historical review và hosted fresh execution là
các loại evidence riêng. Chưa có verified hosted Colab execution hoặc public W&B URLs.

## Mở notebook và cấu hình

1. Commit/push notebook, `src/`, `scripts/`, `experiments/`, `configs/`,
   `references/` và `requirements-colab.txt` từ cùng revision.
2. Mở `.ipynb` trên Colab bằng upload hoặc **File → Open notebook → GitHub**.
   Lưu bản làm việc vào Drive nếu cần giữ outputs. Chọn CPU runtime.
3. Điền `SOURCE_REF` ở **Cell A** bằng SHA40 của commit đã push **chứa controls mới**.
   SHA cũ trước thay đổi này chưa có `src/notebook_controls.py`.
4. Giữ `EXPERIMENT` đã đặt sẵn. Chọn workflow/scope, label và storage ở Cell A.
5. Chọn **Runtime → Run all**. Nếu dependencies cần restart, restart rồi Run All từ A.

Upload riêng notebook vẫn cần cell setup lấy modules/configs từ đúng source checkout.
Colab yêu cầu immutable source pin, không dùng `main` hoặc SHA rút gọn.
Local dùng kernel `.venv`, có thể để `SOURCE_REF=""`; receipt ghi actual HEAD và dirty status.

| Field trong Cell A | Ý nghĩa |
|---|---|
| `WORKFLOW` | `fresh`, `resume`, `historical_review` |
| `RUN_SCOPE` | DEBUG: `smoke`; EXP01–04/06: `smoke`/`full`; EXP05A/B: `smoke`/`core`/`extended` |
| `BENCHMARK_STAGE` | EXP02: `reported` hoặc `grid` |
| `RUN_LABEL` | Tên cố định; fresh dùng tên mới, resume giữ tên gốc |
| `USE_DRIVE` | `True` để mount và giữ outputs/checkpoints trên Drive |
| `OUTPUT_ROOT` | Trống dùng default; có thể chọn root riêng |
| `WANDB_MODE` | `auto` (mặc định), `online`, `offline` hoặc `disabled` |
| `WANDB_PROJECT` | Trống: fresh dùng `tango_reproduction_final`, resume khôi phục project đã lưu; có thể điền project khác |
| `WANDB_ENTITY` | Trống: fresh dùng team `nhnhi2436-faculty-of-it-university-of-science-vnuhcm`, resume khôi phục entity gốc |
| `BUNDLE_ID`, `BUNDLE_SOURCE`, `BUNDLE_LOCATION` | Chỉ cần khi historical review |

EXP05A/B dùng labels khác nhau. Debug chỉ hỗ trợ fresh smoke.
Không sửa k grids, seeds, normalization hoặc evaluation để chạy nhanh hơn.

## Lỗi `Checkout directory exists`

Sau restart, thư mục làm việc có thể trở lại `/content`, trong khi checkout vẫn ở
`/content/TANGO_Project`. Bootstrap tìm lại `TANGO_CHECKOUT_DIR` (mặc định là đường
dẫn này) và kiểm `HEAD` đúng `SOURCE_REF` trước khi import helper.

Với notebook cũ đang mở trên Colab, thêm dòng dưới vào **Cell A**, sau `import os`,
và giữ nó trong cell để đường dẫn được đặt lại mỗi lần Run All:

```python
os.environ["TANGO_PROJECT_ROOT"] = "/content/TANGO_Project"
```

Chọn **Restart session → Run all**. Nếu clone ở nơi khác, dùng đường dẫn thực tế.
Nếu báo thiếu `src/model.py` hoặc `requirements-colab.txt`, kiểm tra lại nội dung
checkout. Nếu báo `Checkout differs from SOURCE_REF`, cập nhật checkout về đúng
commit đã push; thay `SOURCE_REF` không tự chuyển revision của checkout hiện có.

## Lỗi `Restart runtime: imported packages differ`

`pip` có thể đã cài đúng phiên bản trên đĩa trong khi kernel vẫn giữ phiên bản cũ
trong RAM. Colab cũng có thể nạp sẵn thư viện trước cell đầu tiên. Thông báo setup
liệt kê từng package cùng phiên bản `imported`, `installed` và `require` để xác định
chính xác gói lệch phiên bản. Xem [giải thích của Colab](https://github.com/googlecolab/colabtools/issues/5197).

1. Sau khi cài dependencies xong, chọn **Runtime → Restart session** (một số giao diện
   ghi **Restart runtime**), giữ nguyên VM và các file đã cài.
2. Chọn **Runtime → Run all** để chạy lại từ Cell A với cấu hình đã chọn.
   Chỉ chạy lại shared setup không xóa module cũ khỏi RAM.
3. Nếu vẫn lỗi, giữ lại danh sách phiên bản trong thông báo mới để kiểm tra.
   Không bỏ version check hoặc reload NumPy/SciPy trong kernel đang chạy.

`requirements-colab.txt` chỉ pin dependencies thực nghiệm, giữ nguyên numerical
versions và W&B; Colab quản lý Jupyter/kernel của nó. Các gói `ipykernel`, `nbformat`,
`nbclient`, `nbconvert` vẫn được pin cho công cụ local trong `requirements.txt`.
Nếu đã có output thực nghiệm, chọn resume với cấu hình tương thích hoặc label mới
cho fresh; giữ lại kết quả và tracking records hiện có.

## Các bước đã tích hợp

- **A:** cấu hình ở đầu; đặt workflow/output trước shared setup.
- **B:** tìm/clone immutable source, mount Drive nếu chọn, kiểm fresh/resume.
- **Shared setup:** cài `requirements-colab.txt`, kiểm Python >=3.11/pinned versions,
  native thread policy và chuẩn bị exact data assets.
- **C:** fresh/resume bỏ qua bundle; historical review kiểm archive/manifest/producer chain.
- **D:** tự cấu hình W&B, kiểm actual model import/source/environment và lưu session receipt.
- **Các cell thực nghiệm gốc:** gọi shared runners; code khoa học được giữ nguyên.
- **E:** hiển thị tracking mode, counts/receipts và `.wandb` binaries; không upload lại run cũ.

Helpers nằm trong `src/notebook_controls.py`; templates trong
`scripts/notebook_control_cells.py`. Builders tái tạo cả controls.
Local validation tools có thể truyền `TANGO_NOTEBOOK_CONFIG` dạng JSON; sử dụng
tương tác chỉ cần sửa các trường đầu Cell A.

## Fresh execution và datasets

Fresh smoke không cần historical bundles. EXP01–04 chuẩn bị 20 data assets ở fixed
upstream revision và kiểm checksums; không tải thuật toán tác giả. EXP05 sinh dữ liệu
từ frozen configs. EXP06 dùng Wine 178×13 và full Optdigits 5.620×64 (`.tra` + `.tes`),
không thay bằng sklearn digits 1.797 mẫu. Xem [dataset provenance](dataset_and_baseline_provenance.md).

Bước chuẩn bị dữ liệu xác minh cache bằng SHA256 registry, Git blob hash và source
revision cố định trước khi tải. Cache/provenance hợp lệ được giữ nguyên; chỉ tải
payload hoặc source metadata còn thiếu. Cache bị sửa đổi bị từ chối và được bảo toàn.

Full/Core/Extended là lựa chọn rõ ràng trong Cell A. Smoke kiểm pipeline, không thay
final scientific evidence. Xem [scope và limitations](results_and_limitations.md)
trước khi diễn giải failures/invalid/unavailable records hoặc so sánh với paper.

## Historical review

Chọn `WORKFLOW="historical_review"`; cấu hình file upload/Drive path hoặc direct HTTPS
URL thật trong Cell A. Tám bundles hiện có index/checksums, chưa có published URLs
(`download_url=null`). Fresh execution không phụ thuộc việc publish bundles.

| Notebook | Bundle ID |
|---|---|
| 01 | `exp01_full` |
| 02 | `exp02_reported` hoặc `exp02_grid` |
| 03 | `exp03_full` |
| 04 | `exp04_full` |
| 05a / 05b | `exp05_core` hoặc `exp05_extended` |
| 06 | `exp06_full` |
| 00 debug | Không dùng bundle |

Cell C kiểm checksum trước extraction, manifest anchor từ
[bundle index](../reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json), rồi strict
producer/config/data/artifact validation. Existing extraction được kiểm lại;
không merge/overwrite hoặc sửa manifests để cấp trust. Producer source chỉ được đọc,
không import vào execution. EXP03/04 historical review chọn full bundles qua controls;
frozen scientific configs và historical artifacts được giữ nguyên.

EXP01–04 chỉ chuẩn bị datasets được records của bundle đã chọn tham chiếu tại Cell C.
Khi bundle, datasets và provenance đã có và hợp lệ, review không cần GitHub API.
Nếu thiếu tài nguyên và mất mạng, lỗi chỉ rõ tài nguyên cần khôi phục; không thay
checksums hoặc nới source/provenance validation để tiếp tục.

Cần actual rows/figures và provenance valid. Pending/withheld hoặc exit0 khi thiếu
artifacts không chứng minh scientific review thành công. Historical review không
chứng minh đã chạy lại full fits trên Colab.

## Lưu trữ và resume

Default Colab output là `/content/tango_runs/<RUN_LABEL>`; với Drive là
`/content/drive/MyDrive/TANGO/colab_runs/<RUN_LABEL>`. Local mặc định
`results/colab_runs/<RUN_LABEL>`. Tracking/session receipts có thư mục riêng dưới
cùng storage root. `/content` là tạm; lưu executed notebook và artifacts trước khi rời VM.

Fresh output đã tồn tại sẽ bị từ chối, không xóa hoặc ghi đè kết quả.
Chọn `OUTPUT_ROOT` mới cho từng campaign, tách khỏi historical outputs. Result
cache chỉ tìm trong root campaign này; Reported→Grid có thể tái sử dụng kết quả
hợp lệ và sẽ được track rõ là cached. Dataset cache vẫn giữ cơ chế kiểm chứng cũ.
Resume giữ source pin, scope/stage, label, output root, cache và numerical environment
của run gốc, chỉ đổi `WORKFLOW="resume"`. EXP06 giữ `RUN_SCOPE="smoke"` hoặc `"full"`;
không đặt EXP06 mode thành `resume`. Các runner tiếp tục kiểm source/config/data identity.
Không chạy hai writers vào cùng output hoặc sửa fingerprint để nối Windows run trên Linux.
Source-dependent fingerprints/config IDs mới được chấp thuận cho tracking
refactor; công thức và strict guards không đổi. Checkpoint cũ dùng đúng revision
cũ, checkpoint mới dùng revision mới. Project/entity của resume được phục hồi từ
destination/receipts; legacy thiếu thông tin phải điền rõ destination gốc.

CLI validation adapter giữ `TANGO_WORKFLOW_MODE` được chọn rõ ràng, kể cả khi có cờ
execute; `TANGO_EXP06_MODE` vẫn là scope `smoke`/`full`. `TANGO_NOTEBOOK_CONFIG` từ
Cell A được chuyển nguyên vẹn. Run cũ khác source fingerprint cần exact producer
revision để resume; historical review dùng producer snapshot đã xác minh riêng.

## W&B và bằng chứng execution

Thiết lập một lần trong tài khoản Colab: mở **Secrets** (biểu tượng chìa khóa),
thêm `WANDB_API_KEY` và bật **Notebook access** cho từng notebook cần dùng.
Giữ `WANDB_MODE="auto"` tại Cell A, chọn `WANDB_PROJECT` và `WANDB_ENTITY`
(team slug; để trống dùng defaults fresh hoặc destination resume đã lưu), rồi **Run all**.
Không cần thêm cell login/init/sync thủ công. Với local Jupyter, đặt API key
qua biến môi trường thay vì ghi vào notebook.

Cell D đọc key từ environment hoặc Colab Secrets sau khi đã cài dependencies.
Một tiến trình riêng kiểm tra xác thực, giới hạn tổng thời gian 20 giây; không
in key hay lưu key vào receipt. Xác thực thành công chọn online; thiếu key,
không cấp quyền Secrets, key không hợp lệ hoặc mất mạng chọn offline và vẫn
chạy thực nghiệm. `online` cũng fallback offline nếu không xác thực được.
`offline`/`disabled` không đọc Secrets hoặc kiểm tra xác thực. Nếu online init
thất bại sau bước kiểm tra, runner thử ghi offline; lỗi tracking không xóa checkpoints.

Project/entity và chế độ thực tế được truyền tự động cho EXP01–06 và debug.
Giữ nguyên cách ghi kết quả hiện có: EXP01–04 log từng configuration sau khi có
record; EXP05 log theo study sau khi chạy, EXP06 log theo batch khi runner kết thúc.
Metadata có ngay lúc init; ledger bỏ qua tracking observations đã hoàn tất khi
resume. Study snapshots mới chỉ được tạo khi nội dung kết quả thay đổi. Run offline
bị ngắt sau init được giữ nguyên để phục hồi, không tự tạo run trùng; xem giới hạn
và quy trình recovery trong [tracking guide](wandb_tracking.md#authentication-offline-behavior-and-recovery-limits).
Đây không phải progress streaming trong từng phép fit. Cell E hiển thị chế độ
đã chọn, tracking receipts, URL do SDK trả về nếu có, và actual binaries.
URL online không tự chứng minh quyền truy cập public. Không xóa offline data;
đặt `USE_DRIVE=True` để giữ outputs và tracking qua các phiên Colab.

Automation áp dụng cho các lần chạy mới; không tự upload lại lịch sử. Historical
review không lấy Secrets hoặc liên hệ W&B. Historical bundles giữ receipts nhưng
không mang raw W&B directories; sync historical runs cần original offline directories.
Nếu cần đưa một run offline lên sau này, dùng `wandb sync` với đúng thư mục gốc.

Cell D tạo `session_setup_only` receipt, chưa chứng nhận notebook đã Run All.
Lưu bản `.ipynb` có outputs và ghi đúng loại thao tác: local fresh-kernel execution,
hosted fresh smoke/full hoặc hosted historical review. Source-opening URL không thay
executed notebook sharing URL.

Kiểm local:

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_notebook_controls
```

Executed notebooks, HTML, logs và validation hashes nằm trong thư mục evidence mới
dưới `results/notebook_controls_validation/`. `--structure-only` kiểm schema, syntax,
thứ tự controls và tương đương logic khoa học, chỉ cho phép các thay đổi wiring W&B
đã liệt kê rõ trong validator. Validation ép W&B offline để không upload thử nghiệm.
Không ghi đè source notebooks
hoặc historical outputs. Local checks không chứng nhận hosted Colab execution.
