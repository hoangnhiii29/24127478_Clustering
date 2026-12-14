# Google Colab: cấu hình có sẵn, Run All và lưu kết quả

Cả tám notebook trong `notebooks/` đã có cell A–E. **Không cần chèn cell thủ công.**
Mặc định chạy `fresh` + `smoke`, dùng W&B offline và giữ frozen scientific configs.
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
| `BUNDLE_ID`, `BUNDLE_SOURCE`, `BUNDLE_LOCATION` | Chỉ cần khi historical review |

EXP05A/B dùng labels khác nhau. Debug chỉ hỗ trợ fresh smoke.
Không sửa k grids, seeds, normalization hoặc evaluation để chạy nhanh hơn.

## Các bước đã tích hợp

- **A:** cấu hình ở đầu; đặt workflow/output trước shared setup.
- **B:** tìm/clone immutable source, mount Drive nếu chọn, kiểm fresh/resume.
- **Shared setup:** cài `requirements-colab.txt`, kiểm Python >=3.11/pinned versions,
  native thread policy và chuẩn bị exact data assets.
- **C:** fresh/resume bỏ qua bundle; historical review kiểm archive/manifest/producer chain.
- **D:** kiểm actual model import/source/environment và lưu session receipt.
- **Các cell thực nghiệm gốc:** gọi shared runners; code khoa học được giữ nguyên.
- **E:** đọc counts/tracking receipts, tìm actual offline `.wandb` binaries; không upload.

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
Resume giữ source pin, scope/stage, label, output root, cache và numerical environment
của run gốc, chỉ đổi `WORKFLOW="resume"`. EXP06 giữ `RUN_SCOPE="smoke"` hoặc `"full"`;
không đặt EXP06 mode thành `resume`. Các runner tiếp tục kiểm source/config/data identity.
Không chạy hai writers vào cùng output hoặc sửa fingerprint để nối Windows run trên Linux.

CLI validation adapter giữ `TANGO_WORKFLOW_MODE` được chọn rõ ràng, kể cả khi có cờ
execute; `TANGO_EXP06_MODE` vẫn là scope `smoke`/`full`. `TANGO_NOTEBOOK_CONFIG` từ
Cell A được chuyển nguyên vẹn. Run cũ khác source fingerprint cần exact producer
revision để resume; historical review dùng producer snapshot đã xác minh riêng.

## W&B và bằng chứng execution

W&B mặc định offline, project `tango-reproduction`, không cần login để chạy smoke.
Cell E hiển thị tracking receipts và actual binaries. Không xóa offline data.
Historical bundles giữ receipts nhưng không mang raw W&B directories; sync historical
runs cần original offline directories. Xác thực và sync runs chủ động sau khi kiểm outputs;
không ghi API key trong notebook. Chỉ ghi public URLs sau khi đã kiểm truy cập thật.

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
thứ tự controls và scientific code-cell equivalence. Không ghi đè source notebooks
hoặc historical outputs. Local checks không chứng nhận hosted Colab execution.
