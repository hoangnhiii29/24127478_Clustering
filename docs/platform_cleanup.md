# Dọn thành phần nền tảng notebook cũ

Ngày cập nhật: 14/12/2026 (Asia/Saigon).

Repository sử dụng Jupyter Notebook `.ipynb` và Google Colab theo quyết định
đã được xác nhận trong `AGENTS.md`. Đợt dọn này loại các thành phần riêng của
nền tảng trước, sau khi notebook thay thế đã vượt qua kiểm tra tương đương và
Run All. Không thay thuật toán, thiết kế, hyperparameters, random seeds, dữ liệu,
phương pháp đánh giá hoặc các kết quả khoa học đã lưu.

## Phạm vi dọn

- Xóa session cache của sáu notebook cũ trong `notebooks/`.
- Gỡ package, CLI và các dependency chỉ phục vụ nền tảng cũ khỏi `.venv` và
  `requirements.txt`; giữ các dependency dùng chung của Jupyter, W&B và thư viện số.
- Bỏ các quy tắc ignore/lọc cache cũ và việc thu thập phiên bản nền tảng không dùng.
- Bỏ script đối chiếu chuyển đổi chạy một lần; giữ lại kết quả đối chiếu đã xác minh.
- Xóa ba thư mục export cũ `results/reproduction_notebook_validation_empty/`,
  `results/reproduction_notebook_validation_full/`,
  `results/reproduction_notebook_validation_smoke/` và sáu thư mục
  `results/exp05_notebook_validation_core/`, `results/exp05_notebook_validation_empty/`,
  `results/exp05_notebook_validation_execution/`, `results/exp05_notebook_validation_extended/`,
  `results/exp05_notebook_validation_smoke/`, `results/exp05_notebook_validation_verified/`.
- Cập nhật hướng dẫn và report generators để chỉ dùng validator Jupyter hiện hành.

Các dự đoán, metrics, checkpoint/config, figure khoa học và W&B offline runs vẫn
được giữ nguyên. Không xóa archive `results/notebook_platform_migration/legacy_notebooks.zip`
hoặc các JSON chứng minh tương đương. Những nội dung ghi nhận quyết định đổi nền
tảng trong `AGENTS.md` và rubric gốc vẫn được giữ. Snapshot nguồn cần để kiểm tra
provenance và tiếp tục checkpoint cũ là bằng chứng reproducibility, được quản lý
riêng với nguồn hiện hành; không sửa bytes của nguồn frozen đang được sử dụng.

## Giữ provenance khi dọn metadata

Danh sách package trong `src/experiment_store.py` trước đây có trường phiên
bản của nền tảng đã bỏ. Xóa trường này không thay công thức TANGO, tham số hoặc
phép đánh giá, nhưng file nằm trong fingerprint nguồn tính theo từng byte nên
hash của checkout hiện tại thay đổi. Các manifest kết quả cũ được giữ nguyên;
không thay hash đã ghi và không nới kiểm tra để coi nguồn mới là nguồn cũ.

Trước khi sửa metadata, helper `scripts/preserve_result_source.py` đã xác minh
đúng nguồn đối chiếu với manifest Core và lưu snapshot tại:

`results/source_snapshots/87980623f2c72f4a60777ce566f743cc49d84c79017bd4791d2246727e881572/`

Snapshot chứa đúng source bytes, các config và manifest kiểm kê SHA256. Khi
EXP05 chỉ review artifacts, bootstrap chọn snapshot tương ứng fingerprint của
run, kiểm tra mọi file nguồn/config và phiên bản NumPy/SciPy/scikit-learn, rồi
in review root thực tế trước khi import. `load_bundle` gốc vẫn kiểm tra source,
config và kết quả như trước. Snapshot hỏng hoặc không khớp không được công nhận;
thiếu snapshot thì loader hiện hành vẫn báo source mismatch. Kernel phải được
khởi động lại trước khi đổi sang nguồn review khác, tránh trộn module đã import.

Yêu cầu thực thi smoke/full dùng checkout hiện tại qua subprocess, không dùng
snapshot để tạo kết quả mới. Chọn output mới cho lần chạy từ nguồn mới; resume
chỉ dùng khi nguồn/package/config của run khớp. Các predictions, metrics,
checkpoint manifests và W&B records lịch sử không bị viết lại.

Trường metadata nền tảng trước vẫn tồn tại trong source frozen vì đó là bytes
cần cho provenance; đây không phải runtime còn sử dụng. Việc thu thập phiên bản
package trong snapshot chấp nhận package không được cài. Bộ dependency Colab đã
dọn dùng được cho cả nguồn hiện hành và nguồn review, không cần cài lại package
của nền tảng trước.

Snapshot EXP01–EXP04 và các support files của supervisor hiện có cũng giữ
nguyên. Các snapshot, archive và manifests lịch sử vẫn cần cho reproducibility;
chỉ thành phần không còn được workflow hoặc provenance sử dụng mới bị loại.

## Kiểm tra cuối

Đã hoàn tất dọn và kiểm tra; báo cáo máy đọc được nằm tại
`results/platform_cleanup/cleanup.json`.

| Kiểm tra sau dọn | Kết quả | Evidence |
| --- | --- | --- |
| Package/môi trường | Gỡ 11 packages; bỏ 10 pin dư; 125 packages còn lại tương thích | Metadata môi trường, `cleanup.json` |
| Nguồn/config/tài liệu hiện hành | Không còn tham chiếu nền tảng cũ ngoài AGENTS và rubric gốc; không còn cache, CLI hoặc package riêng | `cleanup.json` |
| Unit/integration và provenance | 238 test cases phân biệt đạt, gồm 227 tests cũ và 11 tests snapshot/source selection | `pytest.xml`, `source_selection_tests.xml` trong thư mục evidence |
| EXP01–EXP04 | 4/4 Run All bằng kernel sạch, xử lý thiếu artifacts đúng | `results/platform_cleanup/reproduction_notebooks/validation.json` |
| EXP05 Core / thiếu artifacts / smoke | Mỗi nhánh 2/2 Run All thành công với hash notebook hiện hành; smoke W&B offline | `results/platform_cleanup/exp05_{core,missing,smoke}_final/validation.json` |
| Debug | Hai kernel sạch, cùng metrics và invariants | `results/validation/notebook_validation.json` |
| Core/Extended cũ | Loader nghiêm ngặt đọc được 610 và 1000 records theo nguồn snapshot; không sửa manifest | `extended_preservation.json`, notebook Core evidence |
| Continuation | PID 5452 và 7300 còn sống; không dừng hoặc chạy trùng | `cleanup.json`, continuation state hiện có |

Đối chiếu AST xác nhận ngoài `environment_metadata()`, toàn bộ logic trong
`src/experiment_store.py` giữ nguyên, gồm fingerprint/checkpoint validation.
Mọi file nguồn/config khoa học khác và các manifest EXP05 đã ghi trước dọn
giữ nguyên SHA256. Nhánh smoke mới dùng thư mục có fingerprint nguồn để tránh
resume nhầm checkpoint từ phiên bản trước; seed, grid và phương pháp đánh giá
không đổi. Kết quả smoke cũ được giữ nguyên.

Các thành phần còn nhắc tên nền tảng trước chỉ thuộc chỉ dẫn gốc, archive,
snapshot nguồn cần cho provenance hoặc environment/W&B records lịch sử.
Chúng không yêu cầu cài package hoặc chạy nền tảng trước.
Chưa có bằng chứng thực thi trực tiếp trên Google Colab trong phiên này.
