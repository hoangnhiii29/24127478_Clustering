# Tiến trình tiếp tục EXP02–EXP03

## Cập nhật sau chuyển đổi notebook — 14/12/2026

Sáu notebook thực nghiệm đã chuyển sang Jupyter `.ipynb`; cả bảy notebook
(gồm debug) đã chạy sạch local. Xem [hồ sơ kiểm tra](notebook_platform_migration.md).
EXP05 Core/Extended đã hoàn thành, lần lượt 610 và 1000 terminal configurations;
không đổi kết quả hoặc chạy lại hai scope đó.

EXP02 cũ vẫn chạy: wrapper PID **5452**, writer PID **15244**. Không khởi chạy
trùng hoặc dừng tiến trình này. Nguồn hiện tại có phần mở rộng EXP05 đã tồn tại
trước migration, khiến fingerprint khác các checkpoint EXP01–EXP04 cũ; resume
trực tiếp bằng checkout hiện tại sẽ bị từ chối đúng theo kiểm tra provenance.

Đã xác minh 19 file nguồn cũ và các phiên bản thư viện số khớp tuyệt đối với
manifest; snapshot nằm trong
`results/frozen_reproduction/a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583/`.
Kiểm tra EXP03 từ snapshot: provenance hợp lệ cho 612 configurations và 1224
artifacts; notebook Jupyter Run All với kết quả thật cũng thành công.

Supervisor **PID 7300** (launcher 25200) đã chạy ẩn và ghi state `waiting`:
chờ wrapper/lock cũ kết thúc, rồi resume EXP02 nếu còn pending → EXP03 → EXP04,
kiểm tra provenance/predictions → Run All bốn notebook Jupyter → W&B offline →
báo cáo. Dùng đúng nguồn, seed, config và memory policy cũ. Báo cáo cuối được
ghi trong `docs/experimental_reproduction_report.md` **bên trong snapshot**;
không ghi đè tài liệu đang chỉnh trong checkout hiện tại.

```powershell
$frozenRun = "results/frozen_reproduction/a87b075f9dec265cc5bbf24e9a3b4b1b49779c9633866ca5ae2dc9d8ec4de583"
Get-Content "$frozenRun/continuation_state.json"
Get-Content results/notebook_platform_migration/frozen_continuation.stderr.log
Get-Process -Id 7300 -ErrorAction SilentlyContinue
```

Thông tin PID là snapshot lúc kiểm tra; state/log cho biết trạng thái thực tế.
Lệnh quản lý là `python -m scripts.continue_frozen_reproduction --run --include-exp02 --revision 3812d7c5c44db356dee0f35e1315f5a9242739fb`;
không mở thêm supervisor khi instance hiện tại còn sống. File `preparation.json`
trong snapshot ghi toàn bộ source/support hashes và các đường dẫn evidence.

## Lịch sử khởi chạy ban đầu

Ghi chú nền tảng 14/12/2026: các mốc export notebook ngày 13/12 bên dưới là
bằng chứng lịch sử. Notebook hiện hành dùng Jupyter `.ipynb` + Google Colab theo
quyết định đã được giảng viên xác nhận; xem [hồ sơ chuyển đổi](notebook_platform_migration.md).
Chuyển nền tảng không thay đổi checkpoint, protocol hay trạng thái khoa học.

Đã khởi chạy ẩn lúc **04:30 ngày 13/12/2026 (Asia/Saigon)**, sau khi kiểm thử,
validation và export notebook của cả bốn EXP đã hoàn thành.

- PID Python thực thi wrapper: **5452** (PID launcher: 15692).
- Bước đầu: resume EXP02 grid; child PID ban đầu 18580.
- State: `results/reproduction_continuation/20261213_043010_5452/state.json`.
- Log hiện tại: `results/reproduction_continuation/20261213_043010_5452/EXP02_grid.log`.
- Launcher record: `results/reproduction_validation/continuation_launcher.json`.

Đã xác minh wrapper còn sống, state là `running`, bước EXP02 grid đã được tạo,
stderr launcher rỗng. PID là thông tin tại thời điểm khởi chạy; state/log mới
nhất cho biết kết quả thực tế nếu process kết thúc sau đó.

Chuỗi chạy lần lượt: EXP02 grid → EXP03 resume → EXP04 resume/refresh → kiểm tra
provenance và saved predictions → notebook export → W&B offline → cập nhật báo
cáo. Runner không giới hạn số cấu hình hoặc thời gian trong chuỗi này; source,
seed, dữ liệu và memory policy giữ nguyên checkpoint. Cấu hình đã hoàn thành
được kiểm tra hash trước khi tái sử dụng. Helper dừng và ghi lỗi nếu command
thất bại; các checkpoint đã lưu được giữ nguyên.

Snapshot trước khi khởi chạy: EXP02 grid có 611 completed, 58 invalid,
2.499 pending và 144 unavailable scope records; EXP03 có 301 completed,
293 pending và 18 unavailable scope records. Scope records không có nghĩa
chỉ thiếu một cấu hình baseline. Những baseline này vẫn cần tích hợp riêng;
tiến trình tiếp tục không thay thế thuật toán hoặc tạo kết quả giả.

Theo dõi bằng PowerShell từ root:

```powershell
Get-Content results/reproduction_continuation/20261213_043010_5452/state.json
Get-Content results/reproduction_continuation/20261213_043010_5452/EXP02_grid.log -Tail 12
Get-Process -Id 5452 -ErrorAction SilentlyContinue
```

Các grid lớn có thể mất nhiều giờ. Bảng trong
`docs/experimental_reproduction_report.md` là snapshot lúc 04:29; kết quả mới
nhất nằm trong checkpoints. Khi chuỗi hoàn tất, helper tự cập nhật báo cáo.
Trong lúc resume đang chạy, inventory hash của derived artifacts đang chờ
refresh; notebook hiển thị rõ trạng thái đó. Snapshot Figure 9 đã xác minh vẫn
được giữ riêng ở `results/reproduction/exp03_checkpoint`.
