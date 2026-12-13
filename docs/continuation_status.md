# Tiến trình tiếp tục EXP02–EXP03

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
