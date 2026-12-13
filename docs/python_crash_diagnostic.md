# Chẩn đoán hộp thoại python.exe 0x40000015

Kiểm tra ngày 13/12/2026, khoảng 03:27–03:32 (Asia/Saigon, UTC+7).
Không khởi chạy Python, không chạy lại tests/model/notebook trong lần kiểm tra
này. Chỉ đọc Windows logs, lịch sử tool và các artifact đã có bằng PowerShell/.NET.

## Tiến trình/bước công việc liên quan

Windows **System Log**, provider `Application Popup`, Event ID **26**, Record ID
**89511** ghi nhận đúng hộp thoại `python.exe - Application Error` với exception
`0x40000015` lúc **03:20:05.4629307 ngày 13/12/2026 (+07)**.
Mã này được Microsoft đặt tên `STATUS_FATAL_APP_EXIT`; bản thân mã không xác định
được thư viện hoặc nguyên nhân cụ thể.
[Microsoft NTSTATUS reference](https://learn.microsoft.com/en-us/openspecs/windows_protocols/ms-erref/596a1078-e883-4972-9bbc-49e60bebca55).

Bằng chứng khớp với **lần đầu notebook executor thất bại**, trước các sửa lỗi đã
thực hiện trong tác vụ ban đầu:

```powershell
.\.venv\Scripts\python.exe scripts\execute_debug_notebook.py --runs 2
```

Tool output ban đầu (`chunk 67fa13`, parent exit code 1, thời gian 8.3907 giây)
có lỗi IPython history read-only, native assertion của libzmq:

```text
Assertion failed: Connection reset by peer [10054]
(...bundled_libzmq-src\src\signaler.cpp:345)
```

Sau đó parent ghi traceback kết thúc bằng:

```text
AttributeError: 'list' object has no attribute 'strip'
```

Failed notebook được lưu lúc **03:20:08**, chỉ sau popup khoảng 3 giây;
artifact này có **0 code cells đã thực thi**. Vì parent còn ghi traceback Python
và thoát mã 1, khả năng cao native assertion đến từ **child ipykernel trong quá
trình cleanup**. Đây là suy luận có căn cứ, chưa phải xác nhận PID/native stack.

Event không ghi PID của Python trong EventData. Không được coi `Execution
ProcessID` của provider trong XML là PID Python khi chưa có đối chiếu. Không có
Python crash dump/Windows Error Reporting mới tương ứng cửa sổ thời gian này;
các Python dumps tìm thấy có ngày 18/11, không dùng để quy lỗi cho tác vụ hiện tại.
Tại thời điểm kiểm tra không còn tiến trình python/pythonw đang chạy.

## Phần nào cần phục hồi?

**Không phát hiện kết quả bàn giao bị gián đoạn hoặc không hợp lệ.**

| Kết quả đã có | Kiểm tra lần này |
|---|---|
| Pytest | XML/log đầy đủ: 101 tests, không failure/error/skip |
| Synthetic | 4 cấu hình hoàn tất; CSV khớp JSON, invariants và repeats đạt |
| WDBC | CSV/JSON khớp; status passed, invariants đạt, không warning |
| Notebook cuối | 15/15 code cells có execution counts 1–15 và outputs, không error output |
| Notebook validation | 2 fresh-kernel executions thành công, kết quả đồng nhất, 20/20 checks |
| Hình minh họa | 10 PNG lưu riêng và 10 PNG nhúng đều hợp lệ |
| Integrity | 29 file hashes, 4 evidence hashes và archive hash khớp manifest; ZIP entries hợp lệ |

Các kết quả cuối được ghi khoảng **03:22:23–03:22:29**, sau lần lỗi lúc 03:20:05.
Failed notebook vẫn được giữ làm lịch sử và không phải notebook bàn giao.

## Khắc phục và giới hạn kết luận

Hai sửa lỗi liên quan đã được thực hiện **trước khi bàn giao ban đầu**:

1. Dùng `nbformat.reads` để chuẩn hóa serialized cell sources trước execution.
2. Dùng `IPYTHONDIR` và `JUPYTER_RUNTIME_DIR` tạm trong workspace để tránh lỗi ghi
   history vào profile ngoài workspace.

Sau sửa lỗi, notebook đã hoàn tất các lần clean execution; final kernel log
không chứa assertion đó. Không cần chạy bù hoặc sửa thuật toán/dependencies theo
phỏng đoán. Mã thoát riêng của child kernel không được executor cũ lưu lại, nên
output thành công chứng minh phần tính toán hoàn tất nhưng không chứng minh mọi
child kernel đều thoát native code 0.

Lần chẩn đoán này chỉ thêm báo cáo/diagnostic evidence mới; không sửa source,
không thay artifact kết quả cũ và không tạo lại archive/manifest ban đầu.

Evidence:

- [Windows popup XML](../results/validation/python_crash_event.xml)
- [Diagnostic JSON](../results/validation/python_crash_diagnostic.json)
- [Lịch sử notebook đã có](../results/validation/notebook_execution_history.json)
- [Notebook validation đã có](../results/validation/notebook_validation.json)
