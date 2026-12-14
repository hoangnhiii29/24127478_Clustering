# Kết quả chọn cho bản nộp

Các bảng/hình dưới đây giữ nguyên bytes từ historical runs; không có fits hoặc số liệu mới.
PNG phục vụ xem trên GitHub, PDF phục vụ chèn báo cáo. Đây là partial exports, không phải runnable bundles.

[Source map](source_map.json) ghi original paths, SHA256, manifest hashes và producer fingerprints.
Dùng [complete bundle index](../../reports/release_preparation/ARTIFACT_BUNDLE_INDEX.json) và published assets để kiểm records/predictions.
Các bundle URLs chưa publish; [scope và limitations](../../docs/results_and_limitations.md) giữ rõ partial/approximate labels.

| Scope | File được chọn | Dung lượng |
|---|---:|---:|
| [exp01_full](exp01_full/) | 6 | 2.25 MiB |
| [exp02_reported](exp02_reported/) | 8 | 1.15 MiB |
| [exp02_grid](exp02_grid/) | 8 | 1.14 MiB |
| [exp03_full](exp03_full/) | 6 | 2.28 MiB |
| [exp04_full](exp04_full/) | 6 | 0.29 MiB |
| [exp05_core](exp05_core/) | 18 | 1.46 MiB |
| [exp05_extended](exp05_extended/) | 10 | 0.60 MiB |
| [exp06_full](exp06_full/) | 35 | 2.14 MiB |

Mỗi CSV/figure là observation gốc. Không sửa references, metrics, error statuses, seeds hoặc configs để thống nhất hình thức.
Raw configurations, arrays, predictions, detailed diagnostics và toàn bộ hình bổ sung vẫn nằm trong complete bundles và nguyên bản local.
Source map được tạo lúc tổ chức repository, không phải independently trusted producer-time execution receipt.
