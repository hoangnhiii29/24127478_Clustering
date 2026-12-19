# Experimental Results Freeze — EXP01–EXP07

- Freeze version: **ERF-v1-20261219T063049+0700**
- Timestamp: **2026-12-19T06:30:49.101591+07:00** (Asia/Saigon); UTC **2026-12-18T23:30:49.101591+00:00**.
- Status: **PASS / FROZEN — kết luận lightweight validation nằm ở cuối tài liệu.**
- Phạm vi: quản lý kết quả và provenance. Scientific verification được kế thừa; không có experiment, metric computation, prediction verification, full artifact audit hoặc full validation suite mới.

## Nguồn authoritative và snapshot

Nguồn là [latest verified post-sync official manifest](../exp02_wandb_sync_verification/OFFICIAL_CANONICAL_RESULTS_MANIFEST_POST_SYNC.csv). [Frozen manifest](FROZEN_OFFICIAL_RESULTS_MANIFEST.csv) là **một bản sao nguyên byte**, giữ toàn bộ scientific fields, status literals, tracking metadata, configuration IDs và references; không thêm hoặc bỏ rows.

SHA256 của authoritative manifest trước freeze và snapshot:

`6b2d013629d3ff07478ddf1dba33165568af6b48bf3cd78489473af845e41ce6`

Nguồn này đã nằm trong [post-sync checksum inventory](../exp02_wandb_sync_verification/SHA256SUMS.txt). Freeze chỉ đối chiếu riêng manifest này, không kiểm lại 79 files hay toàn bộ artifacts. Original manifest và các audit trước được giữ nguyên.

## Official scope được đóng băng

| Study | Terminal outcomes | Completed VERIFIED | Noncompleted verified | Vai trò |
|---|---:|---:|---:|---|
| EXP01 | 536 | 536 | 0 | Primary |
| EXP02 reported | 32 | 32 | 0 | Primary; fixed reported parameters |
| EXP02 grid | 3168 | 2919 | 249 | Primary; declared oracle grid |
| EXP03 | 594 | 586 | 8 | Primary |
| EXP04 | 32 | 32 | 0 | Primary |
| EXP05A | 1050 | 1048 | 2 | Primary; core và extended tách riêng |
| EXP05B | 560 | 560 | 0 | Primary; core và extended tách riêng |
| EXP06 | 474 | 448 | 26 | Primary |
| **Primary EXP01–EXP06** | **6446** | **6161** | **285** | Official primary denominator |
| EXP07 full | 32 | 32 | 0 | Supplementary only |
| EXP07 smoke | 4 | 4 | 0 | Technical checks only |

Tổng snapshot **6482 rows**. Đây là experiment/stage obligations, không phải 6482 fits độc lập: compatible fresh computations có thể được tái sử dụng. Các availability placeholders không được cộng vào primary denominator.

**18483 primary metric comparisons PASS** là chứng nhận kế thừa: 9726 từ audit trước + 8757 EXP02 grid. **32 grid selections PASS** và mọi metrics của selected row cũng là evidence cũ; freeze không tính lại hoặc chọn lại chúng. Counts trong bảng được đối chiếu bằng manifest metadata và existing summaries.

Các cột inherited như `metrics_recomputed_in_this_extension` giữ nghĩa của scientific audit gốc; giá trị đó không mô tả phép tính mới trong task freeze.

## Scientific và tracking readiness

- Scientific results: **READY trong verified implemented scope**, với caveats bên dưới.
- EXP02 grid tracking: existing post-sync evidence xác nhận **85/85 synchronized và remote-verified**, **3109 canonical online**, **0 pending offline**, không duplicate hoặc conflict mới. Bốn extra runs cũ nằm ngoài canonical count.
- Post-sync targeted validation: **35/35 PASS**; 30/30 recorded metric comparisons PASS. Public-access evidence đã xác nhận project và 85 target IDs đọc được vô danh. Đây là evidence tại thời điểm post-sync, **không phải một lần truy vấn W&B mới trong freeze**.
- Các EXP khác giữ existing verified run/producer references; freeze không phát thêm chứng nhận live/public availability cho toàn bộ project.
- Report writing: **READY để dùng số liệu frozen**, tiếp tục student review và presentation work. Không suy thành full-paper reproduction, hosted Colab Run All hoặc final submission readiness.

Nguồn: [post-sync summary](../exp02_wandb_sync_verification/EXP02_WANDB_SYNC_SUMMARY.md), [post-sync validation](../exp02_wandb_sync_verification/POST_SYNC_VALIDATION.json), [grid verification](../exp02_grid_verification/EXP02_GRID_VERIFICATION_SUMMARY.md), [prior independent verification](../phase2_independent_verification_20261218/INDEPENDENT_VERIFICATION_SUMMARY.md).

## Source và data provenance

Current Git HEAD: `565238a5e076f918cb363f1ea4749ee2de1e9cdc`; branch: `main`. Working tree tại capture có ba untracked entries: `Report.pdf`, `docs/tong_hop_exp01_exp07.md`, `report_latex/`. Không commit, push, tag hoặc thay đổi các files này.

Actual producer revisions được đọc từ authoritative manifest, không suy từ HEAD: 6446 primary rows ghi revision `565238a5e076f918cb363f1ea4749ee2de1e9cdc`; EXP07 giữ thêm official-code revision `8ce4d380293b29853f4e4cbb13679e8e1f6722aa`. Các implementation/runner fingerprints `dd90963e…`, `fc9173cd…`, `e38f2870…` là **content fingerprints, không phải Git commits**.

[Source and data provenance](SOURCE_AND_DATA_PROVENANCE.json) giữ đủ source groups, configurations/notebooks references, seeds, preprocessing/scoring/selection policies, **304 existing dataset-identity metadata records**, verification references và W&B locators. Không đọc raw datasets/predictions hoặc tính lại dataset fingerprints. Trường optional trống trong source manifest được giữ nguyên; dùng `producer_identity` đầy đủ thay vì tự điền `producer_version`.

## Scientific caveats phải giữ khi viết report

1. **MNIST/TANGO/k2 resource-unavailable**; selected result chỉ best trong **98 completed candidates**, không chứng nhận unrestricted maximum trên 99 nominal k.
2. EXP02 grid dùng **ground-truth ARI oracle và known K**. ARI/NMI/ACC/runtime phải từ cùng selected configuration. Không ghép per-metric maxima; không gộp reported/grid như cùng tuning protocol. KNN-SC/ver2 reported k190 nằm ngoài grid2…100.
3. Giữ 190 q<K, 58 k≥n và một resource outcome của grid; giữ cả các noncompleted thuộc studies khác, original status/reason và score trống. Không thay failure/invalid bằng metric0.
4. Nine specialized baselines Published-only/unavailable; Table2 là published numerical reference, giữ banknote Fig5/Table2 discrepancy. Supplied AE assets không chứng minh tái tạo quá trình training.
5. Giữ grid historical-vs-fresh **63 metric-different configurations / 68 partition differences** và các cross-experiment discrepancies cũ trong scope riêng. Không ép agreement hoặc khẳng định backend cause chưa được cô lập.
6. EXP01 giữ toàn bộ truth labels, DS3 category−1/K8; QS/DPC primary eligibility khác supplementary fallback. Legend của renderer là presentation issue còn mở. Synthetic_2 failure không bị thay bằng kết quả đẹp hơn.
7. EXP04 đúng tám datasets, shared k/seed; b là approximate reconstruction, c giữ natural q. Không áp normalization của EXP05 vào default raw pipeline.
8. EXP05 giữ core/extended, đủ năm A variants/hai B arms, fixed evaluation mask, normalized aggregation, paired seed units và Holm families. Geometry confounding và giới hạn inference resolution vẫn còn; nonsignificance không chứng minh equivalence.
9. EXP06 giữ A oracle/B internal với known K, sampled Silhouette/eligibility, DBSCAN noise-aware ACC và locked repeats. Không gọi same-data selection là held-out generalization hoặc hoàn toàn label-free.
10. EXP07 full32 supplementary, smoke4 technical-only; controlled float64 không phải optional native run và không có equal-resource speedup certificate.
11. SDK `history._runtime` có bookkeeping normalization dưới1ms; scientific `runtime_seconds` được bảo toàn. Một initially empty summary đã resolved bằng read-only refetch, không resync.
12. Diễn giải khoa học vẫn là working drafts cần sinh viên kiểm tra và bảo vệ. Freeze không xác nhận notebook hosted execution, trình bày IEEE, final figures, oral defense hoặc final submission.

## Report data authority và tài liệu cũ

[Report data source index](REPORT_DATA_SOURCE_INDEX.md) ánh xạ planned F1–F9, T1–T7, appendices và EXP07/cross-study discussion tới numerical authority, inherited selectors/analyses và caveats. Đây là **index, không phải final tables/figures**.

Các numerical claims mới phải lấy cohort/metrics/status/tracking từ frozen manifest; derived tables hoặc selectors có sẵn phải nối đúng config IDs với snapshot. Không chạy selector lại chỉ để dựng hình. Giữ Published/Reproduced, reported/grid, primary/supplementary và full/smoke riêng.

Các câu “grid pending”, tổng3278 primary hoặc 3024-online/85-offline trong tài liệu cutoff cũ chỉ còn là lịch sử. Grid/post-sync reports mới supersede những global counts/tracking statements đó; phần phân tích reported-parameter hay các studies khác vẫn giữ scope gốc. Không sửa các báo cáo cũ để xóa chronology.

Các mục minh họa, worked examples hoặc theoretical tables chưa có experiment-certified numerical source được ghi **NEEDS_REVIEW** trong index. Chúng không là missing primary outcomes và không đòi rerun.

## Change control

- Dùng snapshot này cho final numerical tables, figures và LaTeX claims.
- Không silently replace numerical values, status, selected config hoặc producer identity.
- Mọi bổ sung/sửa scientific results phải tạo **freeze version mới trong thư mục sibling riêng**, ghi documented reason, affected IDs/protocol/evidence và quan hệ supersedes; bảo toàn version này.
- Caption, formatting, presentation và interpretation changes không phải lý do rerun experiments.
- Không tự Git commit/push/tag. Không tạo final report figures/tables hoặc sửa LaTeX trong task freeze.

## Minimal freeze validation — chỉ năm nhóm

| Validation group | Actual result |
|---|---|
| Scientific content: frozen CSV identical to authoritative source, byte-for-byte | PASS |
| Primary/supplementary counts match authoritative metadata and inherited summaries | PASS |
| Exactly five freeze deliverables exist and are readable | PASS |
| All four new freeze checksums match; checksum file excludes itself | PASS |
| Original authoritative manifest SHA256 unchanged before/after freeze | PASS |

Freeze validation: **PASS; 5/5 groups**. Counts are metadata checks; the 18483 metric cells and scientific selections remain inherited verification.


Checksum inventory chỉ bao gồm bốn freeze files; không tự hash chính nó và không hash toàn bộ artifacts. No experiments were re-executed. No full scientific re-audit was performed. Previously verified scientific results were preserved and frozen for final report writing.
