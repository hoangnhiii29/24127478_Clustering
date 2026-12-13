# Báo cáo tái lập TANGO EXP01–EXP04

Ngày làm việc: 13/12/2026 (Asia/Saigon). Báo cáo này được tạo từ các checkpoint thực tế; không điền điểm paper vào các kết quả chưa chạy.

Điều chỉnh nền tảng ngày 14/12/2026: giảng viên chấp thuận Jupyter Notebook +
Google Colab. Các notebook hiện hành đã chuyển sang `.ipynb`; các HTML/session
logs riêng của nền tảng cũ đã được dọn sau khi kiểm tra notebook thay thế.
Bằng chứng Jupyter và đối chiếu tương đương được giữ trong [hồ sơ chuyển đổi](notebook_platform_migration.md).

Mốc chụp trạng thái: `2026-12-12T21:29:12.121811+00:00`. Nếu tiến trình continuation còn chạy, số lượng mới nhất nằm trong manifests và state.json; báo cáo sẽ được cập nhật khi chuỗi continuation kết thúc.

## A. Implementation và kiểm chứng

Đã đọc đầy đủ paper 19 trang, rubric và yêu cầu đính kèm; tái sử dụng core độc lập có sẵn. Không đọc, sao chép, import hoặc chạy mã TANGO gốc. Đã tải đúng 20 data assets từ commit `8ce4d380293b29853f4e4cbb13679e8e1f6722aa`; 16 benchmark khớp toàn bộ shape/số lớp Table 1, bao gồm đặc trưng AE 64 chiều gốc.

Core sửa `src/model.py` (memory preflight, optional budget), `src/typicality.py` (báo lỗi overflow). Module mới: `datasets.py`, `baselines.py`, `resources.py`, `experiment_variants.py`, `experiment_store.py`, `experiment_artifacts.py`. Thêm package `experiments/` với bốn runner và shared protocol, scripts chuẩn bị dữ liệu/reference, tracking offline và notebook validation, bốn notebook (nay là Jupyter), configs/references/manifests và tests.

README và .gitignore được bổ sung; requirements hiện có đã đáp ứng môi trường, không cài thêm package. Giữ nguyên notebook debug và kết quả validation cũ, không reset/commit/push Git.

178 tests; 0 failures; 0 errors; 0 skipped.

Kiểm chứng gồm Typicality so với linear solve; widest paths so với oracle max–min; normalized cut; duplicates/ties/zero graphs; đúng thành phần ablation; checksum tampering; interrupted/resume, stale-source rejection, corrupted-output rerun và lock chống ghi đồng thời. Warnings graph không liên thông được giữ, không chèn cạnh giả.

## B. Trạng thái thực nghiệm

Mode `full` là phạm vi yêu cầu chạy, không đồng nghĩa FULL_REPRODUCTION. Số dataset dưới đây là dataset có ít nhất một kết quả, không phải tất cả baseline đã hoàn thành.

| Run | Phân loại | Dataset có kết quả | Method/variant | Completed | Failed | Invalid | Unavailable records | Pending |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exp01_full | APPROXIMATE_REPRODUCTION | 4 | 4 | 536 | 0 | 0 | 0 | 0 |
| exp02_reported | PARTIAL_REPRODUCTION | 16 | 2 | 32 | 0 | 0 | 144 | 0 |
| exp02_grid | PARTIAL_REPRODUCTION | 16 | 2 | 611 | 0 | 58 | 144 | 2499 |
| exp03_full | PARTIAL_REPRODUCTION | 6 | 1 | 301 | 0 | 0 | 18 | 293 |
| exp04_full | APPROXIMATE_REPRODUCTION | 8 | 4 | 32 | 0 | 0 | 0 | 0 |

Unavailable scope records trong grid gom một method/dataset không chạy được, không được hiểu là chỉ thiếu một cấu hình. Nguyên grid C.1 được lưu trong `protocol.json` và `configs/paper_protocol.json`. Ví dụ QKSPP có 99×11=1089 settings/dataset; CPF presets và USPEC k endpoints vẫn UNRESOLVED, không gán số lượng giả.

- exp02_grid: riêng TANGO `{"completed": 302, "pending": 1253, "invalid": 29}`; 2 dataset đã xử lý đủ 99 k. Có 33 completion dùng lại đúng hash trong toàn run.
- exp03_full: riêng TANGO `{"completed": 301, "pending": 293}`; 3 dataset đã xử lý đủ 99 k. Có 202 completion dùng lại đúng hash trong toàn run.

### Artifact index

- `exp01_full`: figures `figure_04_reproduction.png, supplementary_figure_04_unconstrained.png`; tables `results.csv, synthetic_dependency_edges.csv, synthetic_metrics.csv, synthetic_parameters.csv, synthetic_selected_configurations.csv`.
- `exp02_reported`: figures `absolute_deviation_heatmap.png, figure_05_reproduction.png, relative_deviation_heatmap.png`; tables `average_algorithm_ranking.csv, baseline_manifest.csv, best_configurations.csv, dataset_manifest.csv, full_grid_search_results.csv, paper_vs_reproduction.csv, reported_parameter_results.csv, results.csv, runtime_summary.csv, table_02_reproduction.csv`.
- `exp02_grid`: figures `absolute_deviation_heatmap.png, figure_05_reproduction.png, relative_deviation_heatmap.png`; tables `average_algorithm_ranking.csv, baseline_manifest.csv, best_configurations.csv, dataset_manifest.csv, full_grid_search_results.csv, paper_vs_reproduction.csv, reported_parameter_results.csv, results.csv, runtime_summary.csv, table_02_reproduction.csv`.
- `exp03_full`: figures `figure_09_reproduction.png`; tables `mode_count_vs_k.csv, parameter_sensitivity_results.csv, parameter_stability_summary.csv, results.csv, runtime_vs_k.csv`.
- `exp04_full`: figures `figure_10_reproduction.png`; tables `ablation_cluster_counts.csv, ablation_performance_drop.csv, ablation_results.csv, ablation_runtime.csv, results.csv`.

### EXP01

Đã xử lý 536 cấu hình trên cả bốn dataset gốc, giữ k=20/30/70/30. Bảng metric là supplementary vì Figure 4 không công bố metric đầy đủ. `figure_04_reproduction.png/.pdf` vẽ stages, modes và cạnh giữ/cắt từ kết quả thực tế.

Quick Shift/DPC dùng A/rho được định nghĩa trong paper nhưng threshold grid do nhóm công bố. Tiêu chí primary là c≤q≤2c. DS1 có forest floor 8>6, DS4 có 10>6; vì chỉ cắt cạnh, không threshold nào trong protocol này có thể giảm số cụm xuống khoảng primary. Các panel đó ghi NA; `supplementary_figure_04_unconstrained.png/.pdf` hiển thị best-ARI thực tế ngoài phạm vi với chú thích, không gọi là lựa chọn hợp lệ. `synthetic_selected_configurations.csv` lưu rõ eligibility/fallback. Vì vậy Figure 4 chưa khớp đầy đủ paper dù mọi cấu hình đã chạy.

| Dataset | ARI (%) | NMI (%) | ACC (%) | Modes |
|---|---:|---:|---:|---:|
| synthetic_1 | 98.9764 | 98.3042 | 99.6732 | 14 |
| synthetic_2 | 0.4500 | 12.1512 | 55.1724 | 6 |
| synthetic_3 | 81.3960 | 83.6958 | 84.8333 | 15 |
| synthetic_4 | 100.0000 | 100.0000 | 100.0000 | 16 |

### EXP02

Stage A dùng đúng Table 2: TANGO và KNN-SC đã chạy trên đủ 16 dataset. Chín baseline chuyên biệt chưa có executable adapter đã được xác minh; xem lý do, sources/license/runtime trong `dataset_and_baseline_provenance.md`. Không thay bằng K-means/DBSCAN. Mọi bảng/hình giữ đủ 16×11 ô, ô thiếu là NA.

Stage A có sai lệch lớn trên một số dataset. Đã điều tra trước grid; xem [báo cáo diagnostic](stage_a_diagnostics.md). Những phép thử supplementary không thay kết quả chính hoặc dùng để chọn seed tốt nhất.

| Dataset | Paper ARI (%) | Tái lập ARI (%) | Chênh lệch (pp) | NMI (%) | ACC (%) |
|---|---:|---:|---:|---:|---:|
| wdbc | 85.01 | 85.0116 | +0.0016 | 77.3461 | 96.1336 |
| heartEW | 39.40 | 35.7221 | -3.6779 | 28.1683 | 80.0000 |
| segmentation | 64.21 | 59.8948 | -4.3152 | 68.0770 | 70.4762 |
| semeion | 65.37 | 61.1116 | -4.2584 | 68.7650 | 77.0245 |
| semeionEW | 63.49 | 54.3210 | -9.1690 | 64.9873 | 71.7514 |
| ver2 | 42.85 | 25.3343 | -17.5157 | 34.0152 | 50.6452 |
| synthetic-control | 72.23 | 69.7817 | -2.4483 | 82.0020 | 78.8333 |
| waveform | 39.77 | 23.4705 | -16.2995 | 28.1942 | 56.3800 |
| CongressEW | 69.54 | 33.0827 | -36.4573 | 35.2580 | 78.8506 |
| mfeat-zer | 66.33 | 59.3203 | -7.0097 | 68.1087 | 70.9500 |
| ionosphereEW | 49.15 | 4.4608 | -44.6892 | 7.5327 | 61.2536 |
| banknote | 96.53 | 96.5292 | -0.0008 | 93.5909 | 99.1254 |
| isolet1234 | 59.57 | 57.2928 | -2.2772 | 77.4990 | 60.2918 |
| Leukemia | 83.72 | 83.7186 | -0.0014 | 73.9931 | 95.8333 |
| MNIST (AE) | 83.40 | 82.0515 | -1.3485 | 82.8622 | 91.3300 |
| Umist (AE) | 82.88 | 76.8715 | -6.0085 | 88.9042 | 82.6087 |

TANGO: khớp cả ba metric sau làm tròn hai chữ số trên 3/16 dataset (wdbc, banknote, Leukemia); mean absolute ARI deviation 9.71738 pp, maximum 44.68922 pp.

KNN-SC: khớp cả ba metric sau làm tròn hai chữ số trên 9/16 dataset (wdbc, heartEW, segmentation, ver2, synthetic-control, waveform, banknote, Leukemia, MNIST (AE)); mean absolute ARI deviation 1.53170 pp, maximum 10.83134 pp.

`paper_vs_reproduction.csv` giữ signed/absolute differences bằng percentage points và relative error (%) riêng. Zero-reference có relative error undefined; reference gần zero có thể làm relative error lớn. `figure_05_reproduction`, Table 2 reproduction, deviation heatmaps và runtime CSV đều được tạo từ actual rows. Không đủ baseline để kết luận ranking tổng thể.

### EXP03

Phạm vi giữ đúng sáu dataset, bốn thuật toán và k=2..100; beta QKSPP=.7, CPF=.5. Các baseline unavailable có scope record cho toàn bộ 99 k. Reuse chỉ khi exact checksum, preprocessing, params, seed và source/package fingerprints trùng. Đường Figure 9 giữ gap, không smoothing/nội suy. Stability summary chỉ phản ánh phần thực sự đã quan sát; không suy ra TANGO ổn định hơn baseline chưa chạy.

### EXP04

Giữ tám dataset và bốn variants. TANGO-a trực tiếp point-level PBSim/spectral; TANGO-b dùng roots của strict-density forest, không Typicality; TANGO-c dùng trực tiếp sublabels, không path/spectral và không ép số cụm. Full TANGO dùng cùng core với EXP02/03. TANGO-b và shared Table2 k là controlled implementation decisions, không khẳng định exact Figure 10. Các lỗi q<c hoặc RAM không được xử lý bằng thay k/c hoặc giả metric. Negative performance drops được giữ khi variant tốt hơn full. Không có raw numerical reference Figure 10 nên không tuyên bố so sánh exact bar heights; không digitize thành kết quả thực nghiệm.

## C. Deviations, unknowns và paper discrepancies

- `PAPER_EXPLICIT`: exact data assets, all Table1 shapes/classes, min-max benchmark, true target count, reported TANGO k và đủ 176 rows Table2/528 metric cells; hai paper failure rows giữ NA.
- `IMPLEMENTATION_DECISION`: seed42, NMI arithmetic, Hungarian ACC, deterministic ties, scikit-learn spectral precomputed/ARPACK/K-means/n_init20; ARI-primary oracle selection, NMI/ACC cùng configuration. Ground truth tuning là oracle benchmark, không phải parameter selection hoàn toàn unsupervised trong ứng dụng.
- `UNRESOLVED`: Definition5 C(intra)=1 nhưng inter A*rho*rho có thể >1; giữ Algorithm3 contraction, không normalize/clip thêm. Dòng C!=1 được hiểu theo endpoints liên sub-cluster để không mất cạnh thực có weight1.
- `UNRESOLVED`: Table2 DPC-DBFN/wdbc198 và KNN-SC/ver2190 vượt C.1's100; hai protocols được giữ riêng. Banknote TANGO Figure5=96.24/93.17/99.05 và Table2=96.53/93.59/99.13; Table2 là primary reported-setting reference, không kết luận bảng đúng hơn hình.
- `IMPLEMENTATION_DECISION`/`UNRESOLVED`: DS3 giữ47 noise labels-1 như một category, target8; paper không công bố noise policy Figure4. TANGO-b original rule, Figure10 k, manual core choices và CPF presets cũng chưa xác định.
- `DEVIATION`: Figure4 threshold search do nhóm định nghĩa; primary panels không eligible được giữ NA và tách supplementary. Nine unavailable baselines và pending grid configurations ngăn mọi claim FULL_REPRODUCTION.

## D. Reproduction, tracking và validation

Lệnh PowerShell đầy đủ: [reproduction_execution.md](reproduction_execution.md). Bốn notebook Jupyter đọc/check artifacts, không cần giữ UI cho benchmark. Kiểm tra notebook hiện hành dùng schema validation và Run All trong fresh kernel; các export riêng của nền tảng cũ đã được dọn, hồ sơ tương đương và bằng chứng Jupyter được giữ lại. Chưa xác minh Google Colab execution hoặc tạo W&B public project. W&B offline tables chứa actual configuration rows, status, metrics, params, seed, runtime, modes, dataset/source versions và environment; không upload raw datasets/labels/credentials. Evidence trong `results/reproduction_tracking/`.

| Run | Provenance hợp lệ | Configurations kiểm tra | Artifacts kiểm tra |
|---|---|---:|---:|
| exp01_full | True | 536 | 1620 |
| exp02_reported | True | 176 | 260 |
| exp02_grid | True | 3312 | 4554 |
| exp03_full | True | 612 | 1224 |
| exp04_full | True | 32 | 107 |

Evidence unit/integration tests nằm trong `results/reproduction_validation/`; bằng chứng fresh-kernel Jupyter tại `results/notebook_platform_migration/`. Các log/export riêng của nền tảng cũ đã được dọn, không ảnh hưởng raw predictions, metrics hoặc checkpoints khoa học. Memory preflight dùng ước lượng sáu ma trận float64 q², không phải peak RAM measurement. Runtime một lần đo, một thread, chịu ảnh hưởng tải máy; không dùng để tuyên bố performance benchmark cùng hardware với paper.

## E. Phần còn lại và tiếp tục đúng checkpoint

Grid đã khởi tạo đủ phạm vi nhưng cấu hình pending chưa chạy, không được tính completed. Các scope records unavailable cần adapter gốc/độc lập đúng phương pháp và runtime/license tương thích; không chỉ chạy lại command là giải quyết được manual cores/presets không công bố.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode resume --output results/reproduction/exp02_grid
.\.venv\Scripts\python.exe -m experiments.exp03_sensitivity --mode resume --output results/reproduction/exp03_full
.\.venv\Scripts\python.exe -m experiments.exp04_ablation --mode resume --output results/reproduction/exp04_full --retry-failed
```

Khi thay implementation/protocol/data/package, giữ run cũ và dùng output mới; stale results bị từ chối. Không triển khai custom ablation, new dataset, significance testing, image segmentation, noise robustness hoặc limitation experiment ngoài scope được yêu cầu.

Continuation đã được khởi chạy sau mốc chụp này. PID wrapper **5452**, state/log và lệnh theo dõi ở [continuation_status.md](continuation_status.md). Tiến trình tiếp tục toàn bộ cấu hình khả thi còn pending rồi tự cập nhật báo cáo.

## File mới trong nhiệm vụ

- `configs/paper_protocol.json`
- `docs/dataset_and_baseline_provenance.md`
- `docs/experimental_reproduction_report.md`
- `docs/reproduction_execution.md`
- `docs/reproduction_plan.md`
- `docs/stage_a_diagnostics.md`
- `experiments/__init__.py`
- `experiments/common.py`
- `experiments/exp01_synthetic.py`
- `experiments/exp02_benchmark.py`
- `experiments/exp03_sensitivity.py`
- `experiments/exp04_ablation.py`
- `notebooks/01_synthetic_datasets.ipynb`
- `notebooks/02_real_world_benchmark.ipynb`
- `notebooks/03_parameter_sensitivity.ipynb`
- `notebooks/04_original_ablation.ipynb`
- `references/baseline_manifest.csv`
- `references/dataset_manifest.csv`
- `references/paper_discrepancies.md`
- `references/paper_figure_5.csv`
- `references/paper_reference_validation.json`
- `references/paper_table_2.csv`
- `scripts/build_reproduction_notebooks.py`
- `scripts/continue_reproduction.py`
- `scripts/diagnose_reproduction_discrepancies.py`
- `scripts/extract_paper_references.py`
- `scripts/log_reproduction_wandb.py`
- `scripts/prepare_datasets.py`
- `scripts/report_reproduction.py`
- `scripts/snapshot_reproduction.py`
- `scripts/validate_reproduction_notebooks.py`
- `scripts/validate_reproduction_outputs.py`
- `src/baselines.py`
- `src/datasets.py`
- `src/experiment_artifacts.py`
- `src/experiment_store.py`
- `src/experiment_variants.py`
- `src/resources.py`
- `tests/test_datasets_protocol.py`
- `tests/test_experiment_artifacts.py`
- `tests/test_experiment_provenance.py`
- `tests/test_experiment_runner.py`
- `tests/test_experiment_variants.py`
- `tests/test_paper_conformance.py`
- `tests/test_reproduction_continuation.py`
- `tests/test_reproduction_snapshot.py`

Generated datasets và hàng nghìn per-configuration artifacts không liệt kê từng file ở đây; paths/hashes đầy đủ nằm trong dataset manifests và experiment manifests.
