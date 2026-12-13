# Báo cáo validation TANGO

Kết quả thực tế ngày **13/12/2026 (UTC+7)** tại `D:\TANGO_Project`.
Phạm vi: independent core implementation, automated tests, synthetic smoke tests,
WDBC sanity check và notebook debug. Không phải full reproduction 16 datasets.

## Môi trường đã chạy

- Interpreter: `D:\TANGO_Project\.venv\Scripts\python.exe`, Python **3.11.14**.
- Platform do Python ghi: `Windows-10-10.0.26300-SP0`.
- NumPy 2.4.6; SciPy 1.17.1; scikit-learn 1.9.1; pytest 9.2.0;
  pandas 3.1.2; matplotlib 3.11.2; networkx 3.6.1;
  nbformat 5.11.1; nbclient 0.11.0; ipykernel 7.4.0; threadpoolctl 3.8.0.
- Không cài thêm hoặc nâng cấp dependencies. `requirements.txt` đã có thay đổi
  trước nhiệm vụ và được giữ nguyên. Môi trường uv không có module pip; các
  imports và package versions được kiểm tra bằng interpreter project.
- Validation scripts giới hạn native thread pools về 1 trong các lần fit;
  seed=42. Notebook dùng cấu hình native threads của môi trường và ghi runtime
  riêng. Một số processes được chạy đồng thời; thời gian là wall-clock smoke
  measurement, không phải benchmark hiệu năng có kiểm soát.

## Automated tests

Lần chạy cuối: **101 passed, 0 failed, 0 errors, 0 skipped**, thời gian JUnit
4.544 giây. Pytest hiển thị **1 warning** từ scikit-learn trong test chủ động
tạo disconnected affinity. Custom warning tương ứng được test kiểm tra bằng
`pytest.warns`; warning của scikit-learn vẫn được hiển thị và lưu, không bỏ qua.

Evidence: [pytest_results.xml](../results/validation/pytest_results.xml),
[pytest_output.txt](../results/validation/pytest_output.txt).

Tests bao phủ:

- KNN self exclusion, duplicates, kth-boundary ties, OR membership, global
  d_max, similarity tính tay và oracle trực tiếp từ Definition 1.
- Top-k density, strict-density leaders, full-neighbor rank, global maximum
  rank, weights, zero-density và invalid inputs.
- Chain/branch/multiple-root typicality, residual và linear solve trên graph
  nhỏ, cut equality, immutable original leaders/T, roots và sub-label mapping.
- DSU, descending Kruskal, density weighting, parallel edges, disconnected
  graphs, weights bằng hoặc lớn hơn 1; oracle Floyd max-min độc lập trên
  graph tính tay và 56 random weighted graphs nhỏ.
- Hungarian ACC, label permutations, rectangular matching, NMI/ARI và ARI âm.
- Full pipeline, shapes, final assignment, q<c, q=c, c=1, disconnected/all-zero
  affinity, repeated fits, input immutability và validation.
- Regression cho complex PBSim, raw-density overflow trên graph ngoài core và
  finite features có Euclidean distances không biểu diễn được bằng float64.

Các module đã được chạy test sau từng stage, trước lần full-suite cuối.
`compileall` và `git diff --check` cũng hoàn thành; Git có thông báo LF/CRLF
theo cấu hình Windows, không phát hiện whitespace error.

## Synthetic validation

Tất cả datasets có n=300, d=2, seed=42, MinMaxScaler bên ngoài model.
Blobs: ba centers mặc định của sklearn, std=1. Moons: noise=0.05.
Circles: noise=0.05, factor=0.5. Uneven density: centers
`[[-4,-2],[0,4],[4,-1]]`, std=`[0.25,0.8,1.3]`.
Các cấu hình được chọn trước khi chạy, không grid search hoặc điều chỉnh theo
metric. Đây là smoke tests tự tạo, không phải Figure 4 của tác giả.

| Dataset | k | ARI | NMI | ACC | Modes | Final clusters | Fit time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gaussian blobs | 20 | 1.0000 | 1.0000 | 1.0000 | 10 | 3 | 0.3620 |
| Two moons | 15 | 1.0000 | 1.0000 | 1.0000 | 23 | 2 | 0.3934 |
| Concentric circles | 20 | 1.0000 | 1.0000 | 1.0000 | 18 | 2 | 0.4132 |
| Uneven density | 20 | 1.0000 | 1.0000 | 1.0000 | 11 | 3 | 0.3668 |

Mỗi cấu hình được fit hai lần: repeat ARI=1 và leaders/typicality/PBSim khớp.
**18/18 mathematical invariants** đạt cho từng dataset. Blobs, moons và uneven
density có PBSim lần lượt 3, 2 và 2 connected components: mỗi lần fit ghi một
TANGOGraphWarning và một UserWarning của sklearn, tổng 4 warnings/dataset qua
hai lần fit. Circles không có warning. Không thêm cạnh hoặc epsilon để làm
graph connected. Không có cấu hình thất bại trong bốn smoke tests này.

Evidence: [synthetic_validation.csv](../results/validation/synthetic_validation.csv)
và [JSON chi tiết](../results/validation/synthetic_validation.json), gồm cấu hình,
package versions, warnings, stage timings, invariants và repeat comparison.

## WDBC sanity check

Dataset built-in `sklearn.datasets.load_breast_cancer`: **569 × 30**, target=2,
k=86, seed=42, MinMaxScaler. Ground truth chỉ đi vào evaluation. Model tìm
**5 modes**, tạo **2 final clusters**. Fit time 2.6194 giây; không có warning.
18/18 invariants đạt; residual typicality tối đa **1.4211e-14**. Repeat ARI=1,
intermediates khớp giữa hai lần fit.

Reference từ `paper/TANGO.pdf`, **Table 2 trang 14**, min-max ở Section 5.2.

| Metric | Paper (%) | Implementation (%) | Absolute difference (pp) | Relative deviation (%) |
|---|---:|---:|---:|---:|
| ARI | 85.01 | 85.011573 | 0.001573 | 0.001851 |
| NMI | 77.35 | 77.346108 | 0.003892 | 0.005032 |
| ACC | 96.13 | 96.133568 | 0.003568 | 0.003711 |

Kết quả khớp cả ba số paper khi làm tròn hai chữ số thập phân. Differences
được tính với số đã làm tròn mà paper công bố; không thể suy ra sai lệch so với
full-precision results chưa được cung cấp. Đây không phải chứng minh implementation
giống mã nguồn tác giả. Không thay công thức hoặc tune tham số để ép kết quả.

Evidence: [wdbc_validation.csv](../results/validation/wdbc_validation.csv) và
[JSON chi tiết](../results/validation/wdbc_validation.json).

## Notebook

[00_algorithm_debug.ipynb](../notebooks/00_algorithm_debug.ipynb) chứa **16 phần,
31 cells, 41 output blocks** sau clean execution, không có cell error. Core được
import trực tiếp từ src; các visualization và educational spectral embedding
không thay implementation clustering.

Đã chạy **hai fresh kernels** bằng đúng interpreter `.venv`; clean-run comparison
đạt. Dataset moons: n=300, noise=0.05, k=15, c=2, q=23. ARI=NMI=ACC=1;
**20/20 computed checks** đạt; residual typicality tối đa **3.5527e-15**.
Một repeat fit trong mỗi notebook còn xác nhận cùng partition và metrics.
Latest notebook model-fit wall time là 0.3001 giây, không gồm vẽ hình.

Có **10 PNG figures** được tạo từ output thật trong
[figures](../results/validation/figures), bao phủ dataset/KNN/similarity/density/
dependency/typicality/cuts/PBSim/spectral/final comparison. Các hình final và
before/cut/after đã được kiểm tra trực quan.

Mỗi notebook execution ghi đủ 4 disconnected-graph warnings qua hai lần fit.
Kernel log còn có 1 warning TCP transport do phiên bản IPKernel được cài đặt;
được lưu tại [notebook_kernel.log](../results/validation/notebook_kernel.log).
Các lần phát triển ban đầu có lỗi syntax trong builder và serialization trong
executor, cùng lỗi ghi IPython history ngoài workspace. Đã sửa builder/nbformat
normalization và dùng runtime/history directory tạm trong workspace. Lịch sử và
artifact thất bại được giữ tại
[notebook_execution_history.json](../results/validation/notebook_execution_history.json).
Không có lỗi thuật toán core gây thất bại notebook.

Evidence máy đọc được: [notebook_validation.json](../results/validation/notebook_validation.json).
**Google Colab chưa được thực thi**; notebook và README cung cấp hướng dẫn CPU
runtime, project-root discovery và cài các dependencies cần thiết. Windows full
freeze có package riêng Windows, nên không tuyên bố cài trực tiếp toàn bộ freeze
trên Colab thành công. Chưa kiểm chứng reproducibility giữa OS/library versions.

## Commands thực sự đã chạy

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_similarity.py tests/test_dependency.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_typicality.py -q
.\.venv\Scripts\python.exe -m pytest tests/test_path_similarity.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_metrics.py tests/test_model.py -q
.\.venv\Scripts\python.exe -m pytest tests/ -v --junitxml=results/validation/pytest_results.xml
.\.venv\Scripts\python.exe scripts/validate_tango.py
.\.venv\Scripts\python.exe scripts/validate_wdbc.py
.\.venv\Scripts\python.exe scripts/build_debug_notebook.py
.\.venv\Scripts\python.exe scripts/execute_debug_notebook.py --runs 2
.\.venv\Scripts\python.exe -m compileall -q src scripts tests
git diff --check
```

## Provenance, decisions và giới hạn còn lại

Implementation được xây từ paper, không đọc/copy/dịch/import/chạy source code
TANGO chính thức hoặc bên thứ ba. **Reference verification chưa thực hiện**;
không có claim source parity. Bản archive và SHA256 manifest trước mọi reference
verification được lưu bằng `scripts/record_independent_state.py` tại
`results/validation/independent_implementation.zip` và
`results/validation/independent_implementation_manifest.json`.
Đây là self-recorded provenance, không phải chứng nhận tác quyền bên ngoài.
Không commit, push hoặc thay Git history.

Những điểm chưa thể kết luận từ kết quả hiện tại:

- Contraction theo Algorithm 3/Appendix A.2 không luôn bằng literal Definition 5
  khi inter-cluster weight>1 và intra weight=1. Đã có phản ví dụ và tests; không
  clip/normalize A. Cạnh liên cụm đúng bằng 1 vẫn được giữ theo quan hệ labels.
- Tie policy, handling của degeneracy, NMI normalization và spectral solver/
  initialization là implementation decisions, không được paper xác định đủ.
- q<c, d_max=0, mọi density=0 hoặc affinity toàn 0 khi cần gộp sẽ báo lỗi rõ.
  Chưa có out-of-sample predict. PBSim có O(q²) memory; không chạy scale benchmark.
- Appendix C.7.2: extreme density discrepancy có thể giữ dependency sai;
  aggregation không tách lại sub-cluster đã trộn sai. Các smoke tests hiện tại
  không chứng minh thuật toán giải quyết được trường hợp limitation đó.
- Chưa chạy full 16 datasets/baselines, formal ablation/new-dataset experiments,
  image segmentation, AE, W&B tracking hoặc báo cáo IEEE; đúng scope hiện tại.

Xem [algorithm_design.md](algorithm_design.md) cho mapping/complexity và
[implementation_notes.md](implementation_notes.md) cho decisions/ambiguities cùng
lộ trình học code.
