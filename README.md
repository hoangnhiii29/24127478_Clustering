# TANGO Clustering — Independent Implementation

Cài đặt Python độc lập của **TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization**, phục vụ đồ án Khai phá dữ liệu. Core được xây từ định nghĩa, công thức và pseudocode trong paper; không dùng package hoặc source code TANGO có sẵn.

Pipeline gồm ba stages: local structure (KNN, weighted SNN, density, rank-based dependency), global structure (typicality và mode-centered sub-clusters), global similarity (contracted maximum-bottleneck graph, PBSim và spectral Normalized Cut). Model không dùng nhãn thật để fit; preprocessing và evaluation nằm ngoài core.

## Cấu trúc

```text
paper/TANGO.pdf                 Bài báo tham chiếu
src/similarity.py              Euclidean KNN và sparse weighted SNN
src/dependency.py              Density, leader, rank, dependency weights
src/typicality.py              Typicality propagation, modes và roots
src/path_similarity.py         Contracted graph, DSU và Kruskal PBSim
src/model.py                   TANGO.fit / fit_predict
src/metrics.py                 ARI, NMI và Hungarian ACC
src/utils.py                   Input validation
tests/                         Unit tests và integration tests
scripts/validate_tango.py       Synthetic smoke tests
scripts/validate_wdbc.py        WDBC sanity check tại k=86
notebooks/00_algorithm_debug.ipynb  Jupyter debug notebook
docs/algorithm_design.md       Công thức, mapping và complexity
docs/implementation_notes.md   Decisions, ambiguities và lộ trình học code
docs/validation_report.md      Kết quả thực tế và limitations
results/validation/            CSV, JSON, figures và execution evidence
```

## Môi trường Windows / PowerShell

Project dùng Python 3.11.14, `uv` và `.venv`. Các dependency đã có trong môi trường hiện tại thì không cần cài lại. Khi thiết lập mới tại project root:

```powershell
uv venv --python 3.11.14 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe -V
```

`requirements.txt` giữ package versions của môi trường Windows. Core cần numpy, scipy và scikit-learn; kiểm thử dùng pytest, trực quan dùng pandas/matplotlib và notebook dùng Jupyter/ipykernel. Không dùng Python global hoặc Conda để chạy các commands bên dưới.

## Sử dụng

```python
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler
from src.model import TANGO
from src.metrics import evaluate_clustering

X, y_true = make_moons(n_samples=300, noise=0.05, random_state=42)
X = MinMaxScaler().fit_transform(X)
model = TANGO(k=15, n_clusters=2, random_state=42)
labels = model.fit_predict(X)
print(evaluate_clustering(y_true, labels))
print(model.n_modes_, model.stage_timings_)
```

`k` là số neighbors, `n_clusters` là số cụm cuối yêu cầu, `n_modes_` là số sub-clusters do typicality tìm được. Có thể xem A, rho, leaders, ranks, weights, typicality, parents, roots, modes, sub_labels, PBSim và mode_labels trên fitted model. Model là transductive clustering và không có out-of-sample `predict`.

## Kiểm thử và validation

Chạy từ project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts\validate_tango.py
.\.venv\Scripts\python.exe scripts\validate_wdbc.py
```

Synthetic validation dùng Gaussian blobs, two moons, concentric circles và uneven density; đây là smoke tests tự tạo, không phải tái hiện chính xác Figure 4. WDBC dùng sklearn `load_breast_cancer`, min-max normalization, k=86, hai cụm và seed=42. CSV/JSON và báo cáo ghi actual metrics, modes, runtime, warnings và sai lệch so với Table 2. Không dùng kết quả paper như expected values bắt buộc của unit tests.

Xem [báo cáo validation](docs/validation_report.md) để biết trạng thái kiểm thử và kết quả thực tế. Các số trong báo cáo không đại diện full benchmark 16 datasets.

## Mở và chạy notebook

Giảng viên đã xác nhận sử dụng **Jupyter Notebook (`.ipynb`) + Google Colab** cho toàn bộ thực nghiệm vì nền tảng cũ đang waitlist. Quyết định này ưu tiên hơn yêu cầu nền tảng trong `clustering-paper.md`; logic thuật toán, protocol, hyperparameters, seeds, kết quả và W&B được giữ nguyên. Xem [hồ sơ chuyển đổi](docs/notebook_platform_migration.md) và [hồ sơ dọn nền tảng cũ](docs/platform_cleanup.md).

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Mở một notebook `.ipynb` trong `notebooks/`, chọn kernel của `.venv`, rồi **Restart Kernel and Run All Cells**. Mỗi notebook có Markdown giải thích từng bước, cell môi trường, configuration và code import các module dùng chung. Debug notebook giải thích và vẽ các stages, kiểm tra mathematical invariants, rồi báo ARI/NMI/ACC. Outputs đã lưu cần được đọc cùng environment/configuration của lần chạy.

Để tự clean-execute bản mới qua command line:

```powershell
.\.venv\Scripts\python.exe scripts\execute_debug_notebook.py --runs 2
```

Script này chọn đúng interpreter đang chạy, dùng fresh kernels và lưu output
trở lại notebook. Cũng có thể dùng nbconvert nếu kernel `.venv` đã được cấu hình:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 --output 00_algorithm_debug.executed.ipynb notebooks\00_algorithm_debug.ipynb
```

Google Colab: mở notebook `.ipynb`, tải/clone toàn bộ repository từ **URL thật của nhóm** vào runtime, gồm `src/`, `experiments/`, `scripts/`, `configs/`, `references/` và artifacts muốn xem. Đặt `TANGO_PROJECT_ROOT` tới checkout hoặc chuyển working directory đến project root trước khi Run All. Không cần GPU hoặc mount Drive. Chưa có URL public được cung cấp nên không đưa link giả. Windows freeze chứa packages riêng Windows như `pywinpty`; Colab dùng file dependency riêng:

```python
%pip install -r requirements-colab.txt
```

Cell environment của notebook tìm project root hoặc cho phép cấu hình root, không hardcode đường dẫn Windows. Không tự cài lại packages khi chạy local. Sau khi cài dependency trên Colab, khởi động lại runtime nếu cần rồi Run All từ đầu. Chạy sạch ở local không đồng nghĩa đã kiểm thử Colab; trạng thái hosted được ghi trung thực trong hồ sơ chuyển đổi.

Các notebook thực nghiệm mặc định kiểm tra và hiển thị artifacts có provenance; thiếu hoặc sai hash thì báo pending/invalid, không tạo score giả. Cấu hình smoke riêng cho phép kiểm tra pipeline mà không đổi protocol full. W&B vẫn hỗ trợ offline/online qua runner; đọc hướng dẫn từng nhóm thực nghiệm để chạy và sync.

Kiểm tra cấu trúc và chạy sạch các notebook chuyển đổi trong fresh kernels:

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_reproduction_notebooks
.\.venv\Scripts\python.exe -m scripts.validate_exp05_notebooks
```

## Lưu ý toán học và phạm vi

A là sparse weighted SNN và có thể >1. Default PBSim tuân theo contracted procedure trong Algorithm 3/Appendix A.2, giữ nguyên density-weighted inter-cluster weights. Khi weights >1, procedure này không luôn trùng literal Definition 5 với intra-cluster weight=1; xem [phân tích và phản ví dụ](docs/implementation_notes.md).

Model báo lỗi rõ khi công thức không xác định, không đủ modes để gộp thành số cụm yêu cầu hoặc affinity toàn 0 trong trường hợp cần spectral aggregation. Graph không liên thông được cảnh báo. Không tự tạo cạnh, đổi k hoặc ép metric giống paper. Dense PBSim tốn O(q²), đáng chú ý khi q gần n.

Phạm vi validation ban đầu gồm core, synthetic smoke tests, WDBC và debug notebook. Phần EXP01–EXP04 có runner độc lập, dữ liệu gốc gồm đặc trưng AE, checkpoint/resume, provenance, notebook Jupyter và W&B offline/online. Trạng thái thực thi và phần chưa hoàn tất được ghi trong [báo cáo tái lập](docs/experimental_reproduction_report.md); không diễn giải smoke hoặc benchmark còn thiếu baseline thành full reproduction. [Thiết kế thuật toán](docs/algorithm_design.md) có mapping công thức và complexity; [ghi chú triển khai](docs/implementation_notes.md) mô tả core và lịch sử validation.

## EXP01–EXP04

Đọc [hướng dẫn PowerShell](docs/reproduction_execution.md), [kế hoạch và audit](docs/reproduction_plan.md), [provenance dữ liệu/baseline](docs/dataset_and_baseline_provenance.md) và [mâu thuẫn trong paper](references/paper_discrepancies.md).

Phần grid còn lại đã có [tiến trình tiếp tục và log](docs/continuation_status.md). Báo cáo là snapshot có timestamp; theo dõi state để xem số lượng mới nhất.

Các checkpoint EXP01–EXP04 cũ có fingerprint trước phần mở rộng EXP05. Chúng được tiếp tục bằng snapshot nguồn cũ đã xác minh, giữ nguyên nguồn hiện tại và mọi seed/config; xem hướng dẫn trong [continuation status](docs/continuation_status.md). Không đổi fingerprint của kết quả cũ để khớp checkout mới.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_datasets
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode smoke --stage reported --output results/reproduction/my_exp02_smoke
.\.venv\Scripts\python.exe -m jupyterlab notebooks/02_real_world_benchmark.ipynb
```

| Experiment | Jupyter Notebook / Google Colab | Runner |
|---|---|---|
| EXP01 | [01_synthetic_datasets.ipynb](notebooks/01_synthetic_datasets.ipynb) | `experiments.exp01_synthetic` |
| EXP02 | [02_real_world_benchmark.ipynb](notebooks/02_real_world_benchmark.ipynb) | `experiments.exp02_benchmark` |
| EXP03 | [03_parameter_sensitivity.ipynb](notebooks/03_parameter_sensitivity.ipynb) | `experiments.exp03_sensitivity` |
| EXP04 | [04_original_ablation.ipynb](notebooks/04_original_ablation.ipynb) | `experiments.exp04_ablation` |

Chưa có link Colab hoặc W&B public được cung cấp; chưa xác minh hosted execution. Không tạo link giả hoặc tự công bố tài nguyên. Các notebook đọc kết quả đã lưu và kiểm tra provenance, nên không cần giữ UI mở khi chạy benchmark. Data loader chỉ tải data assets từ commit cố định của tác giả, không tải mã thuật toán TANGO. Baseline chưa khả dụng được ghi rõ; KNN-SC dùng scikit-learn và không được tuyên bố là tự cài đặt.

## EXP05 — Custom Ablation Study

EXP05A so sánh Rank, Similarity, Uniform-Matched và Uniform trên cùng initial
dependency graph; có thêm Similarity-Scale-Matched để kiểm tra weight scale.
EXP05B giữ nguyên toàn bộ mode-seeking, chỉ bỏ endpoint density weighting trong
aggregation. Hai nghiên cứu này khác các ablation TANGO-a/b/c của Appendix C.6.
Default `TANGO()` và outputs EXP01–EXP04 được giữ nguyên.

EXP05 dùng normalized experimental aggregation `A_agg=A/max(1,max(A))` chung
cho các variants, giữ raw A upstream và intra-sub-cluster C=1. Audit giải thích
sự mơ hồ giữa Definition 1/5 và vì sao baseline mặc định vẫn dùng raw contracted
affinity. q<K được lưu thành `insufficient_subclusters`, không có nhãn/score giả.

| Study | Notebook | Runner | Google Colab | W&B |
| --- | --- | --- | --- | --- |
| EXP05A | [05a_dependency_weighting.ipynb](notebooks/05a_dependency_weighting.ipynb) | `experiments.exp05_ablation --study A` | Chưa xác minh hosted execution / chưa có link public | Offline trong `results/exp05_custom_ablation/core/wandb/`; chưa sync |
| EXP05B | [05b_density_weighting.ipynb](notebooks/05b_density_weighting.ipynb) | `experiments.exp05_ablation --study B` | Chưa xác minh hosted execution / chưa có link public | Offline cùng scope; study group riêng |

Core đã chạy đủ **610 cấu hình**: 450 EXP05A và160 EXP05B, 200 core samples/class,
10 dataset seeds độc lập100–109, k20, K2. Raw ARI/NMI/ACC, diagnostics, statistics,
failure tables và PNG/PDF nằm tại `results/exp05_custom_ablation/core/`.
**227 tests passed**; mọi intermediate/metric của610 Core runs được kiểm tra lại.
Smoke riêng có26 completed và2 mathematical infeasibility, không dùng làm final evidence.

Việc dọn trường phiên bản nền tảng cũ trong `src/experiment_store.py` làm đổi
fingerprint tính theo từng byte dù không đổi công thức khoa học. Khi chỉ xem
Core/Extended đã bàn giao, bootstrap EXP05 tự chọn snapshot nguồn khớp manifest
và kiểm tra toàn bộ source/config hashes cùng phiên bản thư viện số; cell in rõ
review root. Loader kiểm tra kết quả giữ nguyên, không sửa manifest/metrics hay
nới hash. Chạy smoke/full mới dùng checkout hiện tại qua subprocess và output
mới. Khởi động lại kernel trước khi đổi nguồn review. Xem [chi tiết provenance](docs/platform_cleanup.md).

Xem [hướng dẫn đầy đủ và công thức](docs/exp05_reproducibility.md),
[paper audit](docs/exp05_paper_audit.md), [scientific findings](docs/exp05_findings.md),
[IEEE-ready summary](docs/exp05_ieee_summary.md) và
[delivery record](docs/exp05_delivery.md). Findings giữ cả negative results;
không mặc định Rank hay Density luôn tốt hơn. Extended có cấu hình riêng và
trạng thái thực thi được ghi trong delivery record.

```powershell
# Dependencies EXP05 gọn, dùng được cho hosted Linux (không có pywinpty).
uv pip install --python .venv\Scripts\python.exe -r requirements-exp05.txt
.\.venv\Scripts\python.exe -m pytest -q

# Fresh smoke/Core; mỗi phạm vi dùng output mới.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode smoke --output results/exp05_custom_ablation/my_smoke --wandb disabled
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode core --output results/exp05_custom_ablation/my_core --wandb disabled

# Resume/verify run được tạo bằng checkout hiện tại; thay my_core bằng run của bạn.
.\.venv\Scripts\python.exe -m scripts.run_exp05_windows --mode resume --output results/exp05_custom_ablation/my_core --wandb disabled
.\.venv\Scripts\python.exe -m scripts.verify_exp05_outputs --output results/exp05_custom_ablation/my_core --report results/exp05_custom_ablation/verification/my_core.json
# Notebook review Core đã bàn giao bằng snapshot nguồn được xác minh.
.\.venv\Scripts\python.exe -m jupyterlab notebooks/05a_dependency_weighting.ipynb
.\.venv\Scripts\python.exe -m jupyterlab notebooks/05b_density_weighting.ipynb
```

Hướng dẫn reproduction có commands chạy từng study, Extended, regenerate figures/
tables, cấu hình W&B cache trong workspace, sync offline và thiết lập Google Colab.
Không có public links giả. `results/` vẫn bị ignore theo quy tắc có sẵn; cần lưu
artifacts kèm bản nộp hoặc chạy lại theo frozen configs.

## EXP06 — New Dataset Evaluation

Đánh giá mở rộng trên [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine)
(178×13, C=3) và [full UCI Optdigits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits)
(.tra + .tes, 5.620×64, C=10), ngoài Table 1 của paper. EXP06 nghiên cứu chất
lượng phân cụm, so sánh baseline, lựa chọn k, modes/compression và runtime.
Giữ full features, featurewise Min-Max, TANGO mặc định; không sử dụng PCA làm
clustering input. K-means, DBSCAN và Agglomerative dùng scikit-learn; KNN-SC
tái sử dụng adapter EXP02. Các baseline nâng cao chưa được xác minh vẫn ghi
unavailable, không thay bằng thuật toán khác dưới cùng tên.

| Experiment | Notebook | Runner | Hosted / tracking |
|---|---|---|---|
| EXP06 | [06_new_dataset_evaluation.ipynb](notebooks/06_new_dataset_evaluation.ipynb) | `experiments.exp06_new_datasets` | Colab compatibility implemented; hosted execution chưa xác minh. W&B group `EXP06-New-Dataset-Evaluation`, project `tango-reproduction`; offline logs cần sync. |

Notebook mặc định **smoke**, hỗ trợ **full** và **load_results**, Drive/cache
tùy chọn, checkpoint từng cấu hình và resume kiểm tra hashes. Full plan cố
định 217 candidates/dataset, gồm TANGO và KNN-SC k=2,…,100. Protocol B khóa
Silhouette selection trước external scoring; Protocol A chọn ARI rồi NMI/ACC
từ cùng eligible pool. Known C được cung cấp; đây không phải supervised
held-out evaluation. Repeated evaluation dùng selected configurations đã khóa
với seeds 42,123,2025,2026,3407; không chọn lại k hay seed tốt nhất.

```powershell
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode smoke --output results/exp06/smoke --cache-dir data/exp06 --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --wandb offline
# Resume chỉ Optdigits; completed/invalid được giữ, failed cần --retry-failed.
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode full --output results/exp06/full --cache-dir data/exp06 --datasets optdigits --wandb offline
.\.venv\Scripts\python.exe -m experiments.exp06_new_datasets --mode load_results --output results/exp06/full
.\.venv\Scripts\python.exe -m scripts.verify_exp06_outputs --output results/exp06/full --report results/exp06/verification/full.json
```

Đọc [hướng dẫn Colab từng cell và resume](docs/exp06_reproducibility.md),
[paper audit và giới hạn phương pháp](docs/exp06_paper_audit.md),
[nội dung IEEE](docs/exp06_ieee_summary.md) và
[hồ sơ bàn giao](docs/exp06_delivery.md). Artifacts tại `results/exp06/` gồm
actual predictions, hashes, selection locks, completion/failure tables, PNG/PDF,
diagnostics, repeated metrics và W&B offline directories. Kết quả/metadata có
thể được lưu trong Drive; dữ liệu cache tự tải nằm ngoài Git theo convention.
Không tự động push/publish. Notebook EXP06 chưa được push nên chưa có link
GitHub/Colab tới phiên bản mới; chưa có W&B public URL được xác minh.

Full local đã chạy đủ434 search +40 repeat runs:448 completed,26 invalid,
0 failed/pending;269 tests passed. [Phân tích RQ1–RQ6](docs/exp06_findings.md)
giữ cả việc Ward tốt hơn TANGO trên Wine và khoảng cách oracle/Silhouette.
Notebook lưu outputs thật từ local full-artifact review bằng fresh kernel;
config mặc định vẫn là smoke. Colab hosted execution và W&B sync còn pending.
Hai fits đi qua gián đoạn tool host được giữ raw times và đánh dấu riêng khi
phân tích tốc độ. Source/results archives có trong `results/exp06/delivery/`.

Thêm runner làm thay đổi fingerprint toàn cục của workflows cũ; giữ nguyên
artifacts EXP01–EXP05 và dùng nguồn/snapshot đã khớp manifest của chúng theo
hướng dẫn có sẵn. EXP06 có fingerprint nguồn tính toán riêng, không phụ thuộc
việc sửa hình hoặc tài liệu.

## Academic integrity

Implementation và tests được xây độc lập từ paper bằng Python, NumPy/SciPy/scikit-learn; không sao chép, dịch, sửa trực tiếp, import hoặc sử dụng lại source code TANGO của tác giả hay bên thứ ba. Có AI hỗ trợ triển khai và tài liệu; sinh viên cần tự đọc, kiểm chứng và giải thích mọi thành phần khi vấn đáp.

**Chưa thực hiện reference verification với mã nguồn chính thức.** So sánh WDBC với Table 2 chỉ là paper-result comparison. Mọi verification sau này phải thực hiện trong môi trường tham chiếu riêng sau khi lưu trạng thái independent implementation, không đưa source tham chiếu vào `src/`.

Bản archive và SHA256 manifest của trạng thái độc lập được lưu trong
`results/validation/independent_implementation.zip` và
`independent_implementation_manifest.json`; có thể tạo bản ghi mới bằng
`.\.venv\Scripts\python.exe scripts\record_independent_state.py`.

## Trích dẫn

Haowen Ma, Zhiguo Long, Hua Meng. *TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization*. Proceedings of the 42nd International Conference on Machine Learning, PMLR 267:42062–42080, 2025. [PMLR paper page](https://proceedings.mlr.press/v267/ma25n.html), [PDF local](paper/TANGO.pdf).

```bibtex
@inproceedings{pmlr-v267-ma25n,
  title = {{TANGO}: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut Optimization},
  author = {Ma, Haowen and Long, Zhiguo and Meng, Hua},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  pages = {42062--42080},
  year = {2025},
  volume = {267},
  series = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url = {https://proceedings.mlr.press/v267/ma25n.html}
}
```
