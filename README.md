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

Notebook debug lịch sử sử dụng **Jupyter/Google Colab**. Theo yêu cầu EXP01–EXP04 hiện tại, bốn notebook thực nghiệm mới sử dụng **marimo**, phù hợp rubric; hướng dẫn Jupyter bên dưới chỉ dành cho `00_algorithm_debug.ipynb`.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

Mở `notebooks/00_algorithm_debug.ipynb`, chọn kernel của `.venv`, rồi **Restart Kernel and Run All Cells**. Tập trung dataset/seed/k/target clusters ở configuration cell. Notebook import trực tiếp `src/`, giải thích và vẽ các stages, kiểm tra mathematical invariants, rồi báo ARI/NMI/ACC. Outputs đã lưu cần được đọc cùng environment/configuration của lần chạy.

Để tự clean-execute bản mới qua command line:

```powershell
.\.venv\Scripts\python.exe scripts\execute_debug_notebook.py --runs 2
```

Script này chọn đúng interpreter đang chạy, dùng fresh kernels và lưu output
trở lại notebook. Cũng có thể dùng nbconvert nếu kernel `.venv` đã được cấu hình:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=600 --output 00_algorithm_debug.executed.ipynb notebooks\00_algorithm_debug.ipynb
```

Google Colab: tải repository lên runtime hoặc clone **URL repository thật của nhóm** khi đã công bố, chuyển working directory đến thư mục chứa `src/`, rồi mở notebook và Run All. Không cần GPU hoặc mount Drive. Chưa có URL public được cung cấp nên không đưa link giả. Windows freeze chứa packages riêng Windows như `pywinpty`; trên Colab dùng các dependency cần thiết, chẳng hạn:

```python
%pip install numpy scipy scikit-learn pandas matplotlib seaborn
```

Cell environment của notebook tìm project root hoặc cho phép cấu hình root, không hardcode đường dẫn Windows. Không tự cài lại packages khi chạy local. Chạy sạch ở local không đồng nghĩa đã kiểm thử Colab; trạng thái Colab được ghi trung thực trong validation report.

## Lưu ý toán học và phạm vi

A là sparse weighted SNN và có thể >1. Default PBSim tuân theo contracted procedure trong Algorithm 3/Appendix A.2, giữ nguyên density-weighted inter-cluster weights. Khi weights >1, procedure này không luôn trùng literal Definition 5 với intra-cluster weight=1; xem [phân tích và phản ví dụ](docs/implementation_notes.md).

Model báo lỗi rõ khi công thức không xác định, không đủ modes để gộp thành số cụm yêu cầu hoặc affinity toàn 0 trong trường hợp cần spectral aggregation. Graph không liên thông được cảnh báo. Không tự tạo cạnh, đổi k hoặc ép metric giống paper. Dense PBSim tốn O(q²), đáng chú ý khi q gần n.

Phạm vi validation ban đầu gồm core, synthetic smoke tests, WDBC và debug notebook. Phần EXP01–EXP04 mới có runner độc lập, dữ liệu gốc gồm đặc trưng AE, checkpoint/resume, provenance, notebook marimo và W&B offline/online. Trạng thái thực thi và phần chưa hoàn tất được ghi trong [báo cáo tái lập](docs/experimental_reproduction_report.md); không diễn giải smoke hoặc benchmark còn thiếu baseline thành full reproduction. [Thiết kế thuật toán](docs/algorithm_design.md) có mapping công thức và complexity; [ghi chú triển khai](docs/implementation_notes.md) mô tả core và lịch sử validation.

## EXP01–EXP04

Đọc [hướng dẫn PowerShell](docs/reproduction_execution.md), [kế hoạch và audit](docs/reproduction_plan.md), [provenance dữ liệu/baseline](docs/dataset_and_baseline_provenance.md) và [mâu thuẫn trong paper](references/paper_discrepancies.md).

Phần grid còn lại đã có [tiến trình tiếp tục và log](docs/continuation_status.md). Báo cáo là snapshot có timestamp; theo dõi state để xem số lượng mới nhất.

```powershell
.\.venv\Scripts\python.exe -m scripts.prepare_datasets
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode smoke --stage reported --output results/reproduction/my_exp02_smoke
.\.venv\Scripts\python.exe -m marimo edit notebooks/02_real_world_benchmark.py
```

| Experiment | Notebook marimo | Runner |
|---|---|---|
| EXP01 | [01_synthetic_datasets.py](notebooks/01_synthetic_datasets.py) | `experiments.exp01_synthetic` |
| EXP02 | [02_real_world_benchmark.py](notebooks/02_real_world_benchmark.py) | `experiments.exp02_benchmark` |
| EXP03 | [03_parameter_sensitivity.py](notebooks/03_parameter_sensitivity.py) | `experiments.exp03_sensitivity` |
| EXP04 | [04_original_ablation.py](notebooks/04_original_ablation.py) | `experiments.exp04_ablation` |

Chưa có link Molab hoặc W&B public được cung cấp; không tạo link giả hoặc tự công bố tài nguyên. Các notebook đọc kết quả đã lưu và kiểm tra provenance, nên không cần giữ UI mở khi chạy benchmark. Data loader chỉ tải data assets từ commit cố định của tác giả, không tải mã thuật toán TANGO. Baseline chưa khả dụng được ghi rõ; KNN-SC dùng scikit-learn và không được tuyên bố là tự cài đặt.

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
