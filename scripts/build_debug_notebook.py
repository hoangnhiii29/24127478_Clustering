"""Build the educational Jupyter notebook without copying core TANGO code.

Run with the project interpreter. The generated notebook must then be cleanly
executed by ``scripts/execute_debug_notebook.py`` to populate real outputs.
"""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import environment_cells
from scripts.notebook_control_cells import with_controls


def build_notebook():
    """Return an unexecuted notebook explaining the three TANGO stages.

    Returns
    -------
    nbformat.NotebookNode
        Portable notebook with Vietnamese explanations and executable cells.
    """
    cells = []

    def markdown(source):
        cells.append(nbf.v4.new_markdown_cell(dedent(source).strip()))

    def code(source):
        cells.append(nbf.v4.new_code_cell(dedent(source).strip()))

    markdown(r"""
    # 1. Introduction — khám phá TANGO từng bước

    Notebook này giúp kiểm chứng và giải thích implementation độc lập của
    **TANGO: Clustering with Typicality-Aware Nonlocal Mode-Seeking and Graph-Cut
    Optimization** (Ma, Long và Meng, ICML 2025). Nguồn lý thuyết là
    `paper/TANGO.pdf`; core algorithm được import từ `src/`, không cài đặt lại
    trong notebook. Các hình dưới đây được tạo từ dữ liệu và output thực tế.

    | Giai đoạn | Dòng xử lý | Paper |
    |---|---|---|
    | Local Structure Exploration | KNN → weighted SNN A → density → leader/rank/B | Definition 1–4, Eq. (3)–(6) |
    | Global Structure Exploration | Typicality → cắt dependency → modes/sub-clusters | Eq. (1)–(2), Algorithm 2 |
    | Global Similarity Exploration | Contracted graph → Kruskal PBSim → spectral → labels | Definition 5, Eq. (7), Algorithm 3 |

    `k` xác định lân cận dùng để xây dựng cấu trúc địa phương. `n_modes` là số
    sub-cluster thuật toán tự tìm sau khi cắt dependency. `n_clusters` là số cụm
    cuối được yêu cầu ở bước aggregation; không dùng để chọn trước số mode.
    Đây là debug/smoke experiment, không phải tái hiện chính xác Figure 4.
    """)
    markdown(r"""
    # 2. Environment setup and imports

    **Local:** chọn kernel `.venv` trong VS Code hoặc mở bằng
    `.\.venv\Scripts\python.exe -m jupyterlab`. Không cài lại thư viện từ notebook
    trên máy local. Có thể chạy sạch và lưu output bằng:
    `.\.venv\Scripts\python.exe scripts/execute_debug_notebook.py --runs 2`.

    **Google Colab (CPU):** điền `SOURCE_REF` ở Cell A thành commit SHA đầy đủ đã
    publish chứa notebook/helper mới và dùng setup chung bên dưới. Cell này clone đúng source
    revision khi cần và cài **`requirements-colab.txt`** với các phiên bản đã pin;
    Python phải >=3.11. Nếu runtime đã import phiên bản khác, restart runtime
    sau khi cài. Không cần GPU. Trên local cũng dùng môi trường khớp cùng file
    portable requirements; `requirements.txt` là Windows freeze tham khảo.

    Setup in ra phiên bản thực tế và từ chối môi trường không khớp pins. Google
    Colab **chưa được xác minh bằng lần chạy local**; chỉ ghi hosted execution
    khi đã chạy thật trên Colab. Debug luôn thực hiện cấu hình smoke bên dưới
    và tạo W&B run trong output directory mới theo cấu hình ở Cell A. Auto chọn
    online khi xác thực được, còn lại offline. Kết quả debug không phải historical review.
    Root tự tìm theo working directory/các thư mục cha; có thể đặt biến môi trường
    `TANGO_PROJECT_ROOT` trỏ tới repository khi lưu notebook ở vị trí khác.
    """)
    cells.extend(environment_cells())
    code(r"""
    import importlib.metadata as metadata
    import json
    import os
    import platform
    import sys
    import time
    import warnings
    from datetime import datetime, timezone
    from pathlib import Path

    import matplotlib.pyplot as plt
    import networkx as nx
    import numpy as np
    import pandas as pd
    from IPython.display import Markdown, display
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components, laplacian
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import MinMaxScaler

    candidates = []
    if os.environ.get("TANGO_PROJECT_ROOT"):
        candidates.append(Path(os.environ["TANGO_PROJECT_ROOT"]).expanduser())
    candidates.extend([Path.cwd(), *Path.cwd().parents])
    PROJECT_ROOT = next(
        (candidate.resolve() for candidate in candidates
         if (candidate / "src" / "model.py").is_file()
         and (candidate / "requirements.txt").is_file()), None
    )
    if PROJECT_ROOT is None:
        raise RuntimeError("Open this notebook inside the repository or set TANGO_PROJECT_ROOT")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.model import TANGO
    from src.dependency import build_dependency_matrix
    from src.typicality import compute_typicality, find_modes
    from src.path_similarity import kruskal_path_similarity
    from src.metrics import evaluate_clustering
    from scripts.validation_common import make_validation_dataset

    package_names = ["numpy", "scipy", "scikit-learn", "pandas", "matplotlib",
                     "networkx", "nbformat", "nbclient", "ipykernel"]
    versions = {package: metadata.version(package) for package in package_names}
    environment = {
        "python": platform.python_version(), "interpreter": sys.executable,
        "platform": platform.platform(), "packages": versions,
        "runtime": "Google Colab" if "google.colab" in sys.modules else "local Jupyter",
    }
    display(pd.DataFrame(versions.items(), columns=["Package", "Version"]))
    print(json.dumps({key: value for key, value in environment.items()
                      if key != "packages"}, indent=2))
    """)
    markdown(r"""
    # 3. Experiment configuration

    Chỉnh tham số ở một cell này rồi **Restart kernel → Run All**. Hỗ trợ
    `blobs`, `moons`, `circles`, `uneven_density`. Số cụm yêu cầu nằm trong cấu hình
    thực nghiệm, không được lấy từ nhãn thật để truyền ngầm vào model.
    Seed cố định cho dataset, spectral K-means và mọi sampling trực quan hóa.
    """)
    code(r"""
    RANDOM_STATE = 42
    DATASET_NAME = "moons"
    N_SAMPLES = 300
    NOISE = 0.05
    K = 15
    N_CLUSTERS = 2
    DISPLAY_POINTS = 60
    POINT_SIZE = 24
    SAVE_FIGURES = True

    CONFIG = {
        "dataset": DATASET_NAME, "n_samples": N_SAMPLES, "noise": NOISE,
        "k": K, "n_clusters": N_CLUSTERS, "random_state": RANDOM_STATE,
        "preprocessing": "MinMaxScaler", "display_points": DISPLAY_POINTS,
    }
    np.random.seed(RANDOM_STATE)
    RESULTS_DIR = Path(os.environ.get("TANGO_DEBUG_OUTPUT", str(PROJECT_ROOT / "results" / ("debug_notebook_" + str(time.time_ns())))))
    FIGURES_DIR = RESULTS_DIR / "figures"
    RESULTS_DIR.mkdir(parents=True, exist_ok=False)
    if SAVE_FIGURES:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 110, "font.family": "DejaVu Sans"})

    def finish_figure(figure, name):
        '''Display a real-data figure and optionally persist a portable PNG.'''
        figure.tight_layout()
        if SAVE_FIGURES:
            figure.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.show()

    display(pd.Series(CONFIG, name="Configuration").to_frame())
    """)
    markdown(r"""
    # 4. Dataset and preprocessing

    Min-Max normalization thực hiện **ngoài** TANGO, phù hợp Section 5.2.
    Nhãn `y_true` chỉ dùng để vẽ ground truth và đánh giá. Không truyền nhãn vào
    `fit`/`fit_predict`. Dữ liệu chiều 2 thuận tiện quan sát; các khoảng cách mà
    thuật toán dùng là khoảng cách trên dữ liệu sau preprocessing.
    """)
    code(r"""
    X_raw, y_true, dataset_cluster_count = make_validation_dataset(
        DATASET_NAME, n_samples=N_SAMPLES, random_state=RANDOM_STATE, noise=NOISE
    )
    X = MinMaxScaler().fit_transform(X_raw)
    print({"samples": X.shape[0], "features": X.shape[1],
           "ground_truth_classes": int(np.unique(y_true).size),
           "configured_target_clusters": N_CLUSTERS})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, points, title in zip(axes, [X_raw, X], ["Raw data / ground truth", "Min-Max data / ground truth"]):
        ax.scatter(points[:, 0], points[:, 1], c=y_true, s=POINT_SIZE, cmap="tab10")
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", aspect="equal")
    finish_figure(fig, "01_dataset")
    """)
    markdown(r"""
    # 5. KNN and shared nearest neighbors — Definition 1

    Tính model một lần và đọc lại các kết quả trung gian ở các mục tiếp theo.
    `TANGO.fit_predict` điều phối trực tiếp các hàm trong `src/`, trong đó
    `src.similarity.build_similarity` xây A và lưu kết quả KNN để không tính lại.
    Warning được thu lại **và hiển thị đầy đủ**, đồng thời ghi vào artifact.

    $N_k(x_i)$ không chứa chính $i$ nhưng vẫn chứa các mẫu khác có cùng tọa độ.
    Tie khoảng cách chọn index nhỏ trước, kể cả tại biên k. Shared nearest
    neighbors là $N_k(x_i)\cap N_k(x_j)$; chỉ xét similarity khi có quan hệ KNN
    **ít nhất một chiều**. Hai điểm chia sẻ hàng xóm có thể cùng nằm trên cấu
    trúc manifold; chỉ dùng khoảng cách trực tiếp khó mô tả đặc điểm này.
    """)
    code(r"""
    observed_warnings = []
    start_time = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = TANGO(k=K, n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
        y_pred = model.fit_predict(X)
    total_runtime = time.perf_counter() - start_time
    for warning in caught:
        message = f"{warning.category.__name__}: {warning.message}"
        observed_warnings.append(message)
        print("Model warning:", message)
    print("Captured model warnings:", len(caught))
    A = model.A_
    rho = model.rho_
    leaders = model.leaders_
    typicality = model.typicality_
    q = model.n_modes_
    knn = model.knn_indices_
    knn_distances = model.knn_distances_
    print("Global maximum KNN distance d_max =", model.d_max_)
    selected_points = np.arange(min(3, len(X)))
    display(pd.DataFrame([
        {"Point": int(i), "Neighbor": int(j), "Distance": float(distance)}
        for i in selected_points for j, distance in zip(knn[i], knn_distances[i])
    ]))
    pair_i, pair_j = 0, int(knn[0, 0])
    shared_neighbors = np.intersect1d(knn[pair_i], knn[pair_j])
    print({"pair": [pair_i, pair_j], "shared_neighbors": shared_neighbors.tolist(),
           "knn_or_condition": bool(pair_j in knn[pair_i] or pair_i in knn[pair_j])})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].scatter(X[:, 0], X[:, 1], c="lightgray", s=POINT_SIZE)
    for i in range(len(X)):
        for j in knn[i]:
            axes[0].plot(X[[i, j], 0], X[[i, j], 1], color="steelblue", alpha=.07, linewidth=.5)
    axes[0].set_title("Euclidean KNN graph (all samples)")
    axes[1].scatter(X[:, 0], X[:, 1], c="lightgray", s=POINT_SIZE)
    for point, color, marker in [(pair_i, "red", "*"), (pair_j, "blue", "s")]:
        for neighbor in knn[point]:
            axes[1].plot(X[[point, neighbor], 0], X[[point, neighbor], 1], color=color, alpha=.4)
        axes[1].scatter(*X[point], c=color, marker=marker, s=130, label=f"Point {point}")
    axes[1].scatter(X[shared_neighbors, 0], X[shared_neighbors, 1],
                    s=80, facecolors="none", edgecolors="green", label="Shared neighbors")
    axes[1].legend(fontsize=8)
    axes[1].set_title("One KNN pair and its shared neighbors")
    for ax in axes:
        ax.set(xlabel="Feature 1", ylabel="Feature 2", aspect="equal")
    finish_figure(fig, "02_knn_shared_neighbors")
    """)
    markdown(r"""
    # 6. Similarity matrix — Definition 1

    Với mỗi cặp đủ điều kiện OR:
    $$A_{ij}=\sum_{p\in N_k(x_i)\cap N_k(x_j)}
    \exp\left[-\left(\frac{d(p,x_i)+d(p,x_j)}{2d_{\max}}\right)^2\right].$$
    $d_{\max}$ là maximum trên **các cạnh KNN toàn dataset**. Mỗi shared neighbor
    đóng góp một exponential term tùy khoảng cách tới hai đầu mút; tổng có thể
    lớn hơn 1. Không chia A cho maximum và không clip A. Core lưu CSR; heatmap
    dưới đây chỉ densify một lát cắt nhỏ được giới hạn bởi `DISPLAY_POINTS`.
    """)
    code(r"""
    symmetry_difference = A - A.T
    similarity_checks = {
        "CSR": sparse.isspmatrix_csr(A),
        "symmetric": bool(symmetry_difference.nnz == 0 or
                          np.max(np.abs(symmetry_difference.data)) < 1e-12),
        "nonnegative": bool(np.all(A.data >= 0)),
        "zero_diagonal": bool(np.all(A.diagonal() == 0)),
    }
    print({"shape": A.shape, "nnz": A.nnz,
           "sparsity": 1 - A.nnz / (A.shape[0] ** 2),
           "maximum_similarity": float(A.max()), **similarity_checks})
    display_indices = np.arange(min(DISPLAY_POINTS, len(X)))
    small_similarity = A[display_indices][:, display_indices].toarray()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    image = axes[0].imshow(small_similarity, cmap="viridis", aspect="auto")
    fig.colorbar(image, ax=axes[0], label="Weighted SNN similarity")
    axes[0].set(title="A: bounded subset", xlabel="Sample index", ylabel="Sample index")
    graph_edges = sparse.triu(A, k=1).tocoo()
    axes[1].scatter(X[:, 0], X[:, 1], c="lightgray", s=POINT_SIZE)
    for i, j, weight in zip(graph_edges.row, graph_edges.col, graph_edges.data):
        axes[1].plot(X[[i, j], 0], X[[i, j], 1], color="teal", alpha=.1, linewidth=.4)
    axes[1].set(title="Positive weighted SNN graph", aspect="equal")
    finish_figure(fig, "03_similarity")
    """)
    markdown(r"""
    # 7. Density estimation — Definition 2, Equation (3)

    Lấy $k$ similarity lớn nhất **trên toàn hàng A**, không lấy mặc định $k$
    Euclidean neighbors. Các phần tử thiếu là 0. Gọi tổng đó là $s_i$ thì
    $\rho_i=s_i/\max_j s_j$. Chia maximum giữ tỷ lệ mật độ tương đối và cho
    $\rho\in[0,1]$, maximum bằng 1 khi graph có similarity dương. Đây không phải
    Min-Max scaling của density. Hàng A có thể chứa reverse-KNN neighbors mà
    không thuộc danh sách KNN ban đầu của điểm đó.
    """)
    code(r"""
    density_table = pd.DataFrame({"Point": np.arange(len(X)), "Density": rho})
    display(density_table)
    display(density_table.nlargest(10, "Density"))
    print({"minimum": float(rho.min()), "maximum": float(rho.max()),
           "mean": float(rho.mean()), "inside_unit_interval": bool(np.all((rho >= 0) & (rho <= 1)))})
    row_zero = A.getrow(0)
    top_order = np.lexsort((row_zero.indices, -row_zero.data))[:K]
    print({"point": 0, "euclidean_knn": knn[0].tolist(),
           "top_similarity_neighbors": row_zero.indices[top_order].tolist()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    density_scatter = axes[0].scatter(X[:, 0], X[:, 1], c=rho, s=POINT_SIZE, cmap="viridis")
    fig.colorbar(density_scatter, ax=axes[0], label="rho")
    axes[0].set(title="Normalized density", aspect="equal")
    axes[1].hist(rho, bins="auto", color="teal", alpha=.8)
    axes[1].set(xlabel="rho", ylabel="Number of points", title="Density distribution")
    finish_figure(fig, "04_density")
    """)
    markdown(r"""
    # 8. Leader, rank and dependency graph — Definitions 3–4, Equations (4)–(6)

    Leader của $i$ là điểm có similarity lớn nhất trong các ứng viên
    $\rho_j>\rho_i$, $A_{ij}>0$; chỉ có tối đa một leader. Không chọn theo
    maximum density. Rank là vị trí của leader trong **mọi** neighbor có similarity
    dương, kể cả những điểm không đủ density. Tie similarity chọn index tăng dần.
    $$B_{i,\mathrm{leader}(i)}=\exp[-(\mathrm{rank}(i)/\max\mathrm{rank})^2].$$
    Maximum rank dùng chung toàn dataset. Rank thay cho giá trị similarity nhằm
    giảm thiên vị phụ thuộc vào vùng dày. Mọi cạnh tăng density nghiêm ngặt nên
    không thể quay về điểm cũ để tạo directed cycle. Các điểm không có leader có
    rank=weight=0. Hàm vẽ dưới chỉ vẽ mũi tên, không tính dependency.
    """)
    code(r"""
    has_leader = leaders >= 0
    leader_density = np.full(len(X), np.nan)
    leader_density[has_leader] = rho[leaders[has_leader]]
    dependency_table = pd.DataFrame({
        "Point": np.arange(len(X)), "Density": rho, "Leader": leaders,
        "Leader Density": leader_density, "Rank": model.ranks_,
        "Dependency Weight": model.weights_,
    })
    display(dependency_table)
    print({"with_leader": int(has_leader.sum()), "without_leader": int((~has_leader).sum()),
           "maximum_rank": int(model.ranks_.max())})

    def draw_dependency(ax, parents, colors, title, highlighted=None):
        '''Plot dependency arrows; optional highlights mark edges selected for cuts.'''
        ax.scatter(X[:, 0], X[:, 1], c=colors, s=POINT_SIZE, cmap="tab20")
        highlight_set = set() if highlighted is None else set(highlighted)
        for i, parent in enumerate(parents):
            if parent >= 0:
                ax.annotate("", xy=X[parent], xytext=X[i],
                            arrowprops={"arrowstyle": "->", "lw": .8,
                                        "color": "red" if i in highlight_set else "black",
                                        "alpha": .9 if i in highlight_set else .35})
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", aspect="equal")

    fig, ax = plt.subplots(figsize=(9, 5))
    draw_dependency(ax, leaders, rho, "Original strict-density dependency")
    finish_figure(fig, "05_dependency")
    """)
    markdown(r"""
    # 9. Typicality — Equations (1)–(2), Theorems 1–2, Algorithm 2

    $$T_i=\rho_i+\sum_j B_{ji}T_j,\qquad T=B^\top T+\rho.$$
    Mỗi điểm tích lũy density của chính nó và đóng góp đã có trọng số từ toàn bộ
    descendants thông qua cây dependency. Duyệt density tăng dần đảm bảo $T_i$
    đã đầy đủ trước khi truyền tới leader. Sau khi sort $O(n\log n)$, propagation
    cần $O(n)$; không cần matrix inversion hoặc PageRank lặp. Strict-density DAG
    làm B nilpotent, nên $I-B^\top$ khả nghịch (Theorem 1). Typicality có thể lớn
    hơn 1 và không được chuẩn hóa trong core. Density mô tả tập trung địa phương,
    typicality còn phản ánh cấu trúc toàn basin.
    """)
    code(r"""
    B = build_dependency_matrix(leaders, model.weights_)
    residual = typicality - (B.T @ typicality + rho)
    max_residual = float(np.max(np.abs(residual)))
    typicality_equation_holds = bool(np.allclose(typicality, B.T @ typicality + rho))
    leader_typicality = np.full(len(X), np.nan)
    leader_typicality[has_leader] = typicality[leaders[has_leader]]
    typicality_table = pd.DataFrame({"Point": np.arange(len(X)), "Density": rho,
                                     "Typicality": typicality, "Leader": leaders,
                                     "Leader Typicality": leader_typicality})
    display(typicality_table.nlargest(12, "Typicality"))
    print({"maximum_absolute_residual": max_residual,
           "equation_holds": typicality_equation_holds,
           "maximum_typicality": float(typicality.max())})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    scatter = axes[0].scatter(X[:, 0], X[:, 1], c=typicality, s=POINT_SIZE, cmap="magma")
    fig.colorbar(scatter, ax=axes[0], label="T (unnormalized)")
    axes[0].set(title="Typicality", aspect="equal")
    axes[1].hist(typicality, bins="auto", color="purple", alpha=.7)
    axes[1].set(title="Typicality distribution", xlabel="T", ylabel="Number of points")
    axes[2].scatter(rho, typicality, s=POINT_SIZE, alpha=.7)
    axes[2].set(title="Local density vs global typicality", xlabel="rho", ylabel="T")
    finish_figure(fig, "06_typicality")
    display(Markdown("Residual nhỏ và phép kiểm tra phương trình trả về **" +
                     str(typicality_equation_holds) + "**; đây là kết quả tính từ output thực tế."))
    """)
    markdown(r"""
    # 10. Typicality-aware mode-seeking — Section 4.3, Algorithm 2

    Giữ cạnh $i\to j$ khi $T_i<T_j$. Nếu $T_i\geq T_j$, $j$ có confidence thấp
    hơn hoặc bằng $i$ nên không còn đại diện phù hợp: cắt cạnh và tạo mode tại $i$.
    Điểm ban đầu không có leader cũng là mode. Typicality tính trên graph gốc
    **một lần trước khi cắt**, không cập nhật sau từng cạnh. `leaders_` giữ nguyên;
    `parents_` lưu graph đã cắt. Đi ngược thứ tự density để gán root sau khi parent
    đã biết root. Mỗi điểm nhận đúng một mode và một sub-label liên tục.
    """)
    code(r"""
    cut_points = np.flatnonzero(has_leader & (model.parents_ == -1))
    original_modes = np.flatnonzero(~has_leader)
    print({"original_modes": original_modes.tolist(), "new_modes": cut_points.tolist(),
           "total_modes": q})
    decisions = np.full(len(X), "Root", dtype=object)
    decisions[has_leader] = "Keep"
    decisions[cut_points] = "Break"
    decision_table = pd.DataFrame({
        "Point": np.arange(len(X)), "Leader": leaders,
        "Point Typicality": typicality, "Leader Typicality": leader_typicality,
        "Decision": decisions, "Mode Root": model.roots_, "Sub-cluster": model.sub_labels_,
    })
    display(decision_table)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    draw_dependency(axes[0, 0], leaders, model.sub_labels_, "Before cutting")
    draw_dependency(axes[0, 1], leaders, model.sub_labels_, "Selected cuts (red)", cut_points)
    draw_dependency(axes[1, 0], model.parents_, model.sub_labels_, "After cutting")
    axes[1, 1].scatter(X[:, 0], X[:, 1], c=model.sub_labels_, s=POINT_SIZE, cmap="tab20")
    axes[1, 1].scatter(X[model.modes_, 0], X[model.modes_, 1], c="black", s=130, marker="*", label="Modes")
    axes[1, 1].set(title=f"Mode-centered sub-clusters (q={q})", aspect="equal")
    axes[1, 1].legend()
    finish_figure(fig, "07_modes_and_cuts")
    """)
    markdown(r"""
    # 11. Path-based similarity — Definition 5, Equation (7), Algorithm 3, Appendix A.2

    Co mỗi sub-cluster thành một vertex. Với mỗi cạnh A nối hai sub-cluster khác
    nhau, dùng $C(i,j)=A_{ij}\rho_i\rho_j$; ưu tiên kết nối qua vùng có mật độ cao.
    Nhiều cạnh giữa cùng cặp vertex chỉ cần giữ maximum: thay cạnh yếu bằng cạnh
    mạnh không làm giảm bottleneck của bất kỳ đường đi nào trên graph đã co.
    $$\operatorname{PBSim}(u,v)=\max_{P:u\leadsto v}\min_{e\in P} C(e).$$
    Đây là maximum bottleneck/widest path, không phải tổng shortest-path distance.
    Kruskal xét cạnh giảm dần; khi hai thành phần lần đầu được nối ở weight w,
    mọi cặp vertex ở hai phía có PBSim=w. DSU hỗ trợ tìm và hợp nhất thành phần.
    PBSim dense có chi phí bộ nhớ $O(q^2)$, kể cả khi A sparse.

    **Ambiguity:** paper đặt cạnh nội cụm bằng 1 nhưng A có thể lớn hơn 1. Vì vậy
    contraction không luôn tương đương với cách đọc literal path giữa các mode
    trong graph gốc. Mặc định giữ nguyên $C\geq1$ và dùng contracted graph theo
    Appendix A.2; không lọc cạnh liên cụm chỉ vì weight đúng 1. Xem
    `docs/implementation_notes.md` và unit test phản ví dụ.
    """)
    code(r"""
    edges = model.intercluster_edges_
    edge_table = pd.DataFrame(edges, columns=["Weight", "Sub-cluster u", "Sub-cluster v"])
    display(edge_table.sort_values("Weight", ascending=False).head(20))
    contracted = nx.Graph()
    contracted.add_nodes_from(range(q))
    for weight, u, v in edges:
        contracted.add_edge(int(u), int(v), weight=float(weight))
    component_count = nx.number_connected_components(contracted)
    print({"subclusters": q, "contracted_edges": len(edges),
           "connected_components": component_count,
           "maximum_intercluster_weight": float(max((edge[0] for edge in edges), default=0))})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    mode_positions = {label: X[point] for label, point in enumerate(model.modes_)}
    nx.draw_networkx(contracted, pos=mode_positions, ax=axes[0],
                     node_color=model.mode_labels_, cmap=plt.get_cmap("tab10"),
                     node_size=180, font_size=8, edge_color="gray", width=.8)
    axes[0].set(title="Contracted graph at mode positions", aspect="equal")
    heatmap = axes[1].imshow(model.pbsim_, cmap="viridis", aspect="auto")
    fig.colorbar(heatmap, ax=axes[1], label="Maximum bottleneck similarity")
    axes[1].set(title="PBSim", xlabel="Sub-cluster", ylabel="Sub-cluster")
    finish_figure(fig, "08_path_similarity")

    # Prefer a real indirect path with at least two edges in the fitted graph.
    example = None
    if edges:
        maximum_forest = nx.maximum_spanning_tree(contracted, weight="weight")
        for source in range(q):
            for target in range(source + 1, q):
                if nx.has_path(maximum_forest, source, target):
                    path = nx.shortest_path(maximum_forest, source, target)
                    if len(path) >= 3:
                        weights_on_path = [maximum_forest[a][b]["weight"] for a, b in zip(path, path[1:])]
                        direct = contracted[source][target]["weight"] if contracted.has_edge(source, target) else 0.0
                        example = {"source": source, "target": target, "path": path,
                                   "weights_on_path": weights_on_path,
                                   "direct_weight": direct, "bottleneck": min(weights_on_path),
                                   "PBSim": float(model.pbsim_[source, target])}
                        break
            if example is not None:
                break
    if example is None:
        # Explicit educational example, not an experimental observation.
        educational_edges = [(.8, 0, 1), (.6, 1, 2), (.3, 0, 2)]
        educational_pbsim = kruskal_path_similarity(educational_edges, 3)
        example = {"type": "educational graph (not the dataset)", "source": 0, "target": 2,
                   "path": [0, 1, 2], "weights_on_path": [.8, .6], "direct_weight": .3,
                   "bottleneck": min(.8, .6), "PBSim": float(educational_pbsim[0, 2])}
    display(pd.Series(example, name="Widest-path example").to_frame())
    assert np.isclose(example["bottleneck"], example["PBSim"])
    """)
    markdown(r"""
    # 12. Spectral clustering — Section 4.4, Algorithm 3

    Mỗi vertex là một sub-cluster, affinity $W=\mathrm{PBSim}$. Degree
    $D_{ii}=\sum_j W_{ij}$ và normalized Laplacian
    $L_{sym}=D^{-1/2}(D-W)D^{-1/2}$. Spectral embedding lấy các eigenvectors
    tương ứng eigenvalues nhỏ; K-means trong spectral space tạo nhãn mode.
    Implementation thực tế dùng `SpectralClustering(affinity="precomputed")`
    trên PBSim, không chạy trực tiếp trên X và không tạo RBF mới.

    Hình eigenvectors bên dưới là **phép tính phục vụ giải thích**, không được
    coi là embedding nội bộ chính xác của scikit-learn. Quy ước cho isolated
    vertices ở đây do `scipy.sparse.csgraph.laplacian` quyết định. Các graph không
    liên thông có nhiều zero eigenvalues; partition có thể nhạy với solver và seed.
    Khi q bằng số cụm, model gán một cụm cho mỗi sub-cluster; khi yêu cầu 1 cụm
    thì không cần spectral decomposition. Không tạo thêm mode nếu q nhỏ hơn yêu cầu.
    """)
    code(r"""
    degree = model.pbsim_.sum(axis=1)
    normalized_laplacian = laplacian(model.pbsim_, normed=True)
    eigenvalues, eigenvectors = np.linalg.eigh(normalized_laplacian)
    embedding = eigenvectors[:, :min(N_CLUSTERS, q)]
    if embedding.shape[1] == 1:
        embedding_for_plot = np.column_stack([embedding[:, 0], np.zeros(q)])
    else:
        embedding_for_plot = embedding[:, :2]
    display(pd.DataFrame({"Sub-cluster": np.arange(q), "Degree": degree,
                          "Final label": model.mode_labels_}))
    print("Smallest eigenvalues:", eigenvalues[:min(10, q)])
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(np.arange(len(eigenvalues)), eigenvalues, marker="o", markersize=3)
    axes[0].set(title="Normalized Laplacian eigenvalues", xlabel="Index", ylabel="Eigenvalue")
    laplacian_image = axes[1].imshow(normalized_laplacian, cmap="coolwarm", aspect="auto")
    fig.colorbar(laplacian_image, ax=axes[1])
    axes[1].set(title="Normalized Laplacian", xlabel="Sub-cluster", ylabel="Sub-cluster")
    axes[2].scatter(embedding_for_plot[:, 0], embedding_for_plot[:, 1],
                    c=model.mode_labels_, s=65, cmap="tab10")
    axes[2].set(title="Educational eigenvector embedding", xlabel="Eigenvector 1", ylabel="Eigenvector 2")
    finish_figure(fig, "09_spectral_explanation")
    """)
    markdown(r"""
    # 13. End-to-end TANGO — kiểm tra consistency

    Model đã được fit một lần ở mục 5. Các mục 6–12 phân tích cache của cùng model.
    Chỉ tính lại các phép kiểm tra rẻ (typicality, roots, contracted Kruskal) để
    đối chiếu kết quả module với class điều phối; không lặp lại KNN/SNN. Nhãn cuối
    của một điểm là `mode_labels_[sub_labels_[i]]`. Ba biểu đồ dùng cùng tọa độ,
    kích thước điểm và aspect ratio; nhãn cụm có thể hoán vị giữa các lần chạy.
    """)
    code(r"""
    independently_checked_typicality = compute_typicality(rho, leaders, model.weights_)
    checked_parents, checked_roots, checked_modes, checked_sub_labels = find_modes(rho, leaders, typicality)
    module_consistency = {
        "typicality": bool(np.allclose(independently_checked_typicality, typicality)),
        "parents": bool(np.array_equal(checked_parents, model.parents_)),
        "roots": bool(np.array_equal(checked_roots, model.roots_)),
        "modes": bool(np.array_equal(checked_modes, model.modes_)),
        "sub_labels": bool(np.array_equal(checked_sub_labels, model.sub_labels_)),
        "pbsim": bool(np.allclose(kruskal_path_similarity(edges, q), model.pbsim_)),
        "final_assignment": bool(np.array_equal(y_pred, model.mode_labels_[model.sub_labels_])),
    }
    display(pd.Series(module_consistency, name="Consistent").to_frame())
    assert all(module_consistency.values())
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
    for ax, labels, title in zip(axes, [y_true, model.sub_labels_, y_pred],
                                  ["Ground truth", f"Mode-centered sub-clusters (q={q})", "Final TANGO clusters"]):
        ax.scatter(X[:, 0], X[:, 1], c=labels, s=POINT_SIZE, cmap="tab20")
        ax.set(title=title, xlabel="Feature 1", ylabel="Feature 2", aspect="equal")
    axes[1].scatter(X[model.modes_, 0], X[model.modes_, 1], c="black", marker="*", s=120)
    finish_figure(fig, "10_final_comparison")
    """)
    markdown(r"""
    # 14. Evaluation and reproducibility

    ARI và NMI bất biến khi hoán vị nhãn. ACC dùng Hungarian matching tối ưu giữa
    predicted clusters và ground-truth classes; classification accuracy trực
    tiếp không phù hợp. NMI dùng arithmetic normalization. Metrics được lưu ở
    dạng số thực, chỉ nhân 100 để hiển thị phần trăm. Runtime phụ thuộc máy và
    số thread, không phải bằng chứng tái hiện thời gian trong paper.

    Fit lần thứ hai chỉ phục vụ kiểm tra cùng configuration/seed trong môi trường
    local hiện tại; không chứng minh bitwise reproducibility xuyên hệ điều hành.
    """)
    code(r"""
    metrics = evaluate_clustering(y_true, y_pred)
    summary = {**metrics, "samples": len(X), "modes": q,
               "target_clusters": N_CLUSTERS, "actual_clusters": int(np.unique(y_pred).size),
               "runtime_seconds": total_runtime}
    display(pd.Series(summary, name="Observed result").to_frame())
    display(pd.Series(model.stage_timings_, name="Runtime (seconds)").to_frame())
    with warnings.catch_warnings(record=True) as repeat_caught:
        warnings.simplefilter("always")
        repeated_model = TANGO(k=K, n_clusters=N_CLUSTERS, random_state=RANDOM_STATE)
        repeated_labels = repeated_model.fit_predict(X)
    for warning in repeat_caught:
        message = f"{warning.category.__name__}: {warning.message}"
        observed_warnings.append(message)
        print("Repeat warning:", message)
    reproducibility_ari = float(adjusted_rand_score(y_pred, repeated_labels))
    reproducibility_metrics_match = all(
        np.isclose(metrics[key], evaluate_clustering(y_true, repeated_labels)[key])
        for key in metrics
    )
    print({"repeat_partition_ARI": reproducibility_ari,
           "repeat_metrics_match": reproducibility_metrics_match})

    # Hungarian-aligned labels are only used to highlight errors after fitting.
    true_values, true_inverse = np.unique(y_true, return_inverse=True)
    predicted_values, predicted_inverse = np.unique(y_pred, return_inverse=True)
    contingency = np.zeros((len(true_values), len(predicted_values)), dtype=int)
    np.add.at(contingency, (true_inverse, predicted_inverse), 1)
    true_rows, predicted_columns = linear_sum_assignment(contingency, maximize=True)
    mapping = dict(zip(predicted_columns, true_rows))
    aligned = np.array([mapping.get(int(label), -1) for label in predicted_inverse])
    error_indices = np.flatnonzero(aligned != true_inverse)
    print("Hungarian-aligned error indices:", error_indices.tolist())
    display(Markdown(
        f"Kết quả thực tế: **{q} sub-clusters** được gộp thành **{np.unique(y_pred).size} cụm**, "
        f"ARI={metrics['ARI']:.4f}, NMI={metrics['NMI']:.4f}, ACC={metrics['ACC']:.4f}. "
        f"Sau matching có **{len(error_indices)} điểm sai**. "
        "Nếu có sai lệch, cần xem vị trí các điểm sai, dependency còn giữ và PBSim; "
        "không thể suy ra nguyên nhân chỉ từ ba metric."
    ))
    """)
    markdown(r"""
    # 15. Mathematical validation summary

    Mọi trạng thái dưới đây tính từ output thực tế. Kiểm tra DAG bằng graph gốc
    độc lập với việc strict density ascent đã đủ suy ra DAG về mặt lý thuyết.
    Mỗi mode phải có parent=-1 và mỗi sub-cluster chứa đúng một mode. Không có
    assert metric phải đạt số liệu paper; chỉ assert mathematical invariants và
    consistency. JSON lưu environment, config, warning, metrics và kết quả kiểm
    chứng để có thể đối chiếu lần chạy sau.
    """)
    code(r"""
    original_dependency_graph = nx.DiGraph()
    original_dependency_graph.add_nodes_from(range(len(X)))
    original_dependency_graph.add_edges_from((int(i), int(leaders[i])) for i in np.flatnonzero(has_leader))
    kept = np.flatnonzero(model.parents_ >= 0)
    roots_valid = bool(np.all(np.isin(model.roots_, model.modes_)))
    mode_counts = np.bincount(model.sub_labels_[model.modes_], minlength=q)
    invariants = {
        "Similarity: CSR": similarity_checks["CSR"],
        "Similarity: symmetric": similarity_checks["symmetric"],
        "Similarity: nonnegative": similarity_checks["nonnegative"],
        "Similarity: zero diagonal": similarity_checks["zero_diagonal"],
        "Density: within [0, 1] and maximum 1": bool(np.all((rho >= 0) & (rho <= 1)) and np.isclose(rho.max(), 1)),
        "Dependency: strictly increasing density": bool(np.all(rho[leaders[has_leader]] > rho[has_leader])),
        "Dependency: no directed cycle": bool(nx.is_directed_acyclic_graph(original_dependency_graph)),
        "Typicality: fixed-point equation": typicality_equation_holds,
        "Mode-seeking: kept edges increase typicality": bool(np.all(typicality[kept] < typicality[model.parents_[kept]])),
        "Sub-clusters: every point has one valid root": roots_valid,
        "Sub-clusters: one mode per sub-cluster": bool(np.all(mode_counts == 1)),
        "Sub-clusters: modes have no outgoing edge": bool(np.all(model.parents_[model.modes_] == -1)),
        "Sub-clusters: labels contiguous": bool(np.array_equal(np.unique(model.sub_labels_), np.arange(q))),
        "PBSim: symmetric and nonnegative": bool(np.allclose(model.pbsim_, model.pbsim_.T) and np.all(model.pbsim_ >= 0)),
        "PBSim: zero diagonal": bool(np.all(np.diag(model.pbsim_) == 0)),
        "Final labels: correct length and mapping": bool(len(y_pred) == len(X) and np.array_equal(y_pred, model.mode_labels_[model.sub_labels_])),
        "Final clusters: matches target": bool(np.unique(y_pred).size == N_CLUSTERS),
        "Reproducibility: same partition": bool(np.isclose(reproducibility_ari, 1)),
        "Reproducibility: same metrics": bool(reproducibility_metrics_match),
        "Modules: consistent with class": bool(all(module_consistency.values())),
    }
    invariant_table = pd.DataFrame({"Validation": invariants.keys(),
                                    "Status": ["PASS" if value else "FAIL" for value in invariants.values()]})
    display(invariant_table)
    notebook_validation = {
        "notebook": "notebooks/00_algorithm_debug.ipynb",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": environment, "configuration": CONFIG,
        "random_state": RANDOM_STATE,
        "execution_status": "success" if all(invariants.values()) else "failed_invariants",
        "mathematical_validation": invariants, "maximum_typicality_residual": max_residual,
        "metrics": {key: float(value) for key, value in metrics.items()},
        "number_of_modes": int(q), "actual_clusters": int(np.unique(y_pred).size),
        "runtime_seconds": total_runtime,
        "stage_timings": {key: float(value) for key, value in model.stage_timings_.items()},
        "repeat_partition_ARI": reproducibility_ari,
        "warnings": observed_warnings,
        "google_colab_status": "not_tested" if environment["runtime"] != "Google Colab" else "executed_here",
        "official_reference_verification": "not_performed",
    }
    (RESULTS_DIR / "notebook_validation.json").write_text(
        json.dumps(notebook_validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    assert all(invariants.values()), "Inspect failed validation rows before using this experiment"
    """)
    markdown(r"""
    # 16. W&B tracking

    Ghi ARI/NMI/ACC, typicality residual, scientific invariants, seed, dataset,
    hyperparameters, source identity và numerical environment của lần chạy này.
    Utilities provenance/environment dùng chung với experiment runners. Mỗi
    Run All cần output directory mới (`TANGO_DEBUG_OUTPUT` nếu đặt); không tái
    sử dụng hay ghi đè tracking lịch sử. Cell A chọn auto/online/offline/disabled,
    project và entity; auto xác thực Colab Secrets và giữ offline khi không có key.
    """)
    code(r"""
    import hashlib
    import wandb
    from src.wandb_tracking import init_wandb_run, run_mode, tracking_metadata
    from src.experiment_store import (
        digest_file, environment_metadata, implementation_version, stable_digest,
    )

    debug_sources = {
        "implementation": implementation_version(),
        "debug_dependencies": {
            relative: digest_file(PROJECT_ROOT / relative)
            for relative in (
                "notebooks/00_algorithm_debug.ipynb", "scripts/validation_common.py",
                "scripts/build_debug_notebook.py", "requirements-colab.txt",
            )
        },
    }
    debug_source_identity = {"sha256": stable_digest(debug_sources), **debug_sources}
    numerical_environment = environment_metadata()
    dataset_checksum = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
    with init_wandb_run(
        project=os.environ["WANDB_PROJECT"], entity=os.environ.get("WANDB_ENTITY") or None,
        **tracking_metadata("DEBUG", "smoke", record={
            "dataset": DATASET_NAME, "algorithm": "TANGO", "seed": RANDOM_STATE,
            "parameters": CONFIG}, identity=debug_source_identity["sha256"],
            run_label=RESULTS_DIR.name).init_kwargs(),
        mode=os.environ["TANGO_WANDB_MODE"], dir=str(RESULTS_DIR),
        config={"experiment": "DEBUG", "dataset": DATASET_NAME,
                "seed": RANDOM_STATE, "parameters": CONFIG,
                "dataset_checksum": dataset_checksum,
                "source_identity": debug_source_identity,
                "numerical_environment": numerical_environment},
        settings=wandb.Settings(init_timeout=30),
    ) as debug_run:
        debug_run.log({
            **{key: float(value) for key, value in metrics.items()},
            "maximum_typicality_residual": max_residual,
            "scientific_invariants": {key: bool(value) for key, value in invariants.items()},
            "invariant_count": len(invariants), "invariants_passed": int(sum(invariants.values())),
            "runtime_seconds": total_runtime, "n_modes": int(q),
            "repeat_partition_ARI": reproducibility_ari,
        })
        debug_run.summary["execution_status"] = notebook_validation["execution_status"]
        debug_run.summary["source_fingerprint"] = debug_source_identity["sha256"]
        debug_run_id = debug_run.id
        debug_tracking_mode = run_mode(debug_run, os.environ["TANGO_WANDB_MODE"])
        debug_run_url = debug_run.url if debug_tracking_mode == "online" else None

    offline_records = [
        {"path": path.relative_to(RESULTS_DIR).as_posix(),
         "sha256": digest_file(path), "bytes": path.stat().st_size}
        for path in sorted((RESULTS_DIR / "wandb").glob(f"offline-run-*/run-{debug_run_id}.wandb"))
    ]
    if debug_tracking_mode == "offline":
        assert offline_records, "W&B did not create the required offline tracking record"
    tracking_receipt = {"mode": debug_tracking_mode, "run_id": debug_run_id,
                        "offline_records": offline_records, "synchronized": debug_tracking_mode == "online",
                        "url": debug_run_url, "public_visibility_verified": False,
                        "source_fingerprint": debug_source_identity["sha256"]}
    (RESULTS_DIR / "debug_tracking.json").write_text(
        json.dumps(tracking_receipt, indent=2), encoding="utf-8"
    )
    notebook_validation["tracking"] = tracking_receipt
    notebook_validation["source_identity"] = debug_source_identity
    (RESULTS_DIR / "notebook_validation.json").write_text(
        json.dumps(notebook_validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("W&B evidence:", tracking_receipt)
    """)
    markdown(r"""
    # 17. Conclusion and next steps

    Phần kết luận động ở cell cuối chỉ dựa trên lần chạy này. Kiểm thử local
    không xác nhận mọi dataset, mọi phiên bản thư viện, out-of-sample prediction
    hoặc Google Colab. Appendix C.7.2 mô tả trường hợp disparity density cực lớn
    khiến low-density points giữ dependency sai. Hai ambiguity cần nhớ khi vấn
    đáp: tie-breaking không do paper quy định; co graph với cạnh nội cụm 1 không
    luôn tương đương literal Definition 5 nếu cạnh liên cụm lớn hơn 1.

    Trước main benchmark: xem `docs/results_and_limitations.md`, kiểm tra các warning,
    xác minh môi trường Colab và dữ liệu/hyperparameters, rồi mới bổ sung baseline,
    ablation theo phạm vi đồ án và deliberate W&B publication. Implementation chính thức chưa được dùng
    để đối chiếu; không suy diễn rằng kết quả đã khớp reference code.
    """)
    code(r"""
    passed_count = sum(invariants.values())
    display(Markdown(
        f"Đã kiểm chứng **{passed_count}/{len(invariants)} invariants/checks**, "
        f"maximum typicality residual **{max_residual:.3e}**. "
        f"Số warning được ghi nhận: **{len(observed_warnings)}**. "
        f"Partition ARI giữa hai lần fit cùng seed: **{reproducibility_ari:.6f}**. "
        "Các output và JSON được tạo từ core implementation hiện tại. "
        "Đây là xác nhận cho cấu hình đang hiển thị, không phải tuyên bố benchmark tổng quát."
    ))
    print("Validation artifact:", RESULTS_DIR / "notebook_validation.json")
    """)

    notebook = nbf.v4.new_notebook(cells=with_controls(cells, "DEBUG"))
    notebook.metadata = {
        "kernelspec": {"display_name": "Python 3 (TANGO .venv)",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    return notebook


def main():
    """Write the unexecuted notebook under the current repository root."""
    root = Path(__file__).resolve().parents[1]
    output = root / "notebooks" / "00_algorithm_debug.ipynb"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(nbf.writes(build_notebook()), encoding="utf-8", newline="\n")
    print(f"Created {output}")


if __name__ == "__main__":
    main()
