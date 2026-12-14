"""Build the explained, portable EXP06 Jupyter notebook without executing it."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import write_notebook


ROOT = Path(__file__).resolve().parents[1]


def markdown(source):
    """Create one consistently indented explanatory Markdown cell."""
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def code(source):
    """Create one Python cell; scientific implementation stays in src/."""
    return nbf.v4.new_code_cell(dedent(source).strip())


def build():
    """Write all 27 EXP06 sections; the safe default executes smoke only."""
    cells = [markdown(r"""
        # EXP06 — New Dataset Evaluation: Wine và Optical Digits

        ## 1. Giới thiệu thực nghiệm

        Đánh giá implementation TANGO độc lập trên Wine và **full UCI Optdigits**,
        hai dataset không xuất hiện trong Table 1 của paper. Đây là external
        dataset evaluation do nhóm thiết kế, không phải tái lập Figure 5/Table 2.
        Notebook dùng Jupyter và Google Colab; thuật toán nằm trong `src/`.
        Mặc định `smoke` kiểm tra pipeline. Kết quả smoke không phải benchmark cuối.
        """), markdown("""
        ## 2. Mục tiêu nghiên cứu

        RQ1: chất lượng trên dataset mới; RQ2: so sánh baseline cùng dữ liệu;
        RQ3: ảnh hưởng của đặc điểm Wine/Optdigits; RQ4: độ nhạy theo k;
        RQ5: chọn k bằng Silhouette khi biết trước số cụm; RQ6: modes, mức thu gọn
        đồ thị và thời gian. Các khác biệt giữa hai dataset không xác định nguyên
        nhân riêng lẻ từ số mẫu hoặc số chiều. Mọi kết luận dựa trên runs thực tế.
        """), markdown(r"""
        ## 3. Đối chiếu paper gốc

        Đọc `paper/TANGO.pdf`: Sections 4.1–4.5, Definitions 1–5,
        Equations (1)–(7), Algorithms 2–3; Section 5.2, Table 1, Figure 5/Table 2;
        Appendices C.1/C.2/C.4/C.5/C.7.2; Section 6. Mapping chi tiết ở
        `docs/exp06_paper_audit.md`. Giữ default contracted Algorithm 3/A.2:
        raw SNN A có thể vượt 1 nên không khẳng định luôn tương đương literal
        point-level Definition 5 với intra weight bằng 1. Không đổi core để ép score.
        """), markdown("""
        ## 4. Thiết kế thực nghiệm

        Wine: 178 × 13, C=3. Optdigits: 3.823 train + 1.797 test = 5.620 × 64,
        C=10; ghép hai phần để clustering toàn dataset, không phải supervised
        train/test. Không dùng `load_digits()` thay full Optdigits. Giữ duplicates,
        constant features và toàn bộ observations. Featurewise Min-Max [0,1]
        giống Section 5.2; PCA chỉ trực quan, không đưa vào clustering.

        Minimum benchmark: TANGO, KNN-SC, K-means, DBSCAN, Agglomerative.
        Search một seed cố định; khóa lựa chọn B trước A rồi repeated evaluation
        trên seeds đã định trước. Grid không thay theo EDA có nhãn hoặc kết quả.
        """), markdown("""
        ## 5. Thiết lập môi trường

        Local: chọn kernel `.venv` của repository. Colab: chọn **CPU runtime**.
        Nếu đã upload/clone toàn repository, đặt `TANGO_PROJECT_ROOT` hoặc chuyển
        working directory đến root. Nếu chỉ mở notebook từ GitHub, sửa `REPO_URL`
        và `SOURCE_REF` bên dưới bằng URL thật và commit chứa source EXP06 đã push.
        Giữ trống khi dùng checkout có sẵn. Cell chỉ clone vào thư mục mới;
        existing checkout phải đúng source pin, không tự chuyển branch.

        Dependency Colab dùng `requirements-colab.txt`; local không tự cài lại.
        Sau khi cài trên runtime đã import packages, restart runtime rồi Run All.
        Không ghi token hoặc API key vào cells/outputs.
        """), code("""
        import importlib.util
        import os
        from pathlib import Path
        import subprocess
        import sys

        REPO_URL = os.environ.get("TANGO_EXP06_REPO_URL", "")
        SOURCE_REF = os.environ.get("TANGO_EXP06_SOURCE_REF", "")
        try:
            IN_COLAB = importlib.util.find_spec("google.colab") is not None
        except (ImportError, ModuleNotFoundError):
            IN_COLAB = False
        _override = os.environ.get("TANGO_PROJECT_ROOT")
        _candidates = ([Path(_override).expanduser()] if _override else [])
        _candidates += [Path.cwd(), *Path.cwd().parents]
        project_root = next((p.resolve() for p in _candidates
                             if (p / "experiments" / "exp06_new_datasets.py").is_file()
                             and (p / "requirements-colab.txt").is_file()), None)
        if project_root is None and IN_COLAB and REPO_URL and SOURCE_REF:
            _checkout = Path("/content/TANGO_Project")
            if _checkout.exists():
                raise RuntimeError("Checkout path already exists; set TANGO_PROJECT_ROOT "
                                   "to the intended EXP06 checkout or choose a new path.")
            subprocess.run(["git", "clone", "--no-checkout", REPO_URL, str(_checkout)], check=True)
            subprocess.run(["git", "-C", str(_checkout), "checkout", "--detach", SOURCE_REF], check=True)
            project_root = _checkout.resolve()
        if project_root is None:
            raise RuntimeError("Clone/upload the whole EXP06 repository and set TANGO_PROJECT_ROOT; "
                               "or in Colab provide real REPO_URL and SOURCE_REF above.")
        if SOURCE_REF:
            _head = subprocess.check_output(["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True).strip()
            _pin = subprocess.check_output(["git", "-C", str(project_root), "rev-parse", SOURCE_REF + "^{commit}"], text=True).strip()
            if _head != _pin:
                raise RuntimeError("Existing checkout differs from SOURCE_REF; use a separate pinned checkout.")
        os.chdir(project_root)
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        if IN_COLAB:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r",
                            str(project_root / "requirements-colab.txt")], check=True)
        print("Python:", sys.version.split()[0], "| Colab:", IN_COLAB)
        print("Source pin:", SOURCE_REF or "working tree; runner records source fingerprint")
        """), markdown("""
        ## 6. Cấu hình

        Sửa cell này trước Run All. `EXECUTION_MODE`: `smoke`, `full`,
        `load_results`. Smoke/full dùng output riêng. `load_results` trỏ đến đúng
        thư mục artifacts cần xem; không khởi chạy sweep. `DATASETS=("optdigits",)`
        chỉ chạy/tiếp tục Optdigits. `ONLY_CONFIG` là configuration ID có trong
        checkpoint; dùng với `RETRY_FAILED=True` để retry một failed run.
        `MAX_RUNS=None` không giới hạn; đặt số nhỏ để kiểm tra progress/resume.
        W&B mặc định offline, cùng project của đồ án; đổi project/entity theo
        cấu hình thật của nhóm. Seeds/grids nằm trong frozen experiment config.
        """), code("""
        EXECUTION_MODE = os.environ.get("TANGO_EXP06_MODE", "smoke")
        DATASETS = tuple(os.environ.get("TANGO_EXP06_DATASETS", "wine,optdigits").split(","))
        ALGORITHMS = None
        USE_GOOGLE_DRIVE = os.environ.get("TANGO_EXP06_USE_DRIVE", "0") == "1"
        RESUME = True
        RETRY_FAILED = False
        ONLY_CONFIG = None
        MAX_RUNS = None
        DOWNLOAD_DATA = True
        MANUAL_DATASET_PATH = os.environ.get("TANGO_EXP06_MANUAL_PATH") or None
        WANDB_MODE = os.environ.get("TANGO_EXP06_WANDB_MODE", "offline")
        WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "tango-reproduction")
        WANDB_ENTITY = os.environ.get("WANDB_ENTITY") or None
        DRIVE_EXPERIMENT_ROOT = os.environ.get("TANGO_EXP06_DRIVE_ROOT", "/content/drive/MyDrive/TANGO/EXP06")
        _scope = "smoke" if EXECUTION_MODE == "smoke" else "full"
        _storage_root = Path(DRIVE_EXPERIMENT_ROOT) if USE_GOOGLE_DRIVE else project_root / "results" / "exp06"
        OUTPUT_DIR = Path(os.environ.get("TANGO_EXP06_OUTPUT_DIR", str(_storage_root / _scope))).expanduser()
        CACHE_DIR = Path(os.environ.get("TANGO_EXP06_CACHE_DIR", str(_storage_root / "data_cache"))).expanduser()
        if EXECUTION_MODE not in {"smoke", "full", "load_results"}:
            raise ValueError("EXECUTION_MODE must be smoke, full or load_results")
        frozen_config = __import__("json").loads((project_root / "configs" / "exp06.json").read_text(encoding="utf-8"))
        print({"mode": EXECUTION_MODE, "datasets": DATASETS, "output_scope": OUTPUT_DIR.name,
               "resume": RESUME, "retry_failed": RETRY_FAILED, "wandb": WANDB_MODE})
        print("Frozen config:", frozen_config)
        """), markdown("""
        ## 7. Google Colab và lưu trữ

        Khi `USE_GOOGLE_DRIVE=True`, cell mount Drive trong Colab và kiểm tra
        ghi/đọc nhỏ ở output/cache đã chọn. Dùng cùng đường dẫn khi runtime reset.
        Không mount Drive thì `/content/` chỉ là lưu trữ tạm; tải artifacts về hoặc
        cấu hình Drive trước full mode. Local tiếp tục chạy với output trong repo.
        Chọn `WANDB_MODE="online"` sau khi đã xác thực bằng `wandb.login()` hoặc
        biến môi trường/Colab Secrets. Cell không in hay ghi API key.
        """), code("""
        import tempfile
        import shutil

        if USE_GOOGLE_DRIVE:
            if not IN_COLAB:
                raise RuntimeError("USE_GOOGLE_DRIVE requires Colab; use OUTPUT_DIR/CACHE_DIR locally.")
            from google.colab import drive
            drive.mount("/content/drive")
        elif IN_COLAB:
            print("Colab local storage is temporary; persist output/cache before runtime reset.")
        for _directory in (OUTPUT_DIR, CACHE_DIR):
            _directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(mode="w+t", dir=_directory) as _probe:
                _probe.write("exp06-storage-check")
                _probe.seek(0)
                assert _probe.read() == "exp06-storage-check"
            print(_directory.name, "available storage (GiB):",
                  round(shutil.disk_usage(_directory).free / 2**30, 2))
        if WANDB_MODE == "online":
            import wandb
            wandb.login()
        """), markdown("""
        ## 8. Tải dữ liệu

        Loader chung dùng Wine recognition, không phải Wine Quality; full UCI
        Optdigits ghép `.tra` trước `.tes`, giữ sample ID truy vết từng phần.
        Cache cục bộ/Drive hoặc manual path được hỗ trợ; lỗi download báo rõ và
        không thay bằng subset/dữ liệu giả. `load_results` đọc artifacts đã xác
        minh nên bỏ qua việc tải lại dữ liệu ở các cells EDA bên dưới.
        """), code("""
        import json
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        from IPython.display import display, Image, Markdown
        from src.exp06.datasets import load_dataset, preprocess

        loaded_data = {}
        if EXECUTION_MODE != "load_results":
            for _name in DATASETS:
                loaded_data[_name] = load_dataset(_name, cache_dir=CACHE_DIR,
                    manual_path=MANUAL_DATASET_PATH if _name == "optdigits" else None,
                    download=DOWNLOAD_DATA)
            print({name: data.X.shape for name, data in loaded_data.items()})
        else:
            print("load_results: datasets and figures are reviewed from verified artifacts.")
        """), markdown("""
        ## 9. Kiểm tra dataset

        Kiểm tra số mẫu/features/lớp, phân bố lớp, missing/NaN/Inf, duplicates,
        constant features, dtype, ranges và fingerprint. Giữ nguyên duplicates
        vì xóa có thể đổi mật độ; constant features và distance ties được ghi
        nhận. Ground-truth y và metadata định danh không nằm trong feature X.
        """), code("""
        if loaded_data:
            _overview = []
            for _name, _data in loaded_data.items():
                _row = {key: _data.metadata.get(key) for key in (
                    "dataset", "n_samples", "n_features", "n_clusters", "class_distribution",
                    "duplicate_samples", "constant_features", "n_missing", "n_nan", "n_inf", "dtype", "fingerprint")}
                _overview.append(_row)
            display(pd.DataFrame(_overview))
        """), markdown("""
        ## 10. Phân tích khám phá

        Hình có nhãn chỉ mô tả dữ liệu, không quyết định grid hay lựa chọn B.
        Wine: phân bố lớp, feature ranges, tương quan; Optdigits: phân bố lớp,
        pixel values và ảnh đại diện 0–9. PCA trên dữ liệu scaled chỉ trực quan.
        Overlap, kiểu chữ và mật độ khác nhau là giả thuyết cần đối chiếu kết quả.
        """), code("""
        for _name, _data in loaded_data.items():
            _labels, _counts = np.unique(_data.y, return_counts=True)
            _figure, _axes = plt.subplots(1, 2, figsize=(11, 3))
            _axes[0].bar(_labels.astype(str), _counts)
            _axes[0].set(title=f"{_name}: class distribution (description only)", xlabel="Class", ylabel="Samples")
            if _name == "wine":
                _axes[1].plot(np.ptp(_data.X, axis=0), marker="o")
                _axes[1].set(title="Wine: raw feature ranges", xlabel="Feature index", ylabel="Max - min")
                _corr_figure, _corr_axis = plt.subplots(figsize=(5, 4))
                _corr = _corr_axis.imshow(np.corrcoef(_data.X, rowvar=False), vmin=-1, vmax=1, cmap="coolwarm")
                _corr_axis.set(title="Wine: feature correlation", xlabel="Feature", ylabel="Feature")
                _corr_figure.colorbar(_corr, ax=_corr_axis)
            else:
                _axes[1].hist(_data.X.ravel(), bins=np.arange(-0.5, 17.5), edgecolor="white")
                _axes[1].set(title="Optdigits: pixel value distribution", xlabel="Pixel value", ylabel="Frequency")
                _digit_figure, _digit_axes = plt.subplots(1, 10, figsize=(12, 2))
                for _digit, _digit_axis in enumerate(_digit_axes):
                    _sample = _data.X[np.flatnonzero(_data.y == _digit)[0]]
                    _digit_axis.imshow(_sample.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
                    _digit_axis.set_title(str(_digit))
                    _digit_axis.axis("off")
                _digit_figure.suptitle("Optdigits: representative observed samples")
            _figure.tight_layout()
            plt.show()
        """), markdown("""
        ## 11. Tiền xử lý

        Fit MinMaxScaler trên toàn feature matrix của mỗi dataset đúng thiết kế
        transductive clustering; mọi thuật toán nhận cùng X scaled. Giữ 13 Wine
        features và 64 Optdigits features; không AE, feature selection hay resampling.
        Không dùng labels trong preprocessing. PCA 2D bên dưới không thay input.
        """), code("""
        from sklearn.decomposition import PCA

        for _name, _data in loaded_data.items():
            _scaled = preprocess(_data)
            print(_name, "scaled shape:", _scaled.shape, "range:", (float(_scaled.min()), float(_scaled.max())))
            _embedding = PCA(n_components=2, svd_solver="full", random_state=42).fit_transform(_scaled)
            _fig, _ax = plt.subplots(figsize=(5, 4))
            _scatter = _ax.scatter(_embedding[:, 0], _embedding[:, 1], c=_data.y, s=8, cmap="tab10")
            _ax.set(title=f"{_name}: ground truth in PCA (visualization only)", xlabel="PC1", ylabel="PC2")
            _fig.colorbar(_scatter, ax=_ax, label="Ground-truth class")
            plt.show()
        del loaded_data
        """), markdown("""
        ## 12. TANGO và baseline

        TANGO tái sử dụng `src/model.py`: Euclidean KNN → weighted SNN → density →
        strict higher-density leaders → rank weights → typicality → dependency
        cutting → mode-centered sub-clusters → density-weighted PBSim → spectral
        Normalized Cut → point labels. Không fallback khi q<C. q=C dùng thẳng
        sub-clusters. Graph disconnected giữ nguyên và lưu warnings.

        KNN-SC dùng adapter scikit-learn hiện có; K-means, DBSCAN và Agglomerative
        là standard library baselines, không tự nhận là implementation độc lập.
        Các specialized paper baselines chưa khả dụng không bị thay bằng surrogate.
        C=3/10 là thông tin benchmark cung cấp, không chứng minh tự tìm số cụm.
        """), markdown("""
        ## 13. Độ đo đánh giá

        External: ARI giữ giá trị âm, NMI `average_method="arithmetic"`, ACC
        Hungarian một-một. DBSCAN: ARI/NMI giữ noise như một group; ACC không
        match noise và chia số đúng cho toàn bộ n. Internal: Euclidean Silhouette
        trên X scaled, không trên embedding. Policy sampling cố định không dùng
        y và lưu indices; nếu sampling, gọi rõ estimated Silhouette. DBSCAN chỉ
        đủ điều kiện chọn khi coverage≥90% và có ít nhất hai non-noise clusters.
        Cùng eligibility cho hai protocols; giữ noise ratio/coverage thực tế.
        """), markdown("""
        ## 14. Hyperparameter search và checkpoint

        Full TANGO chạy k=2,…,100 trên cả hai dataset (198 dataset–k trước repeats).
        Candidate grids, seeds, preprocessing và source fingerprint được lưu;
        smoke chỉ chạy grid nhỏ. Runner ghi trạng thái và predictions sau mỗi
        configuration, không dừng khi score tốt. Resume kiểm tra provenance và
        hash; stale artifacts báo lỗi. Cell này điều phối cả search, selection,
        repeated evaluation và artifact generation bằng source dùng chung.
        `load_results` kiểm tra nghiêm ngặt artifacts, không chạy lại sweep.
        """), code("""
        from experiments.exp06_new_datasets import run_experiment

        summary = run_experiment(mode=EXECUTION_MODE, output=OUTPUT_DIR,
            datasets=DATASETS, algorithms=ALGORITHMS, cache_dir=CACHE_DIR,
            manual_path=MANUAL_DATASET_PATH, resume=RESUME, retry_failed=RETRY_FAILED,
            only_config=ONLY_CONFIG, max_runs=MAX_RUNS, wandb_mode=WANDB_MODE,
            wandb_project=WANDB_PROJECT, wandb_entity=WANDB_ENTITY, download=DOWNLOAD_DATA)
        display(summary)
        """), markdown("""
        ## 15. Protocol B — Chọn tham số không dùng nhãn từng điểm

        **Label-free Hyperparameter Selection with Known Cluster Count.**
        Chọn Silhouette cao nhất, tie bằng thứ tự configuration cố định. Hàm
        selection B không nhận y_true, ARI/NMI/ACC; khóa configuration/predictions
        và lưu selection B trước oracle A. Known C vẫn được cung cấp cho thuật
        toán cần C. Group search chưa đủ candidates hoặc còn failed chưa được
        khóa lựa chọn; không dùng partial winner làm final result.
        """), code("""
        def show_table(filename, dataset=None, limit=30):
            path = OUTPUT_DIR / filename
            if not path.is_file() or path.stat().st_size == 0:
                print(filename, ": pending / no artifact yet")
                return
            try:
                frame = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                print(filename, ": no rows")
                return
            if dataset is not None and "dataset" in frame:
                frame = frame[frame["dataset"] == dataset]
            display(frame.head(limit))
            if len(frame) > limit:
                print("Showing", limit, "of", len(frame), "rows; full CSV saved.")

        show_table("label_free_results.csv")
        """), markdown("""
        ## 16. Protocol A — Best-case / oracle

        Chọn ARI lớn nhất; tie lần lượt NMI, ACC, thứ tự configuration cố định.
        Ba metrics báo từ cùng candidate. Đây là benchmark label-informed trên
        cùng dataset, không phải held-out test hay global optimum. ARI selection
        là quyết định EXP06, không gán cho paper một tie rule không được nêu.
        """), code("""
        show_table("best_case_results.csv")
        show_table("parameter_selection_gap.csv")
        """), markdown("""
        ## 17. Repeated evaluation

        Stage 1 dùng search seed cố định; Stage 2 chạy các selected configurations
        đã khóa trên seed list đã định trước. Không chọn seed tốt nhất hay chọn
        lại k từ Stage 2. Mean/std mô tả variability thuật toán trên cùng dataset,
        không phải uncertainty của toàn bộ quần thể. Deterministic algorithms
        không cần nhân bản runs để tạo std giả; gap Stage 2 có thể âm.
        """), code("""
        show_table("repeated_results.csv")
        show_table("search_completion.csv", limit=50)
        """), markdown("""
        ## 18. Kết quả Wine

        Đọc từng protocol cùng selected parameters, số candidate và completion.
        Wine nhỏ và các features có thang đo khác nhau; normalization giữ mọi
        feature. Không quy score thấp/cao cho một thuộc tính đơn lẻ khi chưa có
        kiểm chứng. Smoke/partial không dùng làm kết luận benchmark cuối.
        """), code("""
        show_table("label_free_results.csv", dataset="wine")
        show_table("best_case_results.csv", dataset="wine")
        """), markdown("""
        ## 19. Kết quả Optical Digits

        Chỉ các records full 5.620 observations × 64 features thuộc benchmark
        chính. Đối chiếu chữ số nhầm, variation kiểu viết và embedding như bằng
        chứng mô tả; không khẳng định causal mechanism từ plot 2D.
        """), code("""
        show_table("label_free_results.csv", dataset="optdigits")
        show_table("best_case_results.csv", dataset="optdigits")
        """), markdown("""
        ## 20. Độ nhạy hyperparameter

        Đối chiếu ARI/NMI/ACC/Silhouette theo k, đánh dấu selected A/B và invalid
        configurations; không nối qua failures như đã có score. C.5 quan sát
        xu hướng ổn định trên benchmark gốc, không bảo đảm trên Wine/Optdigits.
        """), code("""
        def show_figures(tokens, limit=8):
            import io
            from PIL import Image as PlotImage

            directory = OUTPUT_DIR / "figures"
            paths = sorted(p for p in directory.glob("*.png")
                           if p.stem.startswith(tokens))
            _captions = {item["name"]: item["caption"] for item in
                json.loads((directory / "captions.json").read_text(encoding="utf-8"))}
            if not paths:
                print("Figures pending for:", ", ".join(tokens))
            for path in paths[:limit]:
                display(Markdown("**" + path.name + "** — " + _captions.get(path.stem, "EXP06 actual artifacts.")))
                _buffer = io.BytesIO()
                with PlotImage.open(path) as _picture:
                    _picture.thumbnail((1400, 900))
                    _picture.save(_buffer, format="PNG", optimize=True)
                display(Image(data=_buffer.getvalue()))
            print("Original 300-DPI PNG/PDF and captions:", directory.name)

        show_figures(("03_",))
        """), markdown(r"""
        ## 21. Diagnostics bên trong TANGO

        Xem original/removed/retained dependencies, modes, sub-cluster sizes,
        density/typicality/PBSim, connected components và zero-degree vertices.
        Breaking ratio = removed/original (NA khi original=0); compression=q/n;
        vertex reduction=1−q/n. q<C là invalid thực sự, không có metrics giả.
        Quan hệ giữa k, q, compression và score là association, không tự chứng
        minh quan hệ nhân quả. Sparse surrounding structure ở C.7.2 là limitation
        tham chiếu; không mặc định Wine/Optdigits tái tạo đúng hình đó.
        """), code("""
        show_table("tango_diagnostics.csv")
        show_table("failed_configurations.csv")
        show_figures(("05_", "06_"))
        """), markdown("""
        ## 22. Trực quan clustering

        Figures selected A/B dùng cùng embedding giữa thuật toán cho từng
        dataset. Predictions không bị sửa bằng Hungarian; matching chỉ phục vụ
        ACC hoặc màu hiển thị được chú thích. PCA/t-SNE không phải features đầu
        vào. Confusion matrix và lỗi mẫu bổ sung cho các metrics tổng hợp.
        """), code("""
        show_figures(("01_", "02_", "04_", "07_"), limit=20)
        """), markdown("""
        ## 23. Thời gian và tài nguyên

        Phân biệt fit runtime, từng TANGO stage, metric runtime, tuning cost và
        repeated evaluation. Các timings từ perf_counter phụ thuộc CPU, threads,
        library versions, implementation và Colab session. Dense PBSim cần O(q²)
        memory; full 5.620² float64 đã khoảng 241 MiB mỗi matrix. Không gọi
        timings local là Colab, không suy speedup trực tiếp từ C.4 phần cứng khác.
        """), code("""
        show_table("runtime_breakdown.csv")
        show_figures(("08_",))
        """), markdown("""
        ## 24. Thảo luận

        Đối chiếu hai protocols và baselines với số successful/invalid/failed/
        pending. Silhouette có thể ưu tiên compact clusters khác natural classes;
        chọn B tốt/xấu hơn A phải dựa trên artifacts. Đọc summary sinh tự động
        để phân biệt observed results với hypothesis; các sections chưa đủ runs
        phải ghi partial. Không thay methodology sau khi xem kết quả.
        """), code("""
        _summary_path = OUTPUT_DIR / "summary.md"
        if _summary_path.is_file():
            display(Markdown(_summary_path.read_text(encoding="utf-8")))
        else:
            print("summary.md pending; inspect runner summary above.")
        """), markdown("""
        ## 25. Giới hạn

        Chỉ hai dataset; known C; oracle dùng nhãn; B vẫn biết C; finite k grid;
        baseline search spaces/tuning budgets khác nhau; features Optdigits có sẵn,
        không đánh giá representation learning; classes không nhất thiết là natural
        clusters; sampled silhouette nếu dùng; stage-2 variability trên cùng dữ
        liệu. Không dùng Friedman/Nemenyi với hai dataset để tuyên bố superiority.
        Giữ negative results, failures và qualification về contracted PBSim.
        """), markdown("""
        ## 26. Kết luận và trạng thái bằng chứng

        Trả lời RQ1–RQ6 từ summary/tables thực tế. Phân biệt implementation,
        smoke passed, full completed, artifacts generated, local notebook verified,
        hosted Colab verified, W&B synced và final results validated. Notebook
        chạy local không xác minh hosted Colab; W&B offline không có nghĩa đã
        sync. Không kết luận TANGO luôn tốt hơn mọi baseline hoặc tổng quát vô hạn.
        """), markdown("""
        ## 27. Reproducibility và tài liệu tham khảo

        Giữ output/cache và đúng source fingerprint khi resume. Sau reset Colab:
        clone cùng commit, cài portable dependencies, mount cùng Drive, đặt lại
        configuration cell, `RESUME=True`, Run All. `load_results` dùng cùng output
        sau hoàn tất. Xem `docs/exp06_reproducibility.md` cho commands cụ thể,
        retry configuration, W&B sync và cách kiểm tra source/artifact hashes.

        - Ma, Long và Meng, TANGO, ICML/PMLR 267 (2025), `paper/TANGO.pdf`.
        - UCI Wine: https://archive.ics.uci.edu/dataset/109/wine
        - UCI Optdigits: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
        - scikit-learn Wine: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
        - Dự án: `clustering-paper.md`, `docs/exp06_paper_audit.md`.
        """)]
    return write_notebook(cells, ROOT / "notebooks" / "06_new_dataset_evaluation.ipynb")


if __name__ == "__main__":
    print(build())
