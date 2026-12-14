"""Build the four Jupyter/Colab artifact-review notebooks without running benchmarks."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

from scripts.notebook_common import environment_cells, write_notebook
from scripts.notebook_control_cells import with_controls


ROOT = Path(__file__).resolve().parents[1]

SPECS = [
    {
        "id": "EXP01", "file": "01_synthetic_datasets.ipynb", "runner": "exp01_synthetic",
        "title": "Visualization on Synthetic Datasets", "reference": "Section 5.1, Figure 4 (page 8)",
        "objective": "Quan sát modes, dependency được giữ/cắt, sub-clusters và final clustering; đối chiếu Quick Shift và DPC.",
        "datasets": "Bốn hàng dữ liệu tương ứng Figure 4; xem dataset manifest để phân biệt dữ liệu gốc, correspondence chưa xác minh và dữ liệu gần đúng. Không thay bằng make_moons/make_circles một cách ngầm định.",
        "algorithms": "Quick Shift và DPC theo Section 3; TANGO typicality theo Algorithm 2; final TANGO theo Algorithm 3. Màu biểu diễn labels thật từ từng lần chạy, mũi tên đỏ là dependency bị cắt, sao đen là modes.",
        "parameters": "PAPER_EXPLICIT: TANGO k lần lượt 20, 30, 70, 30. Target clusters lấy từ ground truth. Search space và tiêu chí số cụm hợp lý của Quick Shift/DPC phải được lưu trong configuration; chúng không được caption công bố đầy đủ.",
        "figure": "figure_04_reproduction.png", "table": "synthetic_metrics.csv",
        "limitation": "Figure 4 không công bố đầy đủ metric; synthetic_metrics.csv là supplementary quantitative evaluation. Correspondence hình dạng, sample count và coordinates phải được kiểm chứng riêng. Smoke execution không chứng minh đã tái lập bốn hàng gốc.",
        "extra": "",
    },
    {
        "id": "EXP02", "file": "02_real_world_benchmark.ipynb", "runner": "exp02_benchmark",
        "title": "Clustering on Real-World Datasets", "reference": "Section 5.2; Figure 5; Tables 1–2; Appendix C.1–C.2",
        "objective": "Đối chiếu reported parameters trước, rồi tìm kiếm đầy đủ Appendix C.1, giữ mọi completed/failed/invalid/unavailable configuration.",
        "datasets": "16 datasets theo Table 1: wdbc, heartEW, segmentation, semeion, semeionEW, ver2, synthetic-control, waveform, CongressEW, mfeat-zer, ionosphereEW, banknote, isolet1234, Leukemia, MNIST (AE), Umist (AE). Min-Max normalization; ảnh dùng đúng 64-dimensional AE data asset nếu có. Kiểm tra checksum và shape trước khi chạy.",
        "algorithms": "LDP-SC, DCDP-ASC, LDP-MST, NDP-Kmeans, DEMOS, CPF, QKSPP, DPC-DBFN, USPEC, KNN-SC và TANGO. Baselines chưa có implementation hợp lệ phải hiển thị unavailable/NA. TANGO là implementation độc lập từ paper; không lấy kết quả tác giả làm kết quả nhóm.",
        "parameters": "PAPER_EXPLICIT: k=2..100 cho TANGO/LDP-SC/DEMOS/QKSPP/DPC-DBFN/KNN-SC; noise ratio=0..0.2 bước 0.001; QKSPP beta=0..1 bước 0.1; LDP-MST proportion=0.018; CPF presets; USPEC representative counts theo C.1. Stage reported và grid tách riêng. ARI là primary selection metric do nhóm chọn; NMI/ACC lấy từ cùng configuration. Ground truth tuning là oracle-style benchmark.",
        "figure": "figure_05_reproduction.png", "table": "paper_vs_reproduction.csv",
        "limitation": "Mâu thuẫn Figure 5/Table 2 ở banknote được giữ riêng; Table 2 là primary reference cho reported parameters. DPC-DBFN wdbc=198 và KNN-SC ver2=190 nằm ngoài mô tả k<=100. Manual core selection và CPF presets chưa được công bố đủ để tự suy đoán. NA không chuyển thành zero; relative error undefined tại paper score=0.",
        "extra": " --stage reported",
    },
    {
        "id": "EXP03", "file": "03_parameter_sensitivity.ipynb", "runner": "exp03_sensitivity",
        "title": "Effects of the Hyperparameter k", "reference": "Appendix C.5; Figure 9 (page 18)",
        "objective": "Đánh giá đường ARI/NMI/ACC, modes và runtime theo từng k; xác định sensitivity từ dữ liệu đã chạy, không nội suy các lần thất bại.",
        "datasets": "Đúng thứ tự: wdbc, CongressEW, heartEW, isolet1234, mfeat-zer, MNIST (AE). Dataset representation, checksum và Min-Max preprocessing phải giống EXP02.",
        "algorithms": "Đúng thứ tự DPC-DBFN, QKSPP, CPF, TANGO. Chỉ reuse EXP02 khi dataset, preprocessing, implementation, toàn bộ parameters, seed và provenance tương thích.",
        "parameters": "PAPER_EXPLICIT: k=2,3,...,100; QKSPP beta=0.7; CPF beta=0.5 cố định. Không dùng best-over-beta từ EXP02 làm đường fixed-beta. Seed, solver và các parameters chưa được paper nêu phải được đánh dấu IMPLEMENTATION_DECISION.",
        "figure": "figure_09_reproduction.png", "table": "parameter_stability_summary.csv",
        "limitation": "Mean/std/range, adjacent differences và tỷ lệ k đạt 95% best ARI là supplementary analysis. Adjacent differences chỉ tính khi hai k liền nhau đều có kết quả; không nối qua gaps. Thiếu baseline hoặc thiếu k không hỗ trợ kết luận TANGO ổn định nhất.",
        "extra": "",
    },
    {
        "id": "EXP04", "file": "04_original_ablation.ipynb", "runner": "exp04_ablation",
        "title": "Original Ablation Study", "reference": "Appendix C.6; Figure 10 (page 18)",
        "objective": "Đo đóng góp của mode-seeking, typicality và spectral aggregation bằng controlled ablation, giữ cả trường hợp variant tốt hơn full TANGO.",
        "datasets": "Đúng thứ tự: heartEW, segmentation, semeion, semeionEW, waveform, ionosphereEW, isolet1234, Umist (AE). Representation và preprocessing giống EXP02.",
        "algorithms": "TANGO-a: mỗi điểm là vertex, path-based spectral trực tiếp, không mode-seeking. TANGO-b: mode-seeking không typicality rồi aggregation; quy tắc thay thế phải ghi riêng và được đánh dấu approximate nếu chưa xác định từ paper. TANGO-c: typicality sub-cluster labels trực tiếp, không ép số cụm. TANGO: pipeline đầy đủ, cùng core EXP02/EXP03.",
        "parameters": "IMPLEMENTATION_DECISION: controlled ablation dùng Table 2 TANGO k: heartEW=35, segmentation=98, semeion=19, semeionEW=21, waveform=50, ionosphereEW=15, isolet1234=48, Umist (AE)=6. Cùng k cho bốn variants. Paper không xác nhận đó là settings Figure 10; quy tắc TANGO-b xem ablation_configuration.json và protocol.json. Kiểm tra memory trước dense n×n affinity của TANGO-a.",
        "figure": "figure_10_reproduction.png", "table": "ablation_performance_drop.csv",
        "limitation": "Chi tiết TANGO-b và ablation k của tác giả chưa được công bố đầy đủ. Không tuyên bố exact Figure 10 reproduction khi dùng quy tắc thay thế. Relative drop undefined khi full score=0; negative drop được giữ. Số modes/predicted clusters và runtime là supplementary metrics.",
        "extra": "",
    },
]


def build(spec):
    """Write a sequential notebook; keep protocols and verification in shared modules."""
    cells = []

    def markdown(text):
        cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))

    def code(text):
        cells.append(nbf.v4.new_code_cell(dedent(text).strip()))

    identifier, module = spec["id"], spec["runner"]
    markdown(f"# 1. {identifier} — {spec['title']}\n\nNotebook Jupyter để chạy lại quy trình hoặc đọc artifacts có provenance. Các phép tính dùng runner/module chung; giữ seed, protocol và kết quả cũ.")
    cells.extend(environment_cells())
    code('''
        import json
        import pandas as pd
        from IPython.display import Markdown, Image, display
        from src.experiment_artifacts import load_artifact_bundle
    ''')
    markdown(f"## 2. Paper reference\n\n{spec['reference']}. Source of truth: `paper/TANGO.pdf`; platform override: `AGENTS.md`. Phân biệt PAPER_EXPLICIT, PAPER_INFERRED, IMPLEMENTATION_DECISION, UNRESOLVED và DEVIATION.")
    markdown(f"## 3. Research objective\n\n{spec['objective']}")
    markdown("## 4. Experimental settings\n\nSeed mặc định 42 là IMPLEMENTATION_DECISION. Metrics raw: ARI, NMI arithmetic averaging và ACC với Hungarian matching. Chỉ nhân 100 khi trình bày. Environment, thread settings, source/dataset hashes và warnings lưu trong manifest/records. Runner quản lý cấu hình khoa học; notebook không đổi seed, k hoặc solver.")
    markdown(f"## 5. Dataset description\n\n{spec['datasets']}")
    markdown(f"## 6. Algorithm description\n\n{spec['algorithms']}")
    markdown(f"## 7. Hyperparameter configuration\n\n{spec['parameters']}")
    markdown(f'''## 8. Execution or artifact-loading workflow

    Mặc định chỉ đọc artifacts. Chỉnh cell dưới trước Run All để chạy một run mới.
    `smoke` chỉ kiểm tra pipeline; `full` giữ nguyên phạm vi đã cấu hình;
    `resume` tiếp tục đúng output directory và kiểm tra source/data hashes.
    Thiếu artifacts hiển thị pending; notebook không tự tạo metrics.

    Review chọn scope công khai: `TANGO_RUN_DIR` chỉ định run cụ thể;
    `TANGO_REVIEW_SCOPE=full` chọn full EXP03/EXP04;
    `TANGO_BENCHMARK_STAGE=grid` chọn grid EXP02 (mặc định `reported`).
    Mặc định EXP03 vẫn checkpoint, EXP04 vẫn smoke cho tới khi anchors full
    được người dùng duyệt. Chọn full không tự cấp trust hoặc chạy scientific fits.

    Trước lần thực nghiệm mới, chuẩn bị data assets cố định bằng
    `python -m scripts.prepare_datasets` từ project root (cần network).
    Trong Colab: `subprocess.run([sys.executable, "-m", "scripts.prepare_datasets"], check=True)`.
    Không tải mã thuật toán TANGO. W&B dùng chế độ/project/entity đã chọn tại Cell A.
    CLI tương ứng: `python -m experiments.{module}` với các flags trong cell dưới.
    ''')
    code(f'''
        RUN_DIRECTORY = os.environ.get("TANGO_RUN_DIR", "")
        EXECUTE_EXPERIMENT = WORKFLOW_MODE in ("fresh", "resume") or os.environ.get("TANGO_EXECUTE_EXPERIMENT") == "1"
        EXECUTION_MODE = "resume" if WORKFLOW_MODE == "resume" else os.environ.get("TANGO_EXECUTION_MODE", "smoke")
        OUTPUT_DIRECTORY = os.environ.get(
            "TANGO_EXPERIMENT_OUTPUT", f"results/reproduction/{identifier.lower()}_notebook_{{__import__('time').time_ns()}}")
        WANDB_MODE = os.environ.get("TANGO_WANDB_MODE", "offline")
        STAGE = os.environ.get("TANGO_BENCHMARK_STAGE", "reported")
        if EXECUTE_EXPERIMENT:
            if EXECUTION_MODE == "resume" and not os.environ.get("TANGO_EXPERIMENT_OUTPUT"):
                raise ValueError("Resume requires explicit TANGO_EXPERIMENT_OUTPUT")
            if EXECUTION_MODE not in ("smoke", "full", "resume"):
                raise ValueError("EXECUTION_MODE must be smoke, full or resume")
            _command = [sys.executable, "-m", "experiments.{module}",
                        "--mode", EXECUTION_MODE, "--output", OUTPUT_DIRECTORY,
                        "--wandb", WANDB_MODE]
            _command += wandb_cli_args()
            if "{identifier}" == "EXP02":
                _command += ["--stage", STAGE]
            subprocess.run(_command, cwd=project_root, check=True)
            RUN_DIRECTORY = OUTPUT_DIRECTORY
    ''')
    code(f'''
        _run_root = project_root / "results" / "reproduction"
        run_options = []
        for _manifest_path in sorted(_run_root.glob("**/manifest.json"),
                                     key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _manifest.get("experiment", _manifest.get("experiment_id")) == "{identifier}":
                run_options.append(str(_manifest_path.parent.relative_to(project_root)))
        from scripts.notebook_runtime import select_historical_run
        selected_run = select_historical_run(project_root, "{identifier}", RUN_DIRECTORY)
        run_directory = project_root / selected_run
        from scripts.notebook_runtime import historical_source_for
        producer_source = historical_source_for(project_root, run_directory, execute=EXECUTE_EXPERIMENT)
        bundle = load_artifact_bundle(run_directory, expected_experiment="{identifier}", historical_source=producer_source)
        print("Producer source identity:", bundle["manifest"].get("implementation", {{}}).get("sha256"))
        print("Selected run:", selected_run)
        print("Requested review scope:", os.environ.get("TANGO_REVIEW_SCOPE", "default"),
              "benchmark stage:", os.environ.get("TANGO_BENCHMARK_STAGE", "reported"))
        print("Available runs:", run_options)
        _metadata = bundle["manifest"]
        _mode = _metadata.get("execution_mode", _metadata.get("mode", "NO ARTIFACTS"))
        _scope = _metadata.get("reproduction_status", "UNVERIFIED / inspect manifest")
        _provenance = bundle["provenance"]
        _provenance_label = "valid" if _provenance.get("valid") else "INVALID / unavailable"
        display(Markdown(
            f"Manifest experiment: **{{_metadata.get('experiment', _metadata.get('experiment_id', 'NO ARTIFACTS'))}}**. "
            f"Execution mode: **{{_mode}}**. Reproduction status: **{{_scope}}**. "
            f"Artifact integrity: **{{bundle['integrity_status']}}**. "
            f"Verified producer source/dataset provenance: **{{_provenance_label}}**. "
            f"Validation errors: {{_provenance.get('errors', [])}}. "
            "Smoke results must not be interpreted as full reproduction. "
            "Artifact hash checks do not replace current source/dataset provenance validation."))
    ''')
    markdown("## 9. Evaluation results\n\nĐọc trực tiếp `results.csv`, giữ mọi trạng thái. Best selection theo protocol lưu riêng. Source/dataset provenance không hợp lệ thì kết quả không được trình bày như bằng chứng đã xác minh.")
    code('''
        if not bundle["provenance"].get("valid"):
            display(Markdown("**Results withheld:** current source/dataset provenance is invalid or unavailable. Validate or regenerate the run before interpretation."))
        elif bundle["results"].empty:
            display(Markdown("**Chưa có results.csv.** Chạy runner ở phần 8; chưa có full results để đánh giá."))
        else:
            display(bundle["results"])
            display(bundle["results"].groupby("status", dropna=False).size().rename("count").reset_index())
    ''')
    markdown("## 10. Visualization\n\nHình từ predictions/metrics thật. Giữ phạm vi paper; thiếu hiển thị NA, sensitivity giữ gaps, không smoothing. Tiêu đề ghi scope; smoke figure không phải full reproduction.")
    code(f'''
        _figure_path = run_directory / "{spec['figure']}"
        if not bundle["provenance"].get("valid"):
            display(Markdown("Figure withheld until current source/dataset provenance validates."))
        elif _figure_path.is_file():
            display(Image(filename=str(_figure_path)))
        else:
            display(Markdown("Chưa có hình cho run này. Hoàn tất runner để tạo figure từ raw results."))
    ''')
    if identifier == "EXP01":
        markdown("### Supplementary selections outside the primary cluster-count criterion\n\nPrimary Figure 4 panels remain NA when no completed baseline satisfies the predeclared cluster range. Supplementary unconstrained best-ARI results remain outside that criterion; eligibility, selection rule, cluster count and original forest floor are preserved.")
        code('''
            _supplementary_path = run_directory / "supplementary_figure_04_unconstrained.png"
            _selection_path = run_directory / "synthetic_selected_configurations.csv"
            if not bundle["provenance"].get("valid"):
                display(Markdown("Supplementary display withheld until experiment identity and provenance validate."))
            else:
                if _supplementary_path.is_file():
                    display(Image(filename=str(_supplementary_path)))
                if _selection_path.is_file():
                    display(pd.read_csv(_selection_path))
                if not _supplementary_path.is_file() and not _selection_path.is_file():
                    display(Markdown("Supplementary selection artifacts are not available yet."))
        ''')
    markdown("## 11. Paper comparison\n\nChỉ matched dataset/algorithm/protocol. Reference score giữ riêng, không lấp kết quả implementation. Percentage-point difference khác relative percentage error; score zero có relative error undefined. Không coi Figure 9/10 pixel heights là exact raw references.")
    code(f'''
        _comparison_path = run_directory / "{spec['table']}"
        if not bundle["provenance"].get("valid"):
            display(Markdown("Comparison withheld until current source/dataset provenance validates."))
        elif _comparison_path.is_file():
            display(pd.read_csv(_comparison_path))
        else:
            display(Markdown("Chưa có bảng so sánh/analysis cho run này; chưa thể kết luận mức độ khớp paper."))
    ''')
    markdown("## 12. Analysis\n\nNhận xét từ execution records. Phân biệt quan sát đã đo với giả thuyết dataset version, representation, ties và spectral initialization. Không mặc định TANGO vượt baseline.")
    code('''
        _report_path = run_directory / "analysis_report.md"
        display(Markdown(_report_path.read_text(encoding="utf-8")
            if _report_path.is_file() and bundle["provenance"].get("valid")
            else "Chưa có analysis_report.md hợp lệ. Chưa có kết luận được xác nhận trong notebook này."))
    ''')
    markdown(f"## 13. Limitations\n\n{spec['limitation']}\n\nMâu thuẫn Definition 5 và Algorithm 3 ghi trong implementation notes. Provenance phải phù hợp source hiện tại. W&B offline cần sync riêng; không ghi public URL chưa được xác minh.")
    markdown("## 14. Conclusion\n\nChỉ kết luận cho dataset/algorithms/configurations thực sự completed. FULL_REPRODUCTION đòi hỏi đủ scope, protocol, tests, provenance hợp lệ và notebooks chạy sạch. Giữ nguyên PARTIAL_REPRODUCTION, APPROXIMATE_REPRODUCTION, SMOKE_TEST_ONLY, NOT_COMPLETED khi áp dụng. Mở `.ipynb` bằng Jupyter/Colab; local validation chưa chứng minh hosted Colab execution.")
    return write_notebook(with_controls(cells, identifier), ROOT / "notebooks" / spec["file"])


if __name__ == "__main__":
    for specification in SPECS:
        print(build(specification).relative_to(ROOT))
