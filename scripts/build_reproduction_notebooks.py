"""Build the four marimo artifact-review notebooks without running benchmarks."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SPECS = [
    {
        "id": "EXP01", "file": "01_synthetic_datasets.py", "runner": "exp01_synthetic",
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
        "id": "EXP02", "file": "02_real_world_benchmark.py", "runner": "exp02_benchmark",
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
        "id": "EXP03", "file": "03_parameter_sensitivity.py", "runner": "exp03_sensitivity",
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
        "id": "EXP04", "file": "04_original_ablation.py", "runner": "exp04_ablation",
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


def markdown_cell(text):
    """Return a marimo markdown cell with no exported global variables."""
    indented = "\n".join("    " + line if line else "" for line in text.splitlines())
    return ('\n\n@app.cell\ndef _(mo):\n    mo.md(r"""\n' + indented
            + '\n    """)\n    return\n')


def build(spec):
    """Write one self-contained reactive notebook with fourteen explanatory parts."""
    identifier = spec["id"]
    module = spec["runner"]
    prefix = (
        '"""Marimo artifact-review notebook; computations live in reusable runners."""\n'
        'import marimo\n\n__generated_with = "0.26.1"\napp = marimo.App(width="full")\n'
        '\n\n@app.cell\ndef _():\n    import json\n    import os\n    import sys\n'
        '    from pathlib import Path\n    import marimo as mo\n    import pandas as pd\n'
        '    return Path, json, mo, os, pd, sys\n'
        '\n\n@app.cell\ndef _(Path, sys):\n'
        '    _starts = [Path(__file__).resolve().parent, Path.cwd()]\n'
        '    project_root = next(\n'
        '        (_candidate for _start in _starts for _candidate in [_start, *_start.parents]\n'
        '         if (_candidate / "src" / "model.py").is_file()), None)\n'
        '    if project_root is None:\n'
        '        raise RuntimeError("Open this notebook from the repository containing src/model.py")\n'
        '    if str(project_root) not in sys.path:\n        sys.path.insert(0, str(project_root))\n'
        '    from src.experiment_artifacts import load_artifact_bundle\n'
        '    return load_artifact_bundle, project_root\n'
    )
    contents = prefix
    contents += markdown_cell(f"# 1. {identifier} — {spec['title']}\n\nNotebook marimo để chạy lại quy trình hoặc đọc artifacts có provenance. Không cần giữ UI mở khi benchmark chạy trong terminal.")
    contents += markdown_cell(f"## 2. Paper reference\n\n{spec['reference']}. Source of truth: `paper/TANGO.pdf`; rubric: `clustering-paper.md`. Phân biệt PAPER_EXPLICIT, PAPER_INFERRED, IMPLEMENTATION_DECISION, UNRESOLVED và DEVIATION.")
    contents += markdown_cell(f"## 3. Research objective\n\n{spec['objective']}")
    contents += markdown_cell("## 4. Experimental settings\n\nPython >=3.9; NumPy/SciPy/scikit-learn; seed mặc định 42 là IMPLEMENTATION_DECISION. Metrics raw: ARI, NMI arithmetic averaging và ACC với Hungarian matching. Chỉ nhân 100 khi trình bày. Môi trường, thread settings, code/dataset hashes và warnings nằm trong manifest và execution records.")
    contents += markdown_cell(f"## 5. Dataset description\n\n{spec['datasets']}")
    contents += markdown_cell(f"## 6. Algorithm description\n\n{spec['algorithms']}")
    contents += markdown_cell(f"## 7. Hyperparameter configuration\n\n{spec['parameters']}")
    command = f".\\.venv\\Scripts\\python.exe -m experiments.{module}"
    contents += markdown_cell(
        "## 8. Execution or artifact-loading workflow\n\nChạy từ project root trong PowerShell. "
        "`smoke` chỉ kiểm tra pipeline; `full` giữ nguyên phạm vi đã cấu hình; `resume` tiếp tục đúng output directory.\n\n"
        f"```powershell\n{command} --mode smoke --output results/reproduction/{identifier.lower()}_smoke --wandb disabled{spec['extra']}\n"
        f"{command} --mode full --output results/reproduction/{identifier.lower()}_full --wandb offline{spec['extra']}\n"
        f"{command} --mode resume --output results/reproduction/{identifier.lower()}_full --wandb offline{spec['extra']}\n```\n\n"
        + (f"EXP02 Stage B sau khi điều tra Stage A:\n\n```powershell\n{command} --mode full --stage grid --output results/reproduction/exp02_grid --wandb offline\n```\n\n" if identifier == "EXP02" else "")
        + "Chọn run bên dưới. Có thể đặt biến môi trường `TANGO_RUN_DIR` thành đường dẫn tương đối của run trước khi mở notebook. "
        "Notebook chỉ đọc artifacts và không tự chạy benchmark hoặc upload W&B. Thiếu artifacts được hiển thị rõ; không tạo số liệu để lấp ô thiếu.")
    contents += (
        '\n\n@app.cell\ndef _(json, mo, os, project_root):\n'
        '    _run_root = project_root / "results" / "reproduction"\n'
        '    _run_options = []\n'
        '    for _manifest_path in sorted(_run_root.glob("**/manifest.json"), key=lambda _p: _p.stat().st_mtime, reverse=True):\n'
        '        try:\n'
        '            _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))\n'
        '        except (OSError, ValueError):\n            continue\n'
        f'        if _manifest.get("experiment", _manifest.get("experiment_id")) == "{identifier}":\n'
        '            _run_options.append(str(_manifest_path.parent.relative_to(project_root)))\n'
        '    _override = os.environ.get("TANGO_RUN_DIR")\n'
        '    if _override:\n        _run_options.insert(0, _override)\n'
        '    _run_options = list(dict.fromkeys(_run_options)) or ["No run artifacts yet"]\n'
        '    run_selection = mo.ui.dropdown(options=_run_options, value=_run_options[0], label="Run directory")\n'
        '    run_selection\n    return (run_selection,)\n'
        '\n\n@app.cell\ndef _(load_artifact_bundle, project_root, run_selection):\n'
        '    run_directory = project_root / run_selection.value\n'
        f'    bundle = load_artifact_bundle(run_directory, expected_experiment="{identifier}")\n'
        '    return bundle, run_directory\n'
        '\n\n@app.cell\ndef _(bundle, mo):\n'
        '    _metadata = bundle["manifest"]\n'
        '    _mode = _metadata.get("execution_mode", _metadata.get("mode", "NO ARTIFACTS"))\n'
        '    _scope = _metadata.get("reproduction_status", "UNVERIFIED / inspect manifest")\n'
        '    _integrity = bundle["integrity_status"]\n'
        '    _provenance = bundle["provenance"]\n'
        '    _provenance_label = "valid" if _provenance.get("valid") else "INVALID / unavailable"\n'
        '    _validation_errors = _provenance.get("errors", [])\n'
        '    _experiment = _metadata.get("experiment", _metadata.get("experiment_id", "NO ARTIFACTS"))\n'
        '    mo.callout(mo.md(f"Manifest experiment: **{_experiment}**. Execution mode: **{_mode}**. Reproduction status: **{_scope}**. "\n'
        '                        f"Artifact integrity: **{_integrity}**. "\n'
        '                        f"Current source/dataset provenance: **{_provenance_label}**. "\n'
        '                        f"Validation errors: {_validation_errors}. "\n'
        '                        "Smoke results must not be interpreted as full reproduction. "\n'
        '                        "Artifact hash checks do not replace current source/dataset provenance validation."), kind="warn")\n'
        '    return\n'
    )
    contents += markdown_cell("## 9. Evaluation results\n\nBảng dưới đọc trực tiếp `results.csv`: mọi trạng thái được giữ. Không chỉ hiển thị các configuration tốt nhất; best selection theo protocol được lưu riêng. Không có full manifest nghĩa là full results chưa được xác nhận.")
    contents += (
        '\n\n@app.cell\ndef _(bundle, mo):\n'
        '    if not bundle["provenance"].get("valid"):\n'
        '        mo.output.replace(mo.md("**Results withheld:** current source/dataset provenance is invalid or unavailable. Validate or regenerate the run before interpretation."))\n'
        '    elif bundle["results"].empty:\n'
        '        mo.output.replace(mo.md("**Chưa có results.csv.** Chạy runner ở phần 8; không có full results để đánh giá."))\n'
        '    else:\n'
        '        mo.output.replace(mo.vstack([mo.ui.table(bundle["results"]),\n'
        '                                     mo.ui.table(bundle["results"].groupby("status", dropna=False).size().rename("count").reset_index())]))\n'
        '    return\n'
    )
    contents += markdown_cell("## 10. Visualization\n\nHình được vẽ từ predictions và metrics thật. Phạm vi dataset/algorithm vẫn giữ theo paper; ô thiếu hiển thị NA, đường sensitivity giữ gaps và không smoothing. Tiêu đề hình ghi execution scope; smoke figure không phải full reproduction figure.")
    contents += (
        '\n\n@app.cell\ndef _(bundle, mo, run_directory):\n'
        f'    _figure_path = run_directory / "{spec["figure"]}"\n'
        '    if not bundle["provenance"].get("valid"):\n'
        '        mo.output.replace(mo.md("Figure withheld until current source/dataset provenance validates."))\n'
        '    elif _figure_path.is_file():\n'
        '        mo.output.replace(mo.image(str(_figure_path)))\n'
        '    else:\n'
        '        mo.output.replace(mo.md("Chưa có hình cho run này. Hoàn tất runner để tạo figure từ raw results."))\n'
        '    return\n'
    )
    if identifier == "EXP01":
        contents += markdown_cell("### Supplementary selections outside the primary cluster-count criterion\n\nPrimary Figure 4 panels remain NA when no completed baseline satisfies the predeclared cluster range. The supplementary figure below may show an unconstrained best-ARI result in those panels; it is explicitly outside the primary selection criterion. The table preserves eligibility, selection rule, actual cluster count and original forest floor.")
        contents += (
            '\n\n@app.cell\ndef _(bundle, mo, pd, run_directory):\n'
            '    _supplementary_path = run_directory / "supplementary_figure_04_unconstrained.png"\n'
            '    _selection_path = run_directory / "synthetic_selected_configurations.csv"\n'
            '    if not bundle["provenance"].get("valid"):\n'
            '        mo.output.replace(mo.md("Supplementary display withheld until experiment identity and provenance validate."))\n'
            '    else:\n'
            '        _views = []\n'
            '        if _supplementary_path.is_file():\n'
            '            _views.append(mo.image(str(_supplementary_path)))\n'
            '        if _selection_path.is_file():\n'
            '            _views.append(mo.ui.table(pd.read_csv(_selection_path)))\n'
            '        mo.output.replace(mo.vstack(_views) if _views else mo.md("Supplementary selection artifacts are not available yet."))\n'
            '    return\n'
        )
    contents += markdown_cell("## 11. Paper comparison\n\nBảng so sánh chỉ dùng matched dataset/algorithm/protocol. Các reference score thuộc paper được giữ riêng, không dùng để lấp kết quả implementation. Percentage-point difference khác relative percentage error; score zero có relative error undefined. Với Figure 9/10 chưa có exact raw references, không coi pixel heights là số liệu chính xác.")
    contents += (
        '\n\n@app.cell\ndef _(bundle, mo, pd, run_directory):\n'
        f'    _comparison_path = run_directory / "{spec["table"]}"\n'
        '    if not bundle["provenance"].get("valid"):\n'
        '        mo.output.replace(mo.md("Comparison withheld until current source/dataset provenance validates."))\n'
        '    elif _comparison_path.is_file():\n'
        '        mo.output.replace(mo.ui.table(pd.read_csv(_comparison_path)))\n'
        '    else:\n'
        '        mo.output.replace(mo.md("Chưa có bảng so sánh/analysis cho run này; không thể kết luận mức độ khớp paper."))\n'
        '    return\n'
    )
    contents += markdown_cell("## 12. Analysis\n\nNhận xét bên dưới được tạo từ execution records. Phân biệt quan sát đã đo với giả thuyết về dataset version, representation, ties và spectral initialization. Không mặc định kết luận TANGO vượt baseline.")
    contents += (
        '\n\n@app.cell\ndef _(bundle, mo, run_directory):\n'
        '    _report_path = run_directory / "analysis_report.md"\n'
        '    mo.md(_report_path.read_text(encoding="utf-8") if _report_path.is_file() and bundle["provenance"].get("valid")\n'
        '          else "Chưa có analysis_report.md. Không có kết luận thực nghiệm được xác nhận trong notebook này.")\n'
        '    return\n'
    )
    contents += markdown_cell(f"## 13. Limitations\n\n{spec['limitation']}\n\nMâu thuẫn thang đo của Definition 5 và contraction Algorithm 3 được ghi trong implementation notes. Artifact provenance phải phù hợp source hiện tại; results cũ không tự được hợp thức hóa. W&B offline cần sync theo hướng dẫn repository; chưa có public Molab/W&B URL đã được kiểm chứng thì không ghi URL giả.")
    contents += markdown_cell("## 14. Conclusion\n\nChỉ kết luận cho số dataset, algorithms/variants và configurations thực sự completed trong manifest đang chọn. FULL_REPRODUCTION đòi hỏi đủ scope, dữ liệu/protocol tương ứng, tests, provenance hợp lệ và notebooks chạy sạch. PARTIAL_REPRODUCTION, APPROXIMATE_REPRODUCTION, SMOKE_TEST_ONLY và NOT_COMPLETED phải được giữ nguyên khi áp dụng. Có thể mở notebook bằng `python -m marimo edit notebooks/<file>.py` và publish lên Molab sau khi nhóm cấu hình tài khoản; notebook không tự publish.")
    contents += '\n\nif __name__ == "__main__":\n    app.run()\n'
    target = ROOT / "notebooks" / spec["file"]
    target.write_text(contents, encoding="utf-8")
    return target


if __name__ == "__main__":
    for specification in SPECS:
        print(build(specification).relative_to(ROOT))
