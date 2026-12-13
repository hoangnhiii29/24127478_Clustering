"""Marimo artifact-review notebook; computations live in reusable runners."""
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    return Path, json, mo, os, pd, sys


@app.cell
def _(Path, sys):
    _starts = [Path(__file__).resolve().parent, Path.cwd()]
    project_root = next(
        (_candidate for _start in _starts for _candidate in [_start, *_start.parents]
         if (_candidate / "src" / "model.py").is_file()), None)
    if project_root is None:
        raise RuntimeError("Open this notebook from the repository containing src/model.py")
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from src.experiment_artifacts import load_artifact_bundle
    return load_artifact_bundle, project_root


@app.cell
def _(mo):
    mo.md(r"""
    # 1. EXP02 — Clustering on Real-World Datasets

    Notebook marimo để chạy lại quy trình hoặc đọc artifacts có provenance. Không cần giữ UI mở khi benchmark chạy trong terminal.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Paper reference

    Section 5.2; Figure 5; Tables 1–2; Appendix C.1–C.2. Source of truth: `paper/TANGO.pdf`; rubric: `clustering-paper.md`. Phân biệt PAPER_EXPLICIT, PAPER_INFERRED, IMPLEMENTATION_DECISION, UNRESOLVED và DEVIATION.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Research objective

    Đối chiếu reported parameters trước, rồi tìm kiếm đầy đủ Appendix C.1, giữ mọi completed/failed/invalid/unavailable configuration.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Experimental settings

    Python >=3.9; NumPy/SciPy/scikit-learn; seed mặc định 42 là IMPLEMENTATION_DECISION. Metrics raw: ARI, NMI arithmetic averaging và ACC với Hungarian matching. Chỉ nhân 100 khi trình bày. Môi trường, thread settings, code/dataset hashes và warnings nằm trong manifest và execution records.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Dataset description

    16 datasets theo Table 1: wdbc, heartEW, segmentation, semeion, semeionEW, ver2, synthetic-control, waveform, CongressEW, mfeat-zer, ionosphereEW, banknote, isolet1234, Leukemia, MNIST (AE), Umist (AE). Min-Max normalization; ảnh dùng đúng 64-dimensional AE data asset nếu có. Kiểm tra checksum và shape trước khi chạy.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Algorithm description

    LDP-SC, DCDP-ASC, LDP-MST, NDP-Kmeans, DEMOS, CPF, QKSPP, DPC-DBFN, USPEC, KNN-SC và TANGO. Baselines chưa có implementation hợp lệ phải hiển thị unavailable/NA. TANGO là implementation độc lập từ paper; không lấy kết quả tác giả làm kết quả nhóm.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Hyperparameter configuration

    PAPER_EXPLICIT: k=2..100 cho TANGO/LDP-SC/DEMOS/QKSPP/DPC-DBFN/KNN-SC; noise ratio=0..0.2 bước 0.001; QKSPP beta=0..1 bước 0.1; LDP-MST proportion=0.018; CPF presets; USPEC representative counts theo C.1. Stage reported và grid tách riêng. ARI là primary selection metric do nhóm chọn; NMI/ACC lấy từ cùng configuration. Ground truth tuning là oracle-style benchmark.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Execution or artifact-loading workflow

    Chạy từ project root trong PowerShell. `smoke` chỉ kiểm tra pipeline; `full` giữ nguyên phạm vi đã cấu hình; `resume` tiếp tục đúng output directory.

    ```powershell
    .\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode smoke --output results/reproduction/exp02_smoke --wandb disabled --stage reported
    .\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode full --output results/reproduction/exp02_full --wandb offline --stage reported
    .\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode resume --output results/reproduction/exp02_full --wandb offline --stage reported
    ```

    EXP02 Stage B sau khi điều tra Stage A:

    ```powershell
    .\.venv\Scripts\python.exe -m experiments.exp02_benchmark --mode full --stage grid --output results/reproduction/exp02_grid --wandb offline
    ```

    Chọn run bên dưới. Có thể đặt biến môi trường `TANGO_RUN_DIR` thành đường dẫn tương đối của run trước khi mở notebook. Notebook chỉ đọc artifacts và không tự chạy benchmark hoặc upload W&B. Thiếu artifacts được hiển thị rõ; không tạo số liệu để lấp ô thiếu.
    """)
    return


@app.cell
def _(json, mo, os, project_root):
    _run_root = project_root / "results" / "reproduction"
    _run_options = []
    for _manifest_path in sorted(_run_root.glob("**/manifest.json"), key=lambda _p: _p.stat().st_mtime, reverse=True):
        try:
            _manifest = json.loads(_manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if _manifest.get("experiment", _manifest.get("experiment_id")) == "EXP02":
            _run_options.append(str(_manifest_path.parent.relative_to(project_root)))
    _override = os.environ.get("TANGO_RUN_DIR")
    if _override:
        _run_options.insert(0, _override)
    _run_options = list(dict.fromkeys(_run_options)) or ["No run artifacts yet"]
    run_selection = mo.ui.dropdown(options=_run_options, value=_run_options[0], label="Run directory")
    run_selection
    return (run_selection,)


@app.cell
def _(load_artifact_bundle, project_root, run_selection):
    run_directory = project_root / run_selection.value
    bundle = load_artifact_bundle(run_directory, expected_experiment="EXP02")
    return bundle, run_directory


@app.cell
def _(bundle, mo):
    _metadata = bundle["manifest"]
    _mode = _metadata.get("execution_mode", _metadata.get("mode", "NO ARTIFACTS"))
    _scope = _metadata.get("reproduction_status", "UNVERIFIED / inspect manifest")
    _integrity = bundle["integrity_status"]
    _provenance = bundle["provenance"]
    _provenance_label = "valid" if _provenance.get("valid") else "INVALID / unavailable"
    _validation_errors = _provenance.get("errors", [])
    _experiment = _metadata.get("experiment", _metadata.get("experiment_id", "NO ARTIFACTS"))
    mo.callout(mo.md(f"Manifest experiment: **{_experiment}**. Execution mode: **{_mode}**. Reproduction status: **{_scope}**. "
                        f"Artifact integrity: **{_integrity}**. "
                        f"Current source/dataset provenance: **{_provenance_label}**. "
                        f"Validation errors: {_validation_errors}. "
                        "Smoke results must not be interpreted as full reproduction. "
                        "Artifact hash checks do not replace current source/dataset provenance validation."), kind="warn")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 9. Evaluation results

    Bảng dưới đọc trực tiếp `results.csv`: mọi trạng thái được giữ. Không chỉ hiển thị các configuration tốt nhất; best selection theo protocol được lưu riêng. Không có full manifest nghĩa là full results chưa được xác nhận.
    """)
    return


@app.cell
def _(bundle, mo):
    if not bundle["provenance"].get("valid"):
        mo.output.replace(mo.md("**Results withheld:** current source/dataset provenance is invalid or unavailable. Validate or regenerate the run before interpretation."))
    elif bundle["results"].empty:
        mo.output.replace(mo.md("**Chưa có results.csv.** Chạy runner ở phần 8; không có full results để đánh giá."))
    else:
        mo.output.replace(mo.vstack([mo.ui.table(bundle["results"]),
                                     mo.ui.table(bundle["results"].groupby("status", dropna=False).size().rename("count").reset_index())]))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 10. Visualization

    Hình được vẽ từ predictions và metrics thật. Phạm vi dataset/algorithm vẫn giữ theo paper; ô thiếu hiển thị NA, đường sensitivity giữ gaps và không smoothing. Tiêu đề hình ghi execution scope; smoke figure không phải full reproduction figure.
    """)
    return


@app.cell
def _(bundle, mo, run_directory):
    _figure_path = run_directory / "figure_05_reproduction.png"
    if not bundle["provenance"].get("valid"):
        mo.output.replace(mo.md("Figure withheld until current source/dataset provenance validates."))
    elif _figure_path.is_file():
        mo.output.replace(mo.image(str(_figure_path)))
    else:
        mo.output.replace(mo.md("Chưa có hình cho run này. Hoàn tất runner để tạo figure từ raw results."))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 11. Paper comparison

    Bảng so sánh chỉ dùng matched dataset/algorithm/protocol. Các reference score thuộc paper được giữ riêng, không dùng để lấp kết quả implementation. Percentage-point difference khác relative percentage error; score zero có relative error undefined. Với Figure 9/10 chưa có exact raw references, không coi pixel heights là số liệu chính xác.
    """)
    return


@app.cell
def _(bundle, mo, pd, run_directory):
    _comparison_path = run_directory / "paper_vs_reproduction.csv"
    if not bundle["provenance"].get("valid"):
        mo.output.replace(mo.md("Comparison withheld until current source/dataset provenance validates."))
    elif _comparison_path.is_file():
        mo.output.replace(mo.ui.table(pd.read_csv(_comparison_path)))
    else:
        mo.output.replace(mo.md("Chưa có bảng so sánh/analysis cho run này; không thể kết luận mức độ khớp paper."))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 12. Analysis

    Nhận xét bên dưới được tạo từ execution records. Phân biệt quan sát đã đo với giả thuyết về dataset version, representation, ties và spectral initialization. Không mặc định kết luận TANGO vượt baseline.
    """)
    return


@app.cell
def _(bundle, mo, run_directory):
    _report_path = run_directory / "analysis_report.md"
    mo.md(_report_path.read_text(encoding="utf-8") if _report_path.is_file() and bundle["provenance"].get("valid")
          else "Chưa có analysis_report.md. Không có kết luận thực nghiệm được xác nhận trong notebook này.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 13. Limitations

    Mâu thuẫn Figure 5/Table 2 ở banknote được giữ riêng; Table 2 là primary reference cho reported parameters. DPC-DBFN wdbc=198 và KNN-SC ver2=190 nằm ngoài mô tả k<=100. Manual core selection và CPF presets chưa được công bố đủ để tự suy đoán. NA không chuyển thành zero; relative error undefined tại paper score=0.

    Mâu thuẫn thang đo của Definition 5 và contraction Algorithm 3 được ghi trong implementation notes. Artifact provenance phải phù hợp source hiện tại; results cũ không tự được hợp thức hóa. W&B offline cần sync theo hướng dẫn repository; chưa có public Molab/W&B URL đã được kiểm chứng thì không ghi URL giả.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 14. Conclusion

    Chỉ kết luận cho số dataset, algorithms/variants và configurations thực sự completed trong manifest đang chọn. FULL_REPRODUCTION đòi hỏi đủ scope, dữ liệu/protocol tương ứng, tests, provenance hợp lệ và notebooks chạy sạch. PARTIAL_REPRODUCTION, APPROXIMATE_REPRODUCTION, SMOKE_TEST_ONLY và NOT_COMPLETED phải được giữ nguyên khi áp dụng. Có thể mở notebook bằng `python -m marimo edit notebooks/<file>.py` và publish lên Molab sau khi nhóm cấu hình tài khoản; notebook không tự publish.
    """)
    return


if __name__ == "__main__":
    app.run()
