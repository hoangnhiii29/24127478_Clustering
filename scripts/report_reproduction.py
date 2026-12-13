"""Create the Vietnamese final report from actual checkpointed experiment rows."""

from collections import Counter
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from src.experiment_store import ROOT, save_json, utc_now, validate_run


RUN_NAMES = ["exp01_full", "exp02_reported", "exp02_grid", "exp03_full", "exp04_full"]


def main():
    """Summarize actual configurations; never infer performance for missing runs."""
    bundles = {}
    summary = []
    for name in RUN_NAMES:
        output = ROOT / "results" / "reproduction" / name
        if not (output / "manifest.json").is_file():
            continue
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        records = [json.loads((output / "configurations" / (cid + ".json")).read_text(encoding="utf-8"))
                   for cid in manifest["active_configuration_ids"]]
        validation = validate_run(output)
        completed = [r for r in records if r["status"] == "completed"]
        counts = dict(Counter(r["status"] for r in records))
        row = {"run": name, "experiment": manifest["experiment"], "stage": manifest["stage"],
            "reproduction_status": manifest.get("reproduction_status", "PARTIAL_REPRODUCTION" if completed else "NOT_COMPLETED"), "status_counts": counts,
            "datasets_with_results": len({r["dataset"] for r in completed}),
            "completed_methods_or_variants": sorted({r["variant"] for r in completed}),
            "configuration_records": len(records), "provenance": validation,
            "artifact_inventory_present": bool(manifest.get("artifact_hashes")),
            "reused_completions": sum(bool(r.get("reused_from")) for r in completed),
            "figures": [p.name for p in output.glob("*.png")],
            "tables": [p.name for p in output.glob("*.csv")]}
        if name in ("exp02_grid", "exp03_full"):
            tango = [r for r in records if r["algorithm"] == "TANGO"]
            row["TANGO_status_counts"] = dict(Counter(r["status"] for r in tango))
            row["datasets_with_all_99_TANGO_k_processed"] = sum(
                sum(r["status"] not in ("pending", "running") for r in tango if r["dataset"] == dataset) == 99
                for dataset in {r["dataset"] for r in tango})
        bundles[name] = (output, manifest, records)
        summary.append(row)
    evidence = ROOT / "results" / "reproduction_validation"
    evidence.mkdir(parents=True, exist_ok=True)
    save_json(evidence / "experiment_status.json", {"created_at": utc_now(), "runs": summary})
    tests = "Xem JUnit trong results/reproduction_validation/pytest_results.xml."
    junit = evidence / "pytest_results.xml"
    if junit.is_file():
        suites = ET.parse(junit).getroot()
        suites = list(suites) if suites.tag == "testsuites" else [suites]
        totals = {key: sum(int(s.get(key, 0)) for s in suites) for key in ("tests", "failures", "errors", "skipped")}
        tests = f"{totals['tests']} tests; {totals['failures']} failures; {totals['errors']} errors; {totals['skipped']} skipped."
    lines = ["# Báo cáo tái lập TANGO EXP01–EXP04", "",
        "Ngày làm việc: 13/12/2026 (Asia/Saigon). Báo cáo này được tạo từ các checkpoint thực tế; "
        "không điền điểm paper vào các kết quả chưa chạy.", "",
        f"Mốc chụp trạng thái: `{utc_now()}`. Nếu tiến trình continuation còn chạy, số lượng mới nhất "
        "nằm trong manifests và state.json; báo cáo sẽ được cập nhật khi chuỗi continuation kết thúc.", "",
        "## A. Implementation và kiểm chứng", "",
        "Đã đọc đầy đủ paper 19 trang, rubric và yêu cầu đính kèm; tái sử dụng core độc lập có sẵn. "
        "Không đọc, sao chép, import hoặc chạy mã TANGO gốc. Đã tải đúng 20 data assets từ commit "
        "`8ce4d380293b29853f4e4cbb13679e8e1f6722aa`; 16 benchmark khớp toàn bộ shape/số lớp Table 1, "
        "bao gồm đặc trưng AE 64 chiều gốc.", "",
        "Core sửa `src/model.py` (memory preflight, optional budget), `src/typicality.py` "
        "(báo lỗi overflow). Module mới: `datasets.py`, `baselines.py`, `resources.py`, "
        "`experiment_variants.py`, `experiment_store.py`, `experiment_artifacts.py`. "
        "Thêm package `experiments/` với bốn runner và shared protocol, scripts chuẩn bị dữ liệu/reference, "
        "tracking offline và notebook validation, bốn notebook Jupyter `.ipynb` cho Google Colab, "
        "configs/references/manifests và tests. Quyết định nền tảng đã được giảng viên chấp thuận "
        "và ưu tiên hơn yêu cầu nền tảng ban đầu trong rubric.", "",
        "README và .gitignore được bổ sung; requirements hiện có đã đáp ứng môi trường, không cài thêm package. "
        "Giữ nguyên notebook debug và kết quả validation cũ, không reset/commit/push Git.", "",
        tests, "",
        "Kiểm chứng gồm Typicality so với linear solve; widest paths so với oracle max–min; "
        "normalized cut; duplicates/ties/zero graphs; đúng thành phần ablation; checksum tampering; "
        "interrupted/resume, stale-source rejection, corrupted-output rerun và lock chống ghi đồng thời. "
        "Warnings graph không liên thông được giữ, không chèn cạnh giả.", "",
        "## B. Trạng thái thực nghiệm", "",
        "Mode `full` là phạm vi yêu cầu chạy, không đồng nghĩa FULL_REPRODUCTION. "
        "Số dataset dưới đây là dataset có ít nhất một kết quả, không phải tất cả baseline đã hoàn thành.", "",
        "| Run | Phân loại | Dataset có kết quả | Method/variant | Completed | Failed | Invalid | Unavailable records | Pending |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        counts = row["status_counts"]
        lines.append(f"| {row['run']} | {row['reproduction_status']} | {row['datasets_with_results']} | "
            f"{len(row['completed_methods_or_variants'])} | {counts.get('completed',0)} | {counts.get('failed',0)} | "
            f"{counts.get('invalid',0)} | {counts.get('unavailable',0)} | {counts.get('pending',0)} |")
    lines += ["", "Unavailable scope records trong grid gom một method/dataset không chạy được, "
        "không được hiểu là chỉ thiếu một cấu hình. Nguyên grid C.1 được lưu trong `protocol.json` và "
        "`configs/paper_protocol.json`. Ví dụ QKSPP có 99×11=1089 settings/dataset; CPF presets và "
        "USPEC k endpoints vẫn UNRESOLVED, không gán số lượng giả.", ""]
    for row in summary:
        if "TANGO_status_counts" in row:
            lines += [f"- {row['run']}: riêng TANGO `{json.dumps(row['TANGO_status_counts'])}`; "
                f"{row['datasets_with_all_99_TANGO_k_processed']} dataset đã xử lý đủ 99 k. "
                f"Có {row['reused_completions']} completion dùng lại đúng hash trong toàn run."]
    lines += ["", "### Artifact index", ""]
    for row in summary:
        lines.append(f"- `{row['run']}`: figures `{', '.join(row['figures']) or 'chưa tạo'}`; "
                     f"tables `{', '.join(row['tables']) or 'chưa tạo'}`.")
    lines += ["", "### EXP01", "",
        "Đã xử lý 536 cấu hình trên cả bốn dataset gốc, giữ k=20/30/70/30. "
        "Bảng metric là supplementary vì Figure 4 không công bố metric đầy đủ. "
        "`figure_04_reproduction.png/.pdf` vẽ stages, modes và cạnh giữ/cắt từ kết quả thực tế.", "",
        "Quick Shift/DPC dùng A/rho được định nghĩa trong paper nhưng threshold grid do nhóm công bố. "
        "Tiêu chí primary là c≤q≤2c. DS1 có forest floor 8>6, DS4 có 10>6; vì chỉ cắt cạnh, "
        "không threshold nào trong protocol này có thể giảm số cụm xuống khoảng primary. "
        "Các panel đó ghi NA; `supplementary_figure_04_unconstrained.png/.pdf` hiển thị best-ARI thực tế "
        "ngoài phạm vi với chú thích, không gọi là lựa chọn hợp lệ. `synthetic_selected_configurations.csv` "
        "lưu rõ eligibility/fallback. Vì vậy Figure 4 chưa khớp đầy đủ paper dù mọi cấu hình đã chạy.", ""]
    if "exp01_full" in bundles:
        full = [r for r in bundles["exp01_full"][2] if r["status"] == "completed" and r["variant"] == "TANGO"]
        lines += ["| Dataset | ARI (%) | NMI (%) | ACC (%) | Modes |", "|---|---:|---:|---:|---:|"]
        for r in sorted(full,key=lambda r:r["dataset"]):
            lines.append(f"| {r['dataset']} | {r['ARI']*100:.4f} | {r['NMI']*100:.4f} | {r['ACC']*100:.4f} | {r.get('n_modes')} |")
    lines += ["", "### EXP02", "",
        "Stage A dùng đúng Table 2: TANGO và KNN-SC đã chạy trên đủ 16 dataset. "
        "Chín baseline chuyên biệt chưa có executable adapter đã được xác minh; "
        "xem lý do, sources/license/runtime trong `dataset_and_baseline_provenance.md`. "
        "Không thay bằng K-means/DBSCAN. Mọi bảng/hình giữ đủ 16×11 ô, ô thiếu là NA.", "",
        "Stage A có sai lệch lớn trên một số dataset. Đã điều tra trước grid; "
        "xem [báo cáo diagnostic](stage_a_diagnostics.md). Những phép thử supplementary "
        "không thay kết quả chính hoặc dùng để chọn seed tốt nhất.", ""]
    if "exp02_reported" in bundles:
        reference = {}
        with (ROOT / "references" / "paper_table_2.csv").open(encoding="utf-8") as stream:
            reference = {(r["dataset"],r["algorithm"]):r for r in csv.DictReader(stream)}
        lines += ["| Dataset | Paper ARI (%) | Tái lập ARI (%) | Chênh lệch (pp) | NMI (%) | ACC (%) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for r in bundles["exp02_reported"][2]:
            if r["algorithm"] != "TANGO" or r["status"] != "completed":
                continue
            p = float(reference[(r["dataset"],"TANGO")]["paper_ari"])*100
            lines.append(f"| {r['dataset']} | {p:.2f} | {r['ARI']*100:.4f} | {r['ARI']*100-p:+.4f} | {r['NMI']*100:.4f} | {r['ACC']*100:.4f} |")
        for method in ("TANGO", "KNN-SC"):
            actual = [r for r in bundles["exp02_reported"][2] if r["algorithm"] == method and r["status"] == "completed"]
            differences, matched = [], []
            for r in actual:
                p = reference[(r["dataset"], method)]
                differences.append(abs(r["ARI"]-float(p["paper_ari"]))*100)
                if all(round(r[m]*100, 2) == round(float(p["paper_"+m.lower()])*100, 2)
                       for m in ("ARI", "NMI", "ACC")):
                    matched.append(r["dataset"])
            if actual:
                lines += ["", f"{method}: khớp cả ba metric sau làm tròn hai chữ số trên {len(matched)}/{len(actual)} "
                    f"dataset ({', '.join(matched)}); mean absolute ARI deviation "
                    f"{sum(differences)/len(differences):.5f} pp, maximum {max(differences):.5f} pp."]
    lines += ["", "`paper_vs_reproduction.csv` giữ signed/absolute differences bằng percentage points và "
        "relative error (%) riêng. Zero-reference có relative error undefined; reference gần zero "
        "có thể làm relative error lớn. `figure_05_reproduction`, Table 2 reproduction, deviation heatmaps "
        "và runtime CSV đều được tạo từ actual rows. Không đủ baseline để kết luận ranking tổng thể.", "",
        "### EXP03", "",
        "Phạm vi giữ đúng sáu dataset, bốn thuật toán và k=2..100; beta QKSPP=.7, CPF=.5. "
        "Các baseline unavailable có scope record cho toàn bộ 99 k. Reuse chỉ khi exact checksum, "
        "preprocessing, params, seed và source/package fingerprints trùng. Đường Figure 9 giữ gap, "
        "không smoothing/nội suy. Stability summary chỉ phản ánh phần thực sự đã quan sát; "
        "không suy ra TANGO ổn định hơn baseline chưa chạy.", "",
        "### EXP04", "",
        "Giữ tám dataset và bốn variants. TANGO-a trực tiếp point-level PBSim/spectral; "
        "TANGO-b dùng roots của strict-density forest, không Typicality; TANGO-c dùng trực tiếp sublabels, "
        "không path/spectral và không ép số cụm. Full TANGO dùng cùng core với EXP02/03. "
        "TANGO-b và shared Table2 k là controlled implementation decisions, không khẳng định exact Figure 10. "
        "Các lỗi q<c hoặc RAM không được xử lý bằng thay k/c hoặc giả metric. Negative performance drops "
        "được giữ khi variant tốt hơn full. Không có raw numerical reference Figure 10 nên không tuyên bố "
        "so sánh exact bar heights; không digitize thành kết quả thực nghiệm.", "",
        "## C. Deviations, unknowns và paper discrepancies", "",
        "- `PAPER_EXPLICIT`: exact data assets, all Table1 shapes/classes, min-max benchmark, true target count, "
        "reported TANGO k và đủ 176 rows Table2/528 metric cells; hai paper failure rows giữ NA.",
        "- `IMPLEMENTATION_DECISION`: seed42, NMI arithmetic, Hungarian ACC, deterministic ties, "
        "scikit-learn spectral precomputed/ARPACK/K-means/n_init20; ARI-primary oracle selection, "
        "NMI/ACC cùng configuration. Ground truth tuning là oracle benchmark, không phải parameter "
        "selection hoàn toàn unsupervised trong ứng dụng.",
        "- `UNRESOLVED`: Definition5 C(intra)=1 nhưng inter A*rho*rho có thể >1; "
        "giữ Algorithm3 contraction, không normalize/clip thêm. Dòng C!=1 được hiểu theo endpoints "
        "liên sub-cluster để không mất cạnh thực có weight1.",
        "- `UNRESOLVED`: Table2 DPC-DBFN/wdbc198 và KNN-SC/ver2190 vượt C.1's100; "
        "hai protocols được giữ riêng. Banknote TANGO Figure5=96.24/93.17/99.05 và "
        "Table2=96.53/93.59/99.13; Table2 là primary reported-setting reference, không kết luận bảng đúng hơn hình.",
        "- `IMPLEMENTATION_DECISION`/`UNRESOLVED`: DS3 giữ47 noise labels-1 như một category, target8; "
        "paper không công bố noise policy Figure4. TANGO-b original rule, Figure10 k, "
        "manual core choices và CPF presets cũng chưa xác định.",
        "- `DEVIATION`: Figure4 threshold search do nhóm định nghĩa; primary panels không eligible được "
        "giữ NA và tách supplementary. Nine unavailable baselines và pending grid configurations "
        "ngăn mọi claim FULL_REPRODUCTION.", "",
        "## D. Reproduction, tracking và validation", "",
        "Lệnh PowerShell đầy đủ: [reproduction_execution.md](reproduction_execution.md). "
        "Bốn notebook Jupyter đọc/check artifacts và gọi runner độc lập khi được cấu hình; "
        "Google Colab là nền tảng hosted đã được chấp thuận. Kiểm tra local bằng "
        "`python -m scripts.validate_reproduction_notebooks` dùng kernel sạch và Run All. "
        "Kiểm tra notebook `.ipynb` được ghi riêng với execution scope và không chứng nhận "
        "thực thi trên Google Colab. Chưa có W&B public project đã xác minh. "
        "W&B offline tables chứa actual configuration rows, "
        "status, metrics, params, seed, runtime, modes, dataset/source versions và environment; "
        "không upload raw datasets/labels/credentials. Evidence trong `results/reproduction_tracking/`.", "",
        "| Run | Provenance hợp lệ | Configurations kiểm tra | Artifacts kiểm tra |", "|---|---|---:|---:|"]
    for row in summary:
        v=row["provenance"]
        validation_label = str(v["valid"])
        if v["valid"] and not row["artifact_inventory_present"]:
            validation_label = "Checkpoint hợp lệ; artifact inventory đang chờ"
        lines.append(f"| {row['run']} | {validation_label} | {v['checked_configurations']} | {v['checked_artifacts']} |")
    lines += ["", "Evidence unit/integration tests nằm trong `results/reproduction_validation/`; "
        "Bằng chứng Jupyter gồm notebook đã thực thi và `validation.json` tại output được "
        "chọn khi chạy validator; local execution không thay thế hosted Colab verification. "
        "Memory preflight dùng ước lượng sáu ma trận float64 q², không phải peak RAM measurement. "
        "Runtime một lần đo, một thread, chịu ảnh hưởng tải máy; không dùng để tuyên bố performance benchmark "
        "cùng hardware với paper.", "",
        "## E. Phần còn lại và tiếp tục đúng checkpoint", "",
        "Grid đã khởi tạo đủ phạm vi nhưng cấu hình pending chưa chạy, không được tính completed. "
        "Các scope records unavailable cần adapter gốc/độc lập đúng phương pháp và runtime/license tương thích; "
        "không chỉ chạy lại command là giải quyết được manual cores/presets không công bố.", "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp02_benchmark --mode resume --output results/reproduction/exp02_grid",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp03_sensitivity --mode resume --output results/reproduction/exp03_full",
        ".\\.venv\\Scripts\\python.exe -m experiments.exp04_ablation --mode resume --output results/reproduction/exp04_full --retry-failed",
        "```", "",
        "Khi thay implementation/protocol/data/package, giữ run cũ và dùng output mới; stale results bị từ chối. "
        "Không triển khai custom ablation, new dataset, significance testing, image segmentation, noise "
        "robustness hoặc limitation experiment ngoài scope được yêu cầu.", ""]
    continuation_states = sorted((ROOT / "results" / "reproduction_continuation").glob("*/state.json"),
                                 key=lambda path: path.stat().st_mtime)
    if continuation_states:
        state_path = continuation_states[-1]
        state = json.loads(state_path.read_text(encoding="utf-8"))
        lines += [f"Continuation ghi nhận PID `{state.get('pid')}`, trạng thái `{state.get('status')}`. "
            f"State/logs: `{state_path.relative_to(ROOT).as_posix()}`. "
            "Đây là trạng thái tại mốc chụp báo cáo; kiểm tra PID/state để biết tiến trình còn sống.", ""]
    lines += ["## File mới trong nhiệm vụ", ""]
    legacy = {
        "src/__init__.py", "src/utils.py", "src/typicality.py", "src/similarity.py",
        "src/path_similarity.py", "src/model.py", "src/metrics.py", "src/dependency.py",
        "tests/test_typicality.py", "tests/test_similarity.py", "tests/test_path_similarity.py",
        "tests/test_model.py", "tests/test_metrics.py", "tests/test_dependency.py",
        "scripts/__init__.py", "scripts/validation_common.py", "scripts/validate_wdbc.py",
        "scripts/validate_tango.py", "scripts/record_independent_state.py",
        "scripts/execute_debug_notebook.py", "scripts/build_debug_notebook.py",
        "docs/validation_report.md", "docs/python_crash_diagnostic.md", "docs/implementation_plan.md",
        "docs/implementation_notes.md", "docs/algorithm_design.md", "notebooks/00_algorithm_debug.ipynb",
    }
    new_files = set()
    for directory in ("src", "tests", "scripts", "docs", "notebooks", "experiments", "configs", "references"):
        for path in (ROOT / directory).rglob("*"):
            relative = path.relative_to(ROOT).as_posix()
            if (path.is_file() and path.suffix in (".py", ".ipynb", ".md", ".json", ".csv")
                    and relative not in legacy
                    and "__pycache__" not in path.parts
                    and ".ipynb_checkpoints" not in path.parts):
                new_files.add(relative)
    new_files.add("docs/experimental_reproduction_report.md")
    lines += [f"- `{name}`" for name in sorted(new_files)]
    lines += ["", "Generated datasets và hàng nghìn per-configuration artifacts không liệt kê từng file "
        "ở đây; paths/hashes đầy đủ nằm trong dataset manifests và experiment manifests.", ""]
    destination = ROOT / "docs" / "experimental_reproduction_report.md"
    destination.write_text("\n".join(lines),encoding="utf-8")
    print(destination)
    print(json.dumps({"runs":summary},ensure_ascii=False,indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
