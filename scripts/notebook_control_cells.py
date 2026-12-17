"""Embed workflow controls in generated notebooks without changing science cells."""

from textwrap import dedent

import nbformat as nbf


def _markdown(source):
    return nbf.v4.new_markdown_cell(dedent(source).strip())


def _code(source, label):
    return nbf.v4.new_code_cell(dedent(source).strip(), metadata={"tags": ["tango-control-" + label]})


def with_controls(cells, experiment):
    """Add A/B before dependency setup, C/D after it, and E at the end.

    Bootstrap must precede the first project import because an uploaded Colab
    notebook initially has no src/ tree. It uses the existing immutable checkout
    code, followed by stdlib-only storage controls, then the original dependency
    and environment checks. Rebuilding cannot silently drop the controls.
    """
    cells = list(cells)
    setup_index = next(i for i, cell in enumerate(cells) if cell.cell_type == "code"
                       and "WORKFLOW_MODE = check_environment(project_root)" in cell.source)
    bootstrap, runtime = cells[setup_index].source.split('for _thread in ("OMP_NUM_THREADS"', 1)
    runtime = 'for _thread in ("OMP_NUM_THREADS"' + runtime
    configuration = _code(f'''
        # Cell A: edit these controls; scientific grids/seeds stay in configs/.
        import json
        import os

        SOURCE_REF = ""  # Colab: full SHA40 of the published commit containing this notebook/helper.
        REPO_URL = "https://github.com/hoangnhiii29/24127478_Clustering.git"
        EXPERIMENT = "{experiment}"  # Fixed identity of this notebook.
        WORKFLOW = "fresh"          # fresh | resume | historical_review
        RUN_SCOPE = "smoke"         # DEBUG: smoke; EXP05: smoke/core/extended; others: smoke/full
        BENCHMARK_STAGE = "reported"  # EXP02 only: reported | grid
        RUN_LABEL = "{experiment.lower()}_smoke_colab_a"  # Stable name; retain it when resuming.
        USE_DRIVE = False
        OUTPUT_ROOT = ""            # Empty: /content/tango_runs, Drive, or local results/colab_runs.

        WANDB_MODE = "auto"         # auto | online | offline | disabled
        WANDB_PROJECT = ""          # Fresh: tango_reproduction_final; resume: saved destination.
        WANDB_ENTITY = ""           # Fresh: project team; resume: saved entity. Explicit override allowed.

        # Historical review only. Upload the archive before Run All when using file.
        BUNDLE_ID = ""              # Empty: full bundle for this experiment; EXP05 defaults to Core.
        BUNDLE_SOURCE = "file"      # file | url
        BUNDLE_LOCATION = ""        # Uploaded file, Drive path, local archive, or direct HTTPS URL.

        _control_keys = ("SOURCE_REF", "REPO_URL", "EXPERIMENT", "WORKFLOW", "RUN_SCOPE",
                         "BENCHMARK_STAGE", "RUN_LABEL", "USE_DRIVE", "OUTPUT_ROOT",
                         "BUNDLE_ID", "BUNDLE_SOURCE", "BUNDLE_LOCATION",
                         "WANDB_MODE", "WANDB_PROJECT", "WANDB_ENTITY")
        _control_settings = {{key: globals()[key] for key in _control_keys}}
        # Used by local validation tools; normal interactive use edits the fields above.
        _control_overrides = json.loads(os.environ.get("TANGO_NOTEBOOK_CONFIG", "{{}}"))
        if not isinstance(_control_overrides, dict) or set(_control_overrides) - set(_control_keys) - {{
                "DATA_CACHE", "REVIEW_RUN_DIRECTORY", "HISTORICAL_SOURCE",
                "EXP06_DATASETS", "EXP06_WANDB_MODE", "WANDB_PROJECT"}}:
            raise ValueError("Unknown notebook control override")
        _control_settings.update(_control_overrides)
        os.environ["TANGO_SOURCE_REF"] = _control_settings["SOURCE_REF"]
        os.environ["TANGO_REPO_URL"] = _control_settings["REPO_URL"]
    ''', "A")
    controls = [
        _markdown('''
            ### Cell B — source checkout, storage và kiểm tra trước khi chạy

            Lấy đúng source revision trước khi import helper. Mount Drive nếu đã chọn;
            fresh yêu cầu output mới, resume giữ scope/stage gốc. Không tạo scientific
            output tại bước này. W&B được cấu hình tự động sau khi cài dependencies.
        '''),
        _code(bootstrap + f'''
from src.notebook_controls import configure_run, prepare_storage
_tango_control = configure_run(project_root, IN_COLAB, _control_settings,
                               expected_experiment="{experiment}")
globals().update(_tango_control)
prepare_storage(_tango_control)
''', "B"),
        _markdown('''
            ### Shared setup — dependencies và dữ liệu

            Colab cài dependencies thực nghiệm từ `requirements-colab.txt`, giữ
            Jupyter/kernel có sẵn, kiểm Python >=3.11 và pinned versions.
            EXP01–04 chuẩn bị exact data assets; EXP05 sinh dữ liệu từ frozen config;
            EXP06 giữ Wine và full UCI Optdigits. Nếu báo imported/installed khác nhau,
            chọn **Runtime → Restart session**, rồi **Runtime → Run all** từ Cell A.
            Chỉ chạy lại cell setup không nạp lại các thư viện cũ trong RAM.
        '''),
        _code(runtime, "setup"),
        _markdown('''
            ### Cell C — historical bundle hoặc fresh/resume

            Fresh/resume bỏ qua bundle. Historical review kiểm archive SHA256, manifest
            anchor và producer/config/data/artifact chain. Producer chỉ được đọc để kiểm
            identity; thuật toán luôn import từ current checkout.
        '''),
        _code('''
            from src.notebook_controls import prepare_artifacts
            ACTIVE_RUN = prepare_artifacts(project_root, _tango_control)
            BUNDLE_ID = _tango_control["BUNDLE_ID"]
        ''', "C"),
        _markdown('''
            ### Cell D — source/environment và session receipt

            Ghi source thực tế, dirty status local, packages, config hashes và paths.
            Receipt chỉ chứng minh session setup; local Run All và hosted Colab execution
            cần evidence riêng. Source trên Colab phải đúng pin và sạch.
        '''),
        _code('''
            from src.notebook_controls import record_session
            from src.wandb_tracking import configure_tracking, wandb_cli_args
            wandb_setup = configure_tracking(_tango_control)
            session_file = record_session(project_root, _tango_control)
        ''', "D"),
    ]
    cells[setup_index:setup_index + 1] = controls
    cells[1:1] = [
        _markdown('''
            ## Run controls — cấu hình trước Run All

            Các cell A–E đã có sẵn; không cần copy cell từ hướng dẫn. Mặc định chạy
            **fresh smoke**. Colab: điền `SOURCE_REF` bằng SHA40 đã push chứa notebook
            và helper hiện tại. Local: chọn kernel `.venv`, có thể để source pin trống.
            Chỉ chọn workflow/scope/storage ở Cell A; giữ nguyên scientific settings.

            Đổi `RUN_LABEL` cho mỗi fresh run. Resume giữ label, output root, source,
            scope/stage và chỉ đổi `WORKFLOW="resume"`. Debug chỉ hỗ trợ fresh smoke.
            Để trống project/entity: fresh dùng defaults tập trung cho campaign mới,
            resume khôi phục destination đã lưu. Legacy resume thiếu destination
            phải điền project/entity gốc; không tự chuyển sang project mới.
            Full/Core/Extended phải chọn rõ ràng. W&B `auto` đọc `WANDB_API_KEY`
            từ Colab Secrets (bật Notebook access) hoặc environment. Xác thực thành
            công thì online; thiếu key/mất mạng thì offline. Project/entity ở Cell A.
            Historical review không xác thực hay upload. Không ghi API key vào cell.
        '''), configuration,
    ]
    cells += [
        _markdown('''
            ## Cell E — trạng thái và W&B tracking records

            Hiển thị counts, chế độ tracking thực tế, receipts và `.wandb` binaries.
            Online gửi kết quả từ runner; cell này không upload lại các run cũ.
            Historical bundles không kèm raw W&B directories. Smoke không thay full
            scientific evidence. Bảo toàn outputs, receipt và tracking trước khi rời runtime.
        '''),
        _code('''
            from src.notebook_controls import summarize_run
            run_status = summarize_run(_tango_control)
        ''', "E"),
    ]
    return cells
