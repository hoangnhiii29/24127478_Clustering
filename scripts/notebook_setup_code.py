"""Shared self-contained setup, embedded before any project/numerical import."""
from textwrap import dedent
import nbformat as nbf


def environment_cells():
    """Return the shared Markdown and code cells for local or Colab setup.

    The code cell verifies the project checkout, prepares dependencies, and
    loads the environment checks when the notebook runs.
    """
    return [nbf.v4.new_markdown_cell(dedent('''
        ## Environment — một source revision cho local và Google Colab

        Trên Colab, đặt `TANGO_SOURCE_REF` thành **commit SHA đầy đủ đã push** trước
        Run All. `TANGO_REPO_URL` mặc định là origin chính thức bên dưới. Cell setup
        chỉ clone khi chưa có checkout và từ chối checkout sai revision. Source,
        runners, configs và metrics được dùng chung; notebook không chứa thuật toán.

        CPU đủ cho EXP01–EXP06; không cần GPU. Dùng requirements-colab.txt, Python
        >=3.11, seed theo protocol, một native thread và memory policy của runner.
        Colab giữ Jupyter/kernel có sẵn; chỉ cài dependencies thực nghiệm đã pin.
        Nếu báo imported/installed khác nhau, chọn Runtime → Restart session rồi
        Runtime → Run all từ Cell A; chỉ chạy lại cell setup không nạp lại thư viện.

        Cell A chọn `fresh` (mặc định smoke), `historical_review` (chỉ đọc), hoặc
        `resume` (chỉ checkpoint tương thích). Full grid cần chọn scope rõ ràng;
        smoke và kết quả lịch sử có output riêng. W&B tự cấu hình tại Cell D. Muốn tải
        data EXP01–EXP04, đặt `TANGO_PREPARE_DATA=1` trước Run All hoặc chạy
        `python -m scripts.prepare_datasets`. EXP05 sinh dữ liệu từ config; EXP06
        dùng Wine đi kèm sklearn và Optdigits UCI đầy đủ. Xem hai hướng dẫn trong docs.
        Kiểm tra local không chứng nhận hosted Colab execution.
        ''').strip()), nbf.v4.new_code_cell(dedent('''
        import importlib.util
        import os
        from pathlib import Path
        import re
        import subprocess
        import sys

        REPO_URL = os.environ.get("TANGO_REPO_URL", "https://github.com/hoangnhiii29/24127478_Clustering.git")
        SOURCE_REF = os.environ.get("TANGO_SOURCE_REF", "")
        try:
            IN_COLAB = importlib.util.find_spec("google.colab") is not None
        except (ImportError, ModuleNotFoundError):
            IN_COLAB = False
        if SOURCE_REF and not re.fullmatch(r"[0-9a-fA-F]{40}", SOURCE_REF):
            raise ValueError("SOURCE_REF must be a full immutable Git commit SHA")
        if IN_COLAB and not SOURCE_REF:
            raise RuntimeError("Set TANGO_SOURCE_REF to the official published commit before Run All")
        _override = os.environ.get("TANGO_PROJECT_ROOT")
        _checkout = Path(os.environ.get("TANGO_CHECKOUT_DIR", "/content/TANGO_Project")).expanduser()
        _candidates = ([Path(_override).expanduser()] if _override else []) + [Path.cwd(), *Path.cwd().parents]
        if IN_COLAB:
            _candidates.append(_checkout)
        project_root = next((p.resolve() for p in _candidates if (p / "src/model.py").is_file()
                             and (p / "requirements-colab.txt").is_file()), None)
        if project_root is None and IN_COLAB:
            if _checkout.exists():
                raise RuntimeError(f"Checkout directory exists but is missing src/model.py or requirements-colab.txt: {_checkout}. "
                                   "Set TANGO_PROJECT_ROOT to a valid project or TANGO_CHECKOUT_DIR to a new directory")
            subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--no-checkout", REPO_URL, str(_checkout)], check=True)
            subprocess.run(["git", "-C", str(_checkout), "checkout", "--detach", SOURCE_REF], check=True)
            project_root = _checkout.resolve()
        if project_root is None:
            raise RuntimeError("Clone the repository and set TANGO_PROJECT_ROOT")
        if SOURCE_REF:
            _head = subprocess.check_output(["git", "-C", str(project_root), "rev-parse", "HEAD"], text=True).strip()
            if _head.lower() != SOURCE_REF.lower():
                raise RuntimeError("Checkout differs from SOURCE_REF; no automatic branch switch")
        os.chdir(project_root)
        sys.path.insert(0, str(project_root))
        for _thread in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[_thread] = "1"
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        if IN_COLAB:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(project_root / "requirements-colab.txt")], check=True)
        from scripts.notebook_runtime import check_environment
        WORKFLOW_MODE = check_environment(project_root)
        if os.environ.get("TANGO_PREPARE_DATA") == "1":
            subprocess.run([sys.executable, "-m", "scripts.prepare_datasets"], cwd=project_root, check=True)
        print({"project_root": str(project_root), "source_ref": SOURCE_REF or "local working tree; actual source hashes recorded",
               "workflow": WORKFLOW_MODE, "python": sys.version.split()[0], "hosted_colab": IN_COLAB})
        ''').strip())]
