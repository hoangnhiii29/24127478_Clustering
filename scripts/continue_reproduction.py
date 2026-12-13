"""Continue expensive exact grids sequentially without keeping a notebook open.

This process changes no source code and resumes only existing, compatible runs.
Its JSON state and per-step logs make an unattended continuation reviewable.
"""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.experiment_store import ROOT, save_json, utc_now


def _stop_child(child):
    """Stop the owned direct child when continuation cannot keep supervising it."""
    if child is None or child.poll() is not None:
        return
    try:
        child.terminate()
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=10)
    except OSError:
        # The child may exit between poll and terminate.
        pass


def main():
    """Resume all feasible pending configurations, then refresh validation/tracking."""
    folder = ROOT / "results" / "reproduction_continuation"
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
    destination = folder / name
    destination.mkdir()
    state_path = destination / "state.json"
    steps = [
        ("EXP02_grid", ["-m", "experiments.exp02_benchmark", "--mode", "resume", "--output", "results/reproduction/exp02_grid"]),
        ("EXP03_full", ["-m", "experiments.exp03_sensitivity", "--mode", "resume", "--output", "results/reproduction/exp03_full"]),
        ("EXP04_full", ["-m", "experiments.exp04_ablation", "--mode", "resume", "--output", "results/reproduction/exp04_full"]),
    ]
    for experiment, module, output in [
        ("EXP01", "exp01_synthetic", "exp01_full"),
        ("EXP02_reported", "exp02_benchmark", "exp02_reported"),
        ("EXP02_grid", "exp02_benchmark", "exp02_grid"),
        ("EXP03", "exp03_sensitivity", "exp03_full"),
        ("EXP04", "exp04_ablation", "exp04_full"),
    ]:
        steps.append(("validate_" + experiment, ["-m", "experiments." + module,
            "--output", "results/reproduction/" + output, "--validate-only"]))
    steps += [
        ("saved_predictions", ["-m", "scripts.validate_reproduction_outputs",
            "results/reproduction/exp01_full", "results/reproduction/exp02_reported",
            "results/reproduction/exp02_grid", "results/reproduction/exp03_full",
            "results/reproduction/exp04_full", "--evidence",
            "results/reproduction_output_validation_continued/" + name]),
        ("notebooks", ["-m", "scripts.validate_reproduction_notebooks", "--output",
                       "results/reproduction_notebook_validation_continued/" + name]),
        ("wandb_offline", ["-m", "scripts.log_reproduction_wandb",
            "results/reproduction/exp01_full", "results/reproduction/exp02_reported",
            "results/reproduction/exp02_grid", "results/reproduction/exp03_full",
            "results/reproduction/exp04_full", "--mode", "offline"]),
        ("report", ["-m", "scripts.report_reproduction"]),
    ]
    state = {"pid": os.getpid(), "start_timestamp": utc_now(), "status": "running",
             "steps": [], "policy": "one sequential child process; native fitting pools limited to one thread by runners"}
    save_json(state_path, state)
    for label, arguments in steps:
        started = time.perf_counter()
        log = destination / (label + ".log")
        step = {"name": label, "command": [sys.executable, *arguments],
                "start_timestamp": utc_now(), "status": "running",
                "log": str(log.relative_to(ROOT))}
        state["steps"].append(step)
        save_json(state_path, state)
        environment = os.environ.copy()
        environment["PYTHONUTF8"] = "1"
        child = None
        interrupted = False
        try:
            with log.open("w", encoding="utf-8") as stream:
                child = subprocess.Popen([sys.executable, *arguments], cwd=ROOT,
                    env=environment, stdout=stream, stderr=subprocess.STDOUT)
                step["child_pid"] = child.pid
                save_json(state_path, state)
                exit_code = child.wait()
        except (Exception, KeyboardInterrupt) as error:
            interrupted = isinstance(error, KeyboardInterrupt)
            _stop_child(child)
            exit_code = 130 if interrupted else 1
            step.update(error_type=type(error).__name__, error_message=str(error))
        step.update(exit_code=exit_code, end_timestamp=utc_now(),
                    runtime_seconds=time.perf_counter()-started,
                    status="completed" if exit_code == 0 else "interrupted" if interrupted else "failed")
        save_json(state_path, state)
        if exit_code:
            state.update(status="interrupted" if interrupted else "failed",
                         end_timestamp=utc_now(), failed_step=label)
            save_json(state_path, state)
            print(json.dumps(state),flush=True)
            return exit_code
    state.update(status="completed",end_timestamp=utc_now())
    save_json(state_path,state)
    print(json.dumps(state),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
