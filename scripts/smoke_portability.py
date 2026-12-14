"""Bounded fresh smoke executions in new outputs only; never resumes history."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from src.experiment_store import validate_run
from src.ablation_artifacts import load_bundle
from experiments.exp06_new_datasets import _verify

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--output", required=True)
    args = parser.parse_args(); output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for variable in ("WANDB_CONFIG_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR"):
        folder = output / variable.lower(); folder.mkdir(); env[variable] = str(folder)
    specs = [
        ("EXP01", "experiments.exp01_synthetic", ["--mode", "smoke", "--max-configurations", "2", "--no-cache"]),
        ("EXP05A", "experiments.exp05_ablation", ["--mode", "smoke", "--study", "A"]),
        ("EXP06", "experiments.exp06_new_datasets", ["--mode", "smoke", "--datasets", "wine", "--algorithms", "TANGO",
            "--max-runs", "2", "--no-resume", "--no-download", "--cache-dir", str(ROOT / "data/exp06")]),
    ]
    records = []
    for name, module, arguments in specs:
        run = output / name.lower()
        command = [sys.executable, "-B", "-m", module, "--output", str(run), "--wandb", "offline", *arguments]
        with (output / (name + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError(f"{name} smoke failed; inspect its log")
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if name == "EXP01":
            validation = validate_run(run)
        elif name == "EXP05A":
            validation = {"valid": not load_bundle(run, "EXP05A")["errors"]}
        else:
            _verify(run, manifest); validation = {"valid": True}
        if not validation["valid"]: raise RuntimeError(str(validation))
        records.append({"experiment": name, "command": command, "exit_code": result.returncode,
                        "strict_validation": validation, "output": str(run),
                        "source_fingerprint": manifest["implementation"]["sha256"],
                        "status_counts": manifest.get("status_counts", manifest.get("counts")),
                        "wandb_mode": "offline", "hosted_colab_verified": False})
        (output / "summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
        print(name + ": fresh bounded smoke and strict validation passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
