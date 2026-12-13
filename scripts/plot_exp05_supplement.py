"""Add EXP05B sub-cluster ceilings and transparently selected outcome panels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.ablation_artifacts import read_arrays, _scatter
from src.experiment_store import digest_file, run_directory_lock, save_json


def generate(output):
    """Plot from verified rows; disclose outcome-based descriptive selection."""
    output = Path(output).resolve()
    with run_directory_lock(output):
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        for relative,checksum in manifest["artifact_hashes"].items():
            if digest_file(output / relative) != checksum:
                raise ValueError(f"Changed artifact: {relative}")
        rows = [json.loads((output / "configurations" / f"{identity}.json").read_text(encoding="utf-8"))
                for identity in manifest["active_configuration_ids"]]
        rows = [r for r in rows if r["experiment"] == "EXP05B" and r["status"] == "completed"]
        if not rows:
            return
        directory = output / "EXP05B/figures"
        directory.mkdir(parents=True,exist_ok=True)
        fig,axes = plt.subplots(1,3,figsize=(12,3.6))
        for variant in sorted({r["variant"] for r in rows}):
            selected = [r for r in rows if r["variant"] == variant]
            upper = [r["diagnostics"]["subclusters"]["ACC_upper"] for r in selected]
            mixed = [r["diagnostics"]["subclusters"]["mixed_point_fraction"] for r in selected]
            acc = [r["ACC"] for r in selected]
            axes[0].scatter(upper,acc,s=12,alpha=.45,label=variant)
            axes[1].scatter(mixed,acc,s=12,alpha=.45,label=variant)
            axes[2].scatter([r["q"] for r in selected],acc,s=12,alpha=.45,label=variant)
        axes[0].plot([0,1],[0,1],ls="--",color="black",lw=.7)
        axes[0].set(xlabel="Indivisible sub-cluster ACC upper bound",ylabel="Final Hungarian ACC")
        axes[1].set(xlabel="Evaluated fraction in mixed-label sub-clusters",ylabel="Final ACC")
        axes[2].set(xlabel="q before aggregation",ylabel="Final ACC")
        axes[0].legend(fontsize=7)
        fig.suptitle("B10: upstream quality limits aggregation; points are descriptive runs, not independent tests")
        fig.tight_layout()
        for extension in ("png","pdf"):
            fig.savefig(directory / f"B10_subcluster_quality.{extension}",dpi=220,bbox_inches="tight")
        plt.close(fig)
        pairs = defaultdict(dict)
        for row in rows:
            pairs[(row["setting_id"],row["dataset_seed"],row["algorithm_seed"])][row["strategy"]] = row
        differences = [(pair["density"]["ARI"]-pair["no_density"]["ARI"],key,pair)
                       for key,pair in pairs.items() if "density" in pair and "no_density" in pair]
        differences.sort(key=lambda item:(item[0],item[1]))
        panels = []
        if differences:
            if differences[0][0]<0:
                panels.append(("Largest observed NoDensity advantage",differences[0]))
            if differences[-1][0]>0:
                panels.append(("Largest observed Density advantage",differences[-1]))
            neutral = next((item for item in differences if abs(item[0])<1e-12),None)
            if neutral:
                panels.append(("First paired tie",neutral))
        if panels:
            fig,axes = plt.subplots(len(panels),3,figsize=(12,3.5*len(panels)),squeeze=False)
            selections = []
            for axisrow,(title,(difference,key,pair)) in zip(axes,panels):
                density = read_arrays(output,pair["density"])
                plain = read_arrays(output,pair["no_density"])
                _scatter(axisrow[0],density,title=title+"\nGround truth")
                _scatter(axisrow[1],density,"labels",title=f"Density ARI={pair['density']['ARI']:.4f}")
                _scatter(axisrow[2],plain,"labels",title=f"NoDensity ARI={pair['no_density']['ARI']:.4f}")
                selections.append({"selection":title,"difference":difference,"pair_key":list(key),
                    "dataset_parameters":pair["density"]["dataset_parameters"],
                    "config_ids":[pair["density"]["config_id"],pair["no_density"]["config_id"]]})
            fig.suptitle("Descriptive extremes and tie, selected after observing all paired ARIs; no inferential selection")
            fig.tight_layout()
            for extension in ("png","pdf"):
                fig.savefig(directory / f"B7_outcome_examples.{extension}",dpi=220,bbox_inches="tight")
            plt.close(fig)
            save_json(output / "EXP05B/supplement_selection.json",selections)
        manifest.setdefault("supplement_sources",{})["scripts/plot_exp05_supplement.py"] = digest_file(__file__)
        manifest["artifact_hashes"] = {p.relative_to(output).as_posix():digest_file(p)
            for p in output.rglob("*") if p.is_file() and "wandb" not in p.relative_to(output).parts
            and p.name not in ("manifest.json",".run.lock") and not p.name.endswith(".tmp")}
        save_json(output / "manifest.json",manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    generate(parser.parse_args().output)
