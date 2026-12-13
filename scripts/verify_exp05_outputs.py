"""Verify saved EXP05 evidence, equations, pairing and recomputed evaluation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from experiments.exp05_ablation import feature_hash
from src.ablation_artifacts import load_bundle
from src.experiment_store import save_json
from src.metrics import evaluate_clustering


def verify(output):
    """Inspect every actual checkpoint without refitting or changing evidence."""
    output = Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    errors, checked, groups = [], 0, defaultdict(list)
    studies = [f"EXP05{letter}" for letter in ("A","B")
               if manifest["study_selection"] in (letter,"all")]
    for study in studies:
        bundle = load_bundle(output,study)
        errors.extend(bundle["errors"])
        for row in bundle["records"]:
            if row["status"] not in ("completed","insufficient_subclusters"):
                if row["status"] == "failed":
                    errors.append(f"Implementation failure: {row['config_id']} {row.get('error')}")
                else:
                    errors.append(f"Not executed: {row['config_id']} {row['status']}")
                continue
            try:
                with np.load(output / "arrays" / f"{row['config_id']}.npz",allow_pickle=False) as asset:
                    a = dict(asset)
                n = len(a["X"])
                assert feature_hash(a["X"]) == row["dataset_checksum"], "feature hash"
                A = csr_matrix((a["A_data"],a["A_indices"],a["A_indptr"]),shape=(n,n))
                assert np.max(np.abs((A-A.T).data),initial=0) < 1e-12, "symmetric A"
                assert not np.any(A.diagonal()), "zero A diagonal"
                rho,leaders,weights,T = [a[key] for key in ("rho","leaders","weights","typicality")]
                assert np.isfinite(rho).all() and np.all((rho>=0)&(rho<=1)), "density range"
                children = np.flatnonzero(leaders>=0)
                assert np.all(rho[leaders[children]]>rho[children]), "strict density ascent"
                assert np.all(weights[leaders<0]==0), "root weights"
                assert np.all((weights[children]>0)&(weights[children]<=1)), "dependency range"
                propagated = rho + np.bincount(leaders[children],weights=weights[children]*T[children],minlength=n)
                np.testing.assert_allclose(T,propagated,rtol=1e-12,atol=1e-12)
                expected_parents = leaders.copy()
                expected_parents[children[T[children]>=T[leaders[children]]]] = -1
                np.testing.assert_array_equal(a["parents"],expected_parents)
                np.testing.assert_array_equal(a["modes"],np.flatnonzero(expected_parents<0))
                assert len(a["modes"]) == row["q"], "mode count"
                assert len(np.unique(a["sub_labels"])) == row["q"], "subcluster count"
                if row["strategy"] == "uniform":
                    assert np.all(weights[children]==1), "uniform weights"
                    assert np.all(T[leaders[children]]>T[children]), "uniform theorem"
                    np.testing.assert_array_equal(a["parents"],leaders)
                W = a["pbsim"]
                assert np.isfinite(W).all() and np.all(W>=0), "finite PBSim"
                np.testing.assert_allclose(W,W.T,atol=1e-12)
                assert not np.any(W.diagonal()), "zero affinity diagonal"
                assert W.max(initial=0)<=1+1e-12, "normalized aggregation range"
                if row["status"] == "insufficient_subclusters":
                    assert row["q"]<row["K"] and "labels" not in a, "no artificial labels"
                    assert not any(metric in row for metric in ("ARI","NMI","ACC")), "no failure score"
                else:
                    mask = a["evaluation_mask"]
                    assert len(np.unique(a["labels"]))==row["K"], "target cluster count"
                    actual = evaluate_clustering(a["y"][mask],a["labels"][mask])
                    for metric,value in actual.items():
                        assert abs(value-row[metric])<1e-12, f"recomputed {metric}"
                groups[(study,row["setting_id"],row["dataset_seed"],row["algorithm_seed"])].append((row,a))
                checked += 1
            except (AssertionError,ValueError,KeyError,OSError) as error:
                errors.append(f"{row['config_id']}: {error}")
    paired = 0
    for (study,*_),items in groups.items():
        keys = ["X","A_data","A_indices","A_indptr","rho","leaders","ranks"]
        if study == "EXP05B":
            keys += ["weights","typicality","parents","roots","modes","sub_labels"]
        for row,a in items[1:]:
            for key in keys:
                if not np.array_equal(a[key],items[0][1][key]):
                    errors.append(f"Controlled upstream differs: {study} {row['config_id']} {key}")
            if study == "EXP05B":
                support = {(int(u),int(v)) for _,u,v in a["edges"]}
                reference = {(int(u),int(v)) for _,u,v in items[0][1]["edges"]}
                if support != reference:
                    errors.append(f"B support differs: {row['config_id']}")
        paired += 1
    report = {"valid":not errors,"errors":errors,"checked_configurations":checked,
              "paired_settings_checked":paired,"status_counts":manifest["status_counts"],
              "source_sha256":manifest["implementation"]["sha256"],
              "config_sha256":manifest["config_hash"],
              "tracking":manifest.get("tracking",{})}
    return report


def main():
    """Save verification outside the run inventory, leaving raw outputs intact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    parser.add_argument("--report",required=True)
    args = parser.parse_args()
    result = verify(args.output)
    save_json(args.report,result)
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
