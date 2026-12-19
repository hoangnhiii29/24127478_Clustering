"""Regenerate EXP05 tables, figures and reports solely from real checkpoints."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .portable_paths import artifact_path
from scipy.sparse import csr_matrix, triu
from scipy.sparse.csgraph import minimum_spanning_tree

from .ablation_diagnostics import summarize_records, paired_statistics
from .experiment_store import (digest_file, implementation_version, save_json,
                               stable_digest, run_directory_lock)


def flatten(value, prefix=""):
    """Flatten diagnostics without discarding nested per-cluster summaries."""
    result = {}
    for key, item in value.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(item,dict):
            result.update(flatten(item,name))
        elif isinstance(item,(list,tuple)):
            result[name] = json.dumps(item,ensure_ascii=False)
        else:
            result[name] = item
    return result


def write_csv(path, rows):
    """Write schema-unioned records; undefined values remain blank."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    rows = [flatten(row) for row in rows]
    fields = sorted(set().union(*(r.keys() for r in rows))) if rows else ["status"]
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(frame, columns=None):
    """Small Markdown table without optional tabulate dependency."""
    if frame.empty:
        return "No valid observations."
    frame = frame[columns] if columns else frame
    lines = ["| " + " | ".join(map(str,frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False,name=None):
        lines.append("| " + " | ".join("missing" if pd.isna(v) else
                     f"{v:.5g}" if isinstance(v,float) else str(v) for v in row) + " |")
    return "\n".join(lines)


def read_arrays(output, record):
    """Read only non-pickle numerical/Unicode artifacts."""
    return dict(np.load(output / "arrays" / f"{record['config_id']}.npz",allow_pickle=False))


def point_edges(arrays):
    """Return existing undirected inter-sub-cluster point edges and raw A."""
    A = csr_matrix((arrays["A_data"],arrays["A_indices"],arrays["A_indptr"]),
                   shape=tuple(arrays["A_shape"]))
    upper = triu(A,k=1,format="coo")
    keep = arrays["sub_labels"][upper.row] != arrays["sub_labels"][upper.col]
    return A,upper.row[keep],upper.col[keep],upper.data[keep]


def _save(fig, directory, name, caption):
    """Write and close ``fig`` under ``directory`` as PNG and PDF.

    ``name`` sets the file stem and ``caption`` sets the title. Return None.
    """
    fig.suptitle(caption,fontsize=11)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png",dpi=220,bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf",bbox_inches="tight")
    plt.close(fig)


def _scatter(ax, arrays, field="y", title=""):
    """Plot two-dimensional features from ``arrays`` on ``ax`` and return None.

    Color the points by ``field`` and label the panel with ``title``. When the
    label array is missing, show a message directing readers to the run status.
    """
    labels = arrays.get(field)
    if labels is None:
        ax.text(.5,.5,"No final labels: see run status",ha="center",transform=ax.transAxes)
        return
    X = arrays["X"]
    ax.scatter(X[:,0],X[:,1],c=labels,s=7,cmap="tab20",alpha=.75)
    ax.set_title(title,fontsize=9)
    ax.set_aspect("equal",adjustable="datalim")


def _curves(records, family, parameter, directory, name):
    """Write the ablation sensitivity plot for ``parameter`` within ``family``.

    Use completed ``records`` to summarize scores over dataset realizations
    for each variant, k, and compatible setting. Save under ``directory`` with
    file stem ``name`` and return None.
    """
    selected = [r for r in records if r["family"] == family]
    fig,axes = plt.subplots(1,3,figsize=(13,3.8))
    for ax,metric in zip(axes,("ARI","NMI","ACC")):
        for variant in sorted({r["variant"] for r in selected}):
            rows = [r for r in selected if r["variant"] == variant]
            groups = {}
            for row in rows:
                if metric in row and row["status"] == "completed":
                    x = row["dataset_parameters"].get(parameter,0)
                    # Curves never pool distinct k values.
                    other = {key:value for key,value in row["dataset_parameters"].items()
                             if key not in (parameter,"family","n_per_cluster")}
                    group_key = (row["k"],json.dumps(other,sort_keys=True))
                    groups.setdefault(group_key,{}).setdefault(x,{}).setdefault(row["dataset_seed"],[]).append(row[metric])
            for (k,other),values in groups.items():
                xs = sorted(values)
                realizations = {x:[np.mean(items) for items in values[x].values()] for x in xs}
                mean = [np.mean(realizations[x]) for x in xs]
                sd = [np.std(realizations[x],ddof=1) if len(realizations[x]) > 1 else 0 for x in xs]
                ax.errorbar(xs,mean,yerr=sd,marker="o",capsize=2,
                            label=f"{variant.removeprefix('TANGO-')} k={k} {other if other != '{}' else ''}",linewidth=1)
        ax.set(xlabel=parameter,ylabel=metric)
        if parameter == "density_ratio":
            ax.set_xscale("log",base=2)
        ax.grid(alpha=.2)
    handles,labels = axes[0].get_legend_handles_labels()
    if handles:
        axes[-1].legend(handles,labels,fontsize=6)
    if not selected:
        axes[1].text(.5,.5,"Not executed in this scope",ha="center",transform=axes[1].transAxes)
    _save(fig,directory,name,f"{family}: mean ± dataset SD among valid runs; failures reported separately")


def generate_figures(output,study,records):
    """Create reproducible PNG/PDF mechanism figures from saved arrays.

    Representatives are first dataset seed, smallest k, and largest density/bridge
    setting within each family. They are chosen by protocol, never by ARI.
    """
    directory = output / study / "figures"
    directory.mkdir(parents=True,exist_ok=True)
    available = [r for r in records if (output / "arrays" / f"{r['config_id']}.npz").exists()
                 and r.get("q") is not None]
    if not available:
        return
    seed = min(r["dataset_seed"] for r in available)
    k = min(r["k"] for r in available)
    primary = "gaussian" if study == "EXP05A" else "bridge"
    chosen = [r for r in available if r["family"] == primary and r["dataset_seed"] == seed and r["k"] == k]
    if not chosen:
        chosen = [r for r in available if r["dataset_seed"] == seed and r["k"] == k]
    maximum = max(r["dataset_parameters"].get("density_ratio",r["dataset_parameters"].get("bridge_ratio",0)) for r in chosen)
    chosen = [r for r in chosen if r["dataset_parameters"].get("density_ratio",r["dataset_parameters"].get("bridge_ratio",0)) == maximum]
    representative_setting = chosen[0]["setting_id"]
    representative_algorithm_seed = min(r["algorithm_seed"] for r in chosen)
    chosen = [r for r in chosen if r["setting_id"] == representative_setting
              and r["algorithm_seed"] == representative_algorithm_seed]
    arrays = [read_arrays(output,r) for r in chosen]
    first = arrays[0]
    prefix = "A" if study == "EXP05A" else "B"
    fig,axes = plt.subplots(1,len({r['family'] for r in available}),figsize=(12,3.4),squeeze=False)
    for ax,family in zip(axes[0],sorted({r['family'] for r in available})):
        row = next(r for r in available if r["family"] == family)
        _scatter(ax,read_arrays(output,row),title=family)
    _save(fig,directory,f"{prefix}1_dataset_overview","Generated datasets; nuisance points have label -1, used in fitting but masked for scoring")
    if study == "EXP05A":
        _curves(records,"gaussian","density_ratio",directory,"A2_performance")
        fig,axes = plt.subplots(1,2,figsize=(11,3.5))
        for row,a in zip(chosen,arrays):
            mask = a["leaders"] >= 0
            values = np.sort(a["weights"][mask])
            if len(values):
                axes[0].plot(values,np.arange(1,len(values)+1)/len(values),label=row["variant"])
                axes[1].scatter(a["rho"][mask],a["weights"][mask],s=4,alpha=.3,label=row["variant"])
        axes[0].set(xlabel="Dependency weight",ylabel="ECDF")
        axes[1].set(xlabel="Source estimated density",ylabel="Dependency weight")
        axes[0].legend(fontsize=6)
        _save(fig,directory,"A3_weights","Same initial dependency support; scale-matched sensitivity is custom")
        fig,axes = plt.subplots(1,len(arrays),figsize=(15,3))
        for ax,row,a in zip(np.atleast_1d(axes),chosen,arrays):
            for label in np.unique(a["y"]):
                ax.hist(a["typicality"][a["y"] == label],bins=25,alpha=.5,label=f"class {label}")
            ax.set_title(row["variant"].removeprefix("TANGO-"),fontsize=8)
            ax.set_xlabel("Raw Typicality")
        _save(fig,directory,"A4_typicality","Raw Typicality by known class; visualization does not enter fitting")
        fig,axes = plt.subplots(1,len(arrays),figsize=(15,3))
        for ax,row,a in zip(np.atleast_1d(axes),chosen,arrays):
            _scatter(ax,a,title=row["variant"].removeprefix("TANGO-"))
            children = np.flatnonzero(a["leaders"] >= 0)
            for i in children:
                j = a["leaders"][i]
                broken = a["parents"][i] == -1
                ax.plot(a["X"][[i,j],0],a["X"][[i,j],1],color="red" if broken else "gray",lw=.35,alpha=.45)
            ax.scatter(a["X"][a["modes"],0],a["X"][a["modes"],1],marker="x",c="black",s=20)
        _save(fig,directory,"A5_dependencies","Gray retained / red broken dependencies; crosses are modes")
        fig,ax = plt.subplots(figsize=(8,3.5))
        for row,a in zip(chosen,arrays):
            child = np.flatnonzero(a["leaders"] >= 0)
            margin = a["typicality"][child]-a["typicality"][a["leaders"][child]]
            relative = margin/(a["typicality"][child]+a["typicality"][a["leaders"][child]]+1e-12)
            ax.hist(relative,bins=35,histtype="step",label=row["variant"])
        ax.axvline(0,color="black",ls="--")
        ax.set(xlabel="Relative breaking margin (epsilon=1e-12)",ylabel="Edges")
        ax.legend(fontsize=6)
        _save(fig,directory,"A6_margin","Algorithm cuts at raw margin >= 0; no tolerance modifies decisions")
        _curves(records,"surrounding","density_ratio",directory,"A9_limitation")
    else:
        _curves(records,"bridge","bridge_ratio",directory,"B2_performance")
        _curves([r for r in records if r['dataset_parameters'].get('noise_ratio',0)>0],"bridge","noise_ratio",directory,"B3_noise")
        fig,axes = plt.subplots(1,2,figsize=(11,3.5))
        for row,a in zip(chosen,arrays):
            _,i,j,raw = point_edges(a)
            adjusted = raw/float(a["aggregation_scale"])
            if row["strategy"] == "density":
                adjusted *= a["rho"][i]*a["rho"][j]
            axes[0].scatter(raw,adjusted,s=5,alpha=.4,label=row["variant"])
            axes[1].scatter(a["rho"][i]*a["rho"][j],adjusted,s=5,alpha=.4,label=row["variant"])
        axes[0].set(xlabel="Raw direct SNN A",ylabel="Adjusted inter-sub-cluster C")
        axes[1].set(xlabel="Endpoint density product",ylabel="Adjusted inter-sub-cluster C")
        axes[0].legend(fontsize=7)
        _save(fig,directory,"B4_edge_weights","Only existing inter-sub-cluster edges; common aggregation scaling")
        fig,axes = plt.subplots(len(arrays),3,figsize=(11,7),squeeze=False)
        matrices = []
        for a,row in zip(arrays,chosen):
            A,i,j,raw = point_edges(a)
            C = A.toarray()/float(a["aggregation_scale"])
            same = a["sub_labels"][:,None] == a["sub_labels"][None,:]
            if row["strategy"] == "density":
                C *= a["rho"][:,None]*a["rho"][None,:]
            # Only original graph edges are materialized; internal support remains 1.
            C[same & (A.toarray()>0)] = 1
            matrices.append([A.toarray(),C,a["pbsim"]])
        maxima = [max(float(m[c].max(initial=0)) for m in matrices) for c in range(3)]
        for axisrow,mats,row in zip(axes,matrices,chosen):
            for ax,matrix,title,vmax in zip(axisrow,mats,("Direct SNN A","Adjusted graph C","PBSim = W (zero diagonal)"),maxima):
                plot = ax.imshow(matrix,vmin=0,vmax=vmax or 1,interpolation="nearest",aspect="auto")
                ax.set_title(row["variant"]+": "+title,fontsize=7)
                fig.colorbar(plot,ax=ax,shrink=.7)
        _save(fig,directory,"B5_affinities","Identical ordering; each matrix type has shared absolute color limits across variants")
        fig,axes = plt.subplots(1,len(arrays),figsize=(11,4))
        for ax,a,row in zip(np.atleast_1d(axes),arrays,chosen):
            _scatter(ax,a,title=row["variant"])
            q = len(a["modes"])
            graph = np.zeros((q,q))
            for weight,u,v in a["edges"]:
                graph[int(u),int(v)] = graph[int(v),int(u)] = weight
            forest = minimum_spanning_tree(-csr_matrix(graph)).tocoo()
            for u,v in zip(forest.row,forest.col):
                ends = a["modes"][[u,v]]
                ax.plot(a["X"][ends,0],a["X"][ends,1],color="black",alpha=.5,lw=.7)
        _save(fig,directory,"B6_spanning_forest","Representative maximum spanning forest on mode vertices; lines are contracted connections")
        _curves(records,"legitimate","bridge_ratio",directory,"B9_legitimate")
    fig,axes = plt.subplots(1,len(arrays)+1,figsize=(15,3.4))
    _scatter(axes[0],first,title="Ground truth")
    for ax,row,a in zip(axes[1:],chosen,arrays):
        _scatter(ax,a,"labels",title=f"{row['variant']}\n{row['status']}")
    _save(fig,directory,f"{prefix}7_clustering",f"Protocol-selected representative: seed={seed}, k={k}; failed runs have no final labels")
    # Per-run diagnostic metrics from flattened JSON are retained in the CSV.
    frame = pd.DataFrame([flatten(r.get("diagnostics",{})) | {"variant":r["variant"],"q":r.get("q"),"status":r["status"]} for r in records])
    fig,axes = plt.subplots(1,2,figsize=(12,3.5))
    variants = sorted({r["variant"] for r in records})
    axes[0].bar(np.arange(len(variants)),[np.mean([r["status"] == "completed" for r in records if r["variant"] == v]) for v in variants])
    axes[0].set(ylim=(0,1.05),ylabel="Completed / scheduled configurations")
    axes[0].set_xticks(np.arange(len(variants)),[v.removeprefix("TANGO-") for v in variants],rotation=25,ha="right")
    for v in variants:
        qvals = [r["q"] for r in records if r["variant"] == v and r.get("q") is not None]
        axes[1].scatter([v.removeprefix("TANGO-")]*len(qvals),qvals,s=8,alpha=.4)
    axes[1].axhline(records[0]["K"],ls="--",color="black",label="K")
    axes[1].set_ylabel("q (before aggregation)")
    axes[1].tick_params(axis="x",rotation=25)
    _save(fig,directory,f"{prefix}10_feasibility","Every attempted configuration contributes to feasibility; missing metrics are never imputed")
    # Additional diagnostic charts use actual numeric columns, never placeholders.
    terms = ("pairwise_recall","mode_selection") if study == "EXP05A" else ("false_merge","false_split")
    columns = [c for c in frame if any(term in c.lower() for term in terms) and pd.api.types.is_numeric_dtype(frame[c])][:6]
    if columns:
        fig,axes = plt.subplots(1,len(columns),figsize=(max(6,len(columns)*3),3.5),squeeze=False)
        for ax,column in zip(axes[0],columns):
            groups = [frame.loc[frame.variant == v,column].dropna().to_numpy() for v in variants]
            ax.boxplot(groups,tick_labels=[v.removeprefix("TANGO-") for v in variants])
            ax.set_title(column,fontsize=7)
            ax.tick_params(axis="x",rotation=45)
        _save(fig,directory,f"{prefix}8_errors","Point-pair diagnostics use evaluation mask; denominators documented in report")


def generate_artifacts(output,records,manifest):
    """Write EXP05 result tables, plots, and reports below ``output``.

    Aggregate configuration ``records`` by study. Use the ``manifest`` for
    protocol metadata and the bootstrap seed. Report feasibility separately
    from metrics for successful runs. Return None.
    """
    output = Path(output)
    for study in sorted({r["experiment"] for r in records}):
        rows = [r for r in records if r["experiment"] == study]
        destination = output / study
        summary = summarize_records(rows)
        statistics = paired_statistics(rows,bootstrap_seed=manifest["config"].get("bootstrap_seed",90210))
        write_csv(destination / "raw_results.csv",rows)
        write_csv(destination / "summary_results.csv",summary)
        write_csv(destination / "statistical_analysis.csv",statistics)
        write_csv(destination / "failed_runs.csv",[r for r in rows if r["status"] != "completed"])
        write_csv(destination / "mechanism_metrics.csv",[{"config_id":r["config_id"],"family":r["family"],
            "variant":r["variant"],"dataset_seed":r["dataset_seed"],"k":r["k"],"status":r["status"],
            **r.get("diagnostics",{})} for r in rows])
        generate_figures(output,study,rows)
        counts = Counter(r["status"] for r in rows)
        aggregate = []
        for variant in sorted({r["variant"] for r in rows}):
            group = [r for r in rows if r["variant"] == variant]
            valid = [r for r in group if r["status"] == "completed"]
            aggregate.append({"variant":variant,"scheduled":len(group),"valid":len(valid),
                "pending":sum(r["status"] in ("pending","running") for r in group),
                "success_rate":len(valid)/len(group),
                **{metric:np.mean([r[metric] for r in valid]) if valid else None for metric in ("ARI","NMI","ACC")}})
        docs_relative = Path(os.path.relpath(Path(__file__).resolve().parents[1] / "docs",destination)).as_posix()
        report = f"""# {study}: {manifest['scope']} results

This report is generated from real configuration checkpoints. Evidence status: **{manifest['evidence_status']}**.
Protocol: `{manifest['config'].get('protocol_version')}`; config SHA256 `{manifest['config_hash']}`.
Source/package fingerprint: `{manifest['implementation']['sha256']}`.

Status counts: `{dict(counts)}`. Summary below pools settings descriptively; inferential comparisons
are only within settings in `statistical_analysis.csv`. Valid-score means are conditional on feasibility.

{markdown_table(pd.DataFrame(aggregate))}

The separate `summary_results.csv` contains per-setting counts, SD, median and confidence intervals.
`raw_results.csv` preserves every scheduled run, including failed/pending runs. Undefined metrics
remain empty. `mechanism_metrics.csv` contains evaluation-only diagnostics. All figure panels
are generated from saved numerical artifacts; representatives use the first seed and smallest k,
with the largest contrast/nuisance ratio, independent of scores.

Methods and interpretation: [paper audit]({docs_relative}/exp05_paper_audit.md) and
[execution/protocol documentation]({docs_relative}/exp05_reproducibility.md).
ARI is primary, NMI and Hungarian ACC secondary; each dataset seed is an independent replicate.
Repeated algorithm seeds are averaged inside a dataset before paired inference. Holm-corrected
permutation p-values and paired bootstrap intervals are reported with effect sizes. Empty intervals
indicate insufficient pairs. Scores for q<K are not defined; no rescue changes k or K.

Scientific conclusions are evaluated against the complete setting-level tables, not this pooled
mean. Smoke results do not support hypothesis acceptance. See `docs/exp05_findings.md` for the
evidence-based RQ conclusions and limitations after final execution.
"""
        (destination / "report.md").write_text(report,encoding="utf-8")


def load_bundle(output,study="EXP05A", *, historical_source=None):
    """Load and validate the selected EXP05 ``study`` under ``output``.

    Use ``historical_source`` when reviewing a saved producer tree. Return
    a mapping with the manifest, records, summary and statistics tables, and
    a list of validation errors.
    """
    output = Path(output)
    bundle = {"manifest":{},"records":[],"summary":pd.DataFrame(),
              "statistics":pd.DataFrame(),"errors":[]}
    try:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        bundle["manifest"] = manifest
        if manifest.get("schema_version") != "EXP05-1":
            bundle["errors"].append("Unknown result schema")
        hashes = manifest.get("artifact_hashes",{})
        if not hashes:
            bundle["errors"].append("Missing artifact integrity manifest")
        if manifest["config_hash"] != stable_digest(manifest["config"]):
            bundle["errors"].append("Configuration hash mismatch")
        if historical_source is not None:
            from .provenance import review_run
            bundle["provenance"] = review_run(output, historical_source)
        elif manifest["implementation"]["sha256"] != implementation_version()["sha256"]:
            bundle["errors"].append("Current source/package fingerprint differs")
        elif manifest.get("provenance"):
            from .provenance import validate_layered
            validate_layered(manifest, "EXP05", manifest["config"])
        for relative,checksum in manifest.get("artifact_hashes",{}).items():
            path = artifact_path(output, relative)
            if not path.is_file() or digest_file(path) != checksum:
                bundle["errors"].append(f"Artifact missing/changed: {relative}")
        for identity in manifest["active_configuration_ids"]:
            relative = f"configurations/{identity}.json"
            if relative not in hashes:
                bundle["errors"].append(f"Unhashed configuration: {identity}")
            row = json.loads((output / relative).read_text(encoding="utf-8"))
            if row["experiment"] == study:
                bundle["records"].append(row)
                if row.get("status") in ("completed","insufficient_subclusters","failed"):
                    if not row.get("output_hashes"):
                        bundle["errors"].append(f"Missing raw checkpoint artifacts: {identity}")
                    for asset,checksum in row.get("output_hashes",{}).items():
                        if hashes.get(asset) != checksum:
                            bundle["errors"].append(f"Raw asset not covered by manifest: {asset}")
        if not bundle["records"]:
            bundle["errors"].append(f"No {study} configuration records in selected run")
        for filename in ("raw_results.csv","summary_results.csv","statistical_analysis.csv",
                         "mechanism_metrics.csv","failed_runs.csv","report.md"):
            if f"{study}/{filename}" not in hashes:
                bundle["errors"].append(f"Missing verified study artifact: {filename}")
        if not any(p.startswith(f"{study}/figures/") and p.endswith(".png") for p in hashes):
            bundle["errors"].append("No verified study figures")
        for key,filename in (("summary","summary_results.csv"),("statistics","statistical_analysis.csv")):
            path = output / study / filename
            if path.is_file():
                bundle[key] = pd.read_csv(path)
    except (OSError,ValueError,KeyError) as error:
        bundle["errors"].append(f"Artifacts unavailable: {error}")
    return bundle


def main():
    """Regenerate without executing clustering; update generated artifact hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    with run_directory_lock(output):
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["implementation"]["sha256"] != implementation_version()["sha256"]:
            raise ValueError("Historical source differs; artifact regeneration refused")
        records = [json.loads((output / "configurations" / f"{identity}.json").read_text(encoding="utf-8"))
                   for identity in manifest["active_configuration_ids"]]
        for relative,checksum in manifest.get("artifact_hashes",{}).items():
            if relative.startswith(("arrays/","configurations/")) and digest_file(output / relative) != checksum:
                raise ValueError(f"Raw checkpoint changed: {relative}")
        generate_artifacts(output,records,manifest)
        manifest["artifact_hashes"] = {p.relative_to(output).as_posix():digest_file(p)
            for p in output.rglob("*") if p.is_file() and "wandb" not in p.relative_to(output).parts
            and p.name not in ("manifest.json",".run.lock") and not p.name.endswith(".tmp")}
        save_json(output / "manifest.json",manifest)


if __name__ == "__main__":
    main()
