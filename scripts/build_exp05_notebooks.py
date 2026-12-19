"""Build independent Jupyter EXP05 review notebooks for Google Colab.

Only the presentation and execution platform change. Scientific descriptions,
frozen configurations and W&B tracking remain unchanged. Generation never runs
experiments or publishes artifacts.
"""

from pathlib import Path
import textwrap

import nbformat

from scripts.notebook_common import environment_cells
from scripts.notebook_control_cells import with_controls


ROOT = Path(__file__).resolve().parents[1]

STUDIES = {
    "A": {
        "filename": "05a_dependency_weighting.ipynb",
        "title": "EXP05A — Rank versus Similarity Dependency",
        "objective": """Test five dependency weighting strategies: `rank`, `similarity`, `uniform_matched`, `uniform`,
`similarity_scale_matched`, over the initial leader forest to test density bias, attenuation and
impact of rank. This is custom ablation: still keeping Typicality-aware Mode-seeking and
aggregation. Appendix C.6 of the paper excludes either mode-seeking (TANGO-a), excluding
typicality (TANGO-b), or excluding aggregation (TANGO-c); EXP05A does not match those
experiments. H1–H5 are hypotheses, not conclusions.""",
        "math": r"""Maintain direct SNN similarity $A$, density $\rho$, leader, rank and initial
edge set $E_B$. Just change the weight to $i\to j=leader(i)$:

        | Variant | Weight on the edge exists |
        |---|---|
        | TANGO-Rank | $\exp[-(rank(i)/R_{max})^2]$ — Equation (6) |
        | TANGO-Similarity | $A_{ij}/\max_{u\ne v}A_{uv}$ — custom |
        | TANGO-Uniform-Matched | $c=|E_B|^{-1}\sum_{(i,j)\in E_B}B^{rank}_{ij}$ — custom |
        | TANGO-Uniform | $1$ — extreme control |
        | TANGO-Similarity-Scale-Matched | Map $A_{i,leader(i)}$ linearly into observed Rank-weight min/max; tied edge similarities use mean Rank weight — custom sensitivity |

        Rank is the one-based position of the leader in all positive-similarity
        neighbors that are about to decrease by similarity, not just
        higher-density neighbors. $R_{max}$ uses the entire dataset. The tie
        uses the point index. Roots have no outgoing edge; when $E_B$ is empty,
        $B=0$, not divided by 0.

        Characterizing $T=\rho+B^\top T$ by density-ascending propagation; only
        breaking the edge when $T_i\ge T_j$. With Uniform,
        $T_j=T_i+\rho_j+\sum_{h\ne i}T_h>T_i$: no valid edge is broken and modes
        are initial roots. So $q<K$ is mathematical infeasibility, not a reason
        to adjust threshold/k/K. Appendix B assumes $B<1$, so do not move the
        tail conclusion to Uniform.

        Similarity weights have a different scale Rank; Uniform-Matched only match mean, not match full
        distribution or path products. Range-matched Similarity is declared in the Core as a sensitivity
        check; no strong conclusion about density bias has been made without the confounding scale test.""",
        "datasets": r"""The core study consisted of Gaussian density-contrast sweep and surrounding
structure inspired by Appendix C.7.2, not exact Figure 12. For Gaussian 2D with the
same number of samples, density ratio $r$ needs $\sigma_{low}=\sqrt
r\,\sigma_{high}$; sigma ratio is not density ratio. It's necessary to read the
frozen configuration to know exactly levels, n, seeds, k and K. Separation, overlap,
empirical density and TANGO estimated density are different masses. Covariance can
change overlap; not assign the entire ARI change to density. Extended data and
sensitivity are reported separately.

        The variants pair according to the seed dataset and seed algorithm; do
        not separate k by final labels. Ground truth is only used after
        clustering for evaluation/diagnostics. Downstream T, modes and
        sub-clusters are allowed to change naturally because that's a measurable
        effect.""",
        "mechanism": r"""RQ1: compare dependency weight–source-density association and cross-cluster
dependencies. RQ2: compare ARI/NMI/ACC by density contrast. RQ3: Relate Rank to
Uniform-Matched to control mean attenuation. RQ4: see $T_i-T_j$ (cut when margin
$\ge0$), relative margin, weight distributions, number of broken edges, modes,
sub-cluster purity and fragmentation. RQ5: see the cross-region dependencies that
remain in the surrounding case. Separate within/cross ground truth edges and
consider scale-matched sensitivity before causal interpretation.

        Uniform can fail because q<K; the table still keeps those failures. Not
        assigned ARI=0 to a run without final labels. A weighting strategy can be
        better than Rank; every negative result must be kept. The H1–H5 conclusion
        is filled only from actual data, with supported / partially supported /
        not supported / insufficient evidence.""",
        "limitations": """Limits: number of independent datasets/seeds, geometry and overlap confounding,
k and K predictions, normalization choice, mean matching uncontrolled full
weight distribution, estimated density other than theoretical density, and
failure-dependent success-only scores. Synthetic evidence does not prove
generality on real-world data.""",
    },
    "B": {
        "filename": "05b_density_weighting.ipynb",
        "title": "EXP05B — Density-weighted Path-based Similarity",
        "objective": """Check endpoint density weighting in aggregation through spurious bridges and
legitimate low-density connections. This is the custom ablation of the component
in Definition 5, other than TANGO-c of Appendix C.6: EXP05B still retains
aggregation. H6–H10 are hypotheses that can be rejected by the data; Density is
not better than NoDensity.""",
        "math": r"""Type upstream rank-based pipeline once, using the same $A$, $\rho$, leaders,
ranks, $B$, $T$, parents, modes and sub-cluster labels $g(i)$ for both arms. Just
change the inter-subcluster edge weight:

        $$C^{density}_{ij}=\begin{cases}1,&g(i)=g(j)\\
        A^{agg}_{ij}\rho_i\rho_j,&g(i)\ne g(j)\end{cases}$$
        $$C^{no-density}_{ij}=\begin{cases}1,&g(i)=g(j)\\
        A^{agg}_{ij},&g(i)\ne g(j).\end{cases}$$

        Don't replace the whole $C$ with $A$. Just hold the support graph from
        $A>0$ and filter the inter edges by $g(i)\ne g(j)$: the cross edge has
        the correct weight 1 is still valid. $A$ is **direct SNN similarity**,
        $C$ is adjusted edge similarity, $PBSim$ is **path-based similarity**,
        $W$ is affinity put into spectral.

        $$PBSim(r_s,r_t)=\max_{P:r_s\leadsto r_t}\min_{(i,j)\in P}C_{ij}.$$

        Descending Kruskal on the contracted graph calculates maximum
        bottleneck; strongest parallel edge enough to preserve connectivity.
        Disconnected pairs equal to 0; diagonal W equal to 0. No more artificial
        edges. When q<K, aggregation cannot split into sub-clusters: save
        failure, keep diagnostics, do not create final labels or fake metrics.""",
        "datasets": r"""The core study included spurious bridge-ratio sweep (control ratio 0) and
legitimate low-density connections. Bridge ratio is defined as
$n_{bridge}/n_{core}$. Core samples remain in the seed dataset when the bridge
ratio is changed. Bridge width/length, density, cluster separation and sample
count must be read in frozen configuration. Bridge less non-automatic points
means estimated low density: check rho by point roles.

        Spurious bridge/background points are included in the clustering graph
        but the evaluation mask is removed from the core ARI/NMI/ACC by
        protocol. Legitimate corridor points bear the actual cluster label from
        the time they are generated and are rated as valid members. Don't call
        an unlabeled bridge a separate cluster. Extended background noise and
        real-world validation are not included in core evidence.
        Dataset/algorithm seeds, preprocessing, k, K and spectral settings pair
        between the two arms.""",
        "mechanism": r"""RQ6/RQ10: see distributions of cross-edge weights and PBSim, within/cross
ground-truth sub-cluster pairs, bottleneck connectivity, matrix differences and
final affinity. RQ7: consider bridge-involved inter edges, pairwise false
merging and q<K/failure rates. RQ8 needs real background noise runs; if not
running, record insufficient evidence. RQ9: see legitimate low-density edges and
pairwise false splitting.

        Density weighting directly affects the endpoints of the inter edge, not
        multiplying the density of any intermediate points along the path. The
        bridge is located in a sub-cluster with internal connectivity units;
        uncorrected aggregation ground-truth clusters have clustered wrong
        upstream. A bridge may not be a bottleneck. Cross-edge attenuation is
        only a direct mechanism; the final partition also depends on global
        Normalized Cut. Distinguish between direct evidence, indirect evidence
        and correlation. NoDensity can be better; conslusions H6–H10 It's just
        based on the motod resuls.""",
        "limitations": """Limitations: upstream sub-cluster purity, mixed labels in sub-clusters,
trade-off noise robustness versus legitimate connectivity, synthetic bridge
geometry, finite independent seeds, k/K, evaluation mask and not yet broad
real-world evidence. It is not widespread that density weighting penalizes any
sparse path or always reduces false merging.""",
    },
}


COMMON_MARKDOWN = {3: '## 3. Shared normalization and verified baseline\n'
    '\n'
    'Definition 1 is the total contributions so raw $A$ can exceed 1; Definition 5\n'
    'Put the intra $C=1$ and call this maximum. Existing TANGO default holds raw\n'
    'contracted Algorithm 3/A.2 interpretation. EXP05 using **normalized\n'
    'experimental formulation**, clearly stated in the manifesto:\n'
    '\n'
    '$$s=\\max(1,\\max_{i\\ne j}A_{ij}),\\qquad A^{agg}=A/s.$$\n'
    '\n'
    'Raw A is upstream unchanged. Same for the arms, no ground truth.\n'
    'Cross C <= 1 and positive-A dependency tree connecting each sub-cluster should\n'
    'contraction is equivalent to literal mode-to-mode max-min. With a fixed partition,\n'
    '$PBSim_{norm}=PBSim_{raw}/s$; Normalized Cut unchanged under global positive\n'
    'scaling. Regression/literal point-graph tests test this condition.\n'
    'Default EXP01–EXP04 and previous artifacts remain. Let\'s see\n'
    '`docs/exp05_paper_audit.md` to read the audit paper and map the entire pipeline.',
 6: '## 6. Evaluation and failure accounting\n'
    '\n'
    'Primary metrics are ARI; secondary metrics are arithmetic-average NMI and ACC with Hungarian '
    'matching,\n'
    'It\'s the top evaluation mask. Metrics are in the raw [0,1] scale (ARI may be negative).\n'
    'All run/failure status is retained; q<K has no final labels and cannot be\n'
    'Instead of scoring 0. The conditional-success scores table must read the same completion\n'
    'rate and paired-complete count. Not using ground truth to cluster, normalize,\n'
    'set weights or select hyperparameters.',
 8: '## 8. Statistical analysis\n'
    '\n'
    'Compare paired differences over the same dataset instance and seed algorithm.\n'
    'The primary unit is an independent dataset seed, not a repeat algorithm.\n'
    'Use paired-complete runs, while reporting failures and paired missingness;\n'
    'Don\'t give up failure to claim superiority. Bootstrap confidence intervals and\n'
    'effect sizes only mean in sampled design, not universal proof\n'
    'ordering. Smoke sample is not used as final inferential evidence. I need to read\n'
    'exact resampling/pairing plan in frozen config/report.',
 9: '## 9. Figures from actual executions\n'
    '\n'
    'Figures below read from artifacts that tested integrity. Dataset overview,\n'
    'metric sweeps, weight/typicality distributions, dependency cuts, margins,\n'
    'limitation cases, bottleneck/affinity comparisons and failure rates are generated\n'
    'from raw diagnostic arrays. No copy of the paper figures, no use\n'
    'reference scores to fill the missing run. Figure title/scope distinguishing smoke,\n'
    'core and extended; the failed case is displayed by status. Did you figure it out?\n'
    'appearing is still pending; the list of figure types here is not certified\n'
    'That every figure was created.'}

def markdown_cell(text):
    """Render explanatory text as a genuine notebook Markdown cell."""
    lines = text.strip().splitlines()
    return nbformat.v4.new_markdown_cell(
        "\n".join([lines[0], *[line[8:] if line.startswith("        ") else line
                              for line in lines[1:]]]))


def code_cell(source):
    """Build executable Python cells with no reactive UI dependencies."""
    return nbformat.v4.new_code_cell(textwrap.dedent(source).strip())


def build(study, metadata):
    """Return one study notebook, preserving the frozen artifact protocol."""
    cells = [markdown_cell(f'# 1. {metadata["title"]}\n\n' + metadata["objective"])]
    cells.extend(environment_cells())
    cells.append(markdown_cell("""### Source identity for saved results

Artifact review uses the exact source recorded by the selected manifest. If the
current checkout has changed, a saved source snapshot is checked without importing its algorithm modules; all
source/config hashes and numerical package versions validate. The original
artifact loader still enforces its full source fingerprint. The selected source
root is printed below; result manifests and metrics are never rewritten.

Requested experiment execution uses the current checkout. Restart the kernel
before changing an already imported source revision."""))
    cells.append(code_cell("""
        from scripts.notebook_runtime import historical_source_for
        _requested_output = project_root / os.environ.get("TANGO_EXP05_OUTPUT", "results/exp05_custom_ablation/core")
        review_source_root = historical_source_for(project_root, _requested_output,
            execute=WORKFLOW_MODE in ("fresh", "resume") or os.environ.get("TANGO_EXP05_EXECUTE_SMOKE") == "1")
        print("Verified producer source candidate:", review_source_root)
        print("Current execution source:", project_root)
    """))
    cells.append(code_cell("""
        import subprocess
        import pandas as pd
        from IPython.display import Image, Markdown, display
        from src.ablation_artifacts import load_bundle
    """))
    cells.append(markdown_cell("## 2. Mathematical formulation\n\n" + metadata["math"]))
    cells.append(markdown_cell(COMMON_MARKDOWN[3]))
    cells.append(markdown_cell("## 4. Dataset and controlled protocol\n\n" + metadata["datasets"]))
    cells.append(markdown_cell(f"""## 5. Execute or load reproducible artifacts

Default Run All executes fresh smoke using the controls in Cell A.
Select <code>WORKFLOW="historical_review"</code> and a Core/Extended bundle in
Cell A to review saved results and check hashes/provenance. Missing or
invalid artifacts are shown as pending; the notebook never invents metrics.

Select <code>RUN_SCOPE="smoke"</code>, <code>"core"</code> or <code>"extended"</code>
and a new <code>RUN_LABEL</code> in Cell A to run study {study} in its own output
directory with automatic W&B tracking. Existing outputs are preserved.
Smoke is separate from final scientific
evidence. Seeds, hyperparameters and evaluation stay in frozen configuration.

The CLI remains unchanged; invoke it with the project interpreter on Colab or
locally. The optional smoke cell below uses the same reusable runner.
The manifest records source/config/dataset identity, status and artifact hashes.
Resume keeps the frozen config. Do not rescue failed runs by changing k/K.
The runner uses reusable independent TANGO components, without author code."""))
    cells.append(code_cell(f"""
        # Configuration selects scope only; scientific settings remain frozen.
        output_directory = project_root / os.environ.get(
            "TANGO_EXP05_OUTPUT", "results/exp05_custom_ablation/core")
        execution_requested = WORKFLOW_MODE in ("fresh", "resume") or os.environ.get("TANGO_EXP05_EXECUTE_SMOKE") == "1"
        study = "{study}"
        # For a full study, invoke the same runner with --mode core or --mode extended.
        # Use --mode resume to continue an existing frozen output scope.
    """))
    cells.append(code_cell("""
        if execution_requested:
            from src.experiment_store import implementation_version
            _source_suffix = implementation_version()["sha256"][:12]
            output_directory = Path(os.environ.get("TANGO_EXPERIMENT_OUTPUT", str(project_root / f"results/exp05_custom_ablation/notebook_{study.lower()}_{_source_suffix}_{__import__('time').time_ns()}")))
            _execution_mode = "resume" if WORKFLOW_MODE == "resume" else os.environ.get("TANGO_EXECUTION_SCOPE", "smoke")
            if _execution_mode == "resume" and not os.environ.get("TANGO_EXPERIMENT_OUTPUT"):
                raise ValueError("Resume requires explicit TANGO_EXPERIMENT_OUTPUT")
            _environment = os.environ.copy()
            _environment["PYTHONUTF8"] = "1"
            # Keep W&B artifact staging/cache/config inside the writable project,
            # matching docs/exp05_reproducibility.md. Explicit paths still win.
            _wandb_root = project_root / "results/exp05_custom_ablation/wandb_local"
            for _variable, _folder in (("WANDB_DATA_DIR", "data"),
                                       ("WANDB_CACHE_DIR", "cache"),
                                       ("WANDB_CONFIG_DIR", "config")):
                _target = Path(_environment.setdefault(_variable, str(_wandb_root / _folder)))
                _target.mkdir(parents=True, exist_ok=True)
            _execution = subprocess.run(
                [sys.executable, "-m", "experiments.exp05_ablation", "--study", study,
                 "--mode", _execution_mode, "--output", str(output_directory),
                 "--wandb", os.environ.get("TANGO_WANDB_MODE", "offline")] + wandb_cli_args(),
                cwd=project_root, env=_environment, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=600 if _execution_mode == "smoke" else None)
            if _execution.returncode:
                raise RuntimeError("Smoke runner failed: " + _execution.stdout[-3000:] + _execution.stderr[-3000:])
    """))
    cells.append(code_cell("""
        bundle = load_bundle(output_directory, study=f"EXP05{study}", historical_source=review_source_root if not execution_requested else None)
        print("Producer source identity:", bundle.get("manifest", {}).get("implementation", {}).get("sha256"))
        result_verified = bool(bundle.get("manifest")) and not bundle.get("errors")
        _manifest = bundle.get("manifest", {})
        _mode = _manifest.get("scope", _manifest.get("mode", _manifest.get("execution_mode", "PENDING")))
        _status = "VERIFIED artifact/source/config identity" if result_verified else "PENDING / INVALID - results withheld"
        display(Markdown(
            f"**{_status}**. Output: {output_directory}. "
            f"Mode: **{_mode}**; requested smoke: **{execution_requested}**. "
            f"Validation errors: {bundle.get('errors', [])}. "
            "A completed artifact set does not itself establish a hypothesis; inspect paired evidence and failures."))
    """))
    cells.append(markdown_cell(COMMON_MARKDOWN[6]))
    cells.append(code_cell("""
        raw_results = pd.DataFrame(bundle.get("records", [])) if result_verified else pd.DataFrame()
        display(raw_results if not raw_results.empty else Markdown(
            "**Pending:** no valid raw results are available for this study."))
    """))
    cells.append(code_cell("""
        _summary = pd.DataFrame(bundle.get("summary", [])) if result_verified else pd.DataFrame()
        display(Markdown("### Summary - all statuses retained"))
        display(_summary if not _summary.empty else Markdown("Summary pending."))
    """))
    cells.append(markdown_cell("## 7. Mechanism-level analysis and research questions\n\n" + metadata["mechanism"]))
    cells.append(code_cell("""
        _path = output_directory / f"EXP05{study}" / "mechanism_metrics.csv"
        _mechanism = pd.read_csv(_path) if result_verified and _path.is_file() else pd.DataFrame()
        display(_mechanism if not _mechanism.empty else Markdown("Mechanism diagnostics pending."))
    """))
    cells.append(markdown_cell(COMMON_MARKDOWN[8]))
    cells.append(code_cell("""
        _statistics = pd.DataFrame(bundle.get("statistics", [])) if result_verified else pd.DataFrame()
        display(_statistics if not _statistics.empty else Markdown("Statistical evidence pending."))
    """))
    cells.append(markdown_cell(COMMON_MARKDOWN[9]))
    cells.append(code_cell("""
        _figures = sorted((output_directory / f"EXP05{study}" / "figures").glob("*.png")) if result_verified else []
        if _figures:
            for _figure in _figures:
                display(Markdown(f"**{_figure.stem.replace('_', ' ')}**"))
                display(Image(filename=str(_figure)))
        else:
            display(Markdown("Verified figures pending."))
    """))
    cells.append(markdown_cell(
        "## 10. Discussion, limitations and evidence-based conclusion\n\n" + metadata["limitations"] + """

The report below is generated analysis from the exact verified artifact scope.
Hypothesis statuses must follow observed mechanisms and paired evidence.
Absent data mean insufficient evidence. Do not write conclusions before results
or interpret absence of significance as proof of equivalence."""))
    cells.append(code_cell("""
        _report = output_directory / f"EXP05{study}" / "report.md"
        display(Markdown(_report.read_text(encoding="utf-8"))
                if result_verified and _report.is_file()
                else Markdown("**Conclusion pending:** no verified report available."))
    """))
    cells.append(markdown_cell(f"""## 11. Reproduction, W&B and Google Colab

All experimental notebooks use **Jupyter Notebook (.ipynb) + Google Colab**
under the instructor-approved platform override. Open
<code>notebooks/{metadata["filename"]}</code>, run environment setup cells,
then choose **Runtime > Run all**. Keep reusable source modules,
experiments, configurations, references and selected artifacts with the
repository; the notebook imports modules and verifies provenance.

Locally open <code>python -m jupyterlab</code>; validate clean execution with
<code>python -m scripts.validate_exp05_notebooks</code>. Colab uses
<code>requirements-colab.txt</code> rather than the Windows freeze.
GPU is not required.

W&B uses Cell A's mode/project/entity. Auto reads Colab Secrets or the environment
and uses online tracking after authentication, falling back to offline when
unavailable. Never store credentials in the repository. Offline status does not
imply an online run or public W&B URL; retain its original run directories.
Local clean execution is not reported as hosted Colab execution.

Mathematical source: paper/TANGO.pdf, Sections 3-4, Definitions 1-5,
Equations (1)-(7), Algorithms 2-3, Appendices A/B/C.5/C.6/C.7.
Project constraints: clustering-paper.md with the platform override in
AGENTS.md. EXP05 remains an independently implemented custom experiment."""))
    notebook = nbformat.v4.new_notebook(cells=with_controls(cells, f"EXP05{study}"), metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "colab": {"name": metadata["filename"], "provenance": []},
        "tango": {"study": f"EXP05{study}", "platform": "Jupyter Notebook / Google Colab",
                  "default_execution": "fresh smoke with automatic W&B",
                  "legacy_source_sha256": {
                      "A": "653d6f9b560ed6dcc5273d599b00b628140dd27aa20e5481e42eb7f0e8b59061",
                      "B": "34850084884bb7c94d51446bc514302f95f32b06d9e5241d3c384907705ceda4",
                  }[study]},
    })
    for index, cell in enumerate(notebook.cells):
        cell.id = f"exp05{study.lower()}-{index:02d}"
    return notebook


def main():
    """Write both notebook sources deterministically without experiments."""
    for study, metadata in STUDIES.items():
        path = ROOT / "notebooks" / metadata["filename"]
        path.write_text(nbformat.writes(build(study, metadata)), encoding="utf-8", newline="\n")
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
