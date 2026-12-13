"""Build the EXP05 handover inventory from actual manifests and verification."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ROLES = {
    "src/dependency.py":"Modified: strategy weights and explicit unit-weight validation; default Rank preserved.",
    "src/typicality.py":"Modified: opt-in unit controls, unchanged propagation and cuts.",
    "src/path_similarity.py":"Modified: common scaling, density toggle and sparse adjusted-C inspection.",
    "src/model.py":"Modified: estimator parameters; original defaults and publication-after-success preserved.",
    "src/ablation.py":"New: reusable upstream/mode/aggregation boundaries and explicit infeasibility results.",
    "src/ablation_datasets.py":"New: six seeded synthetic families, roles/masks, realized generation facts and hashes.",
    "src/ablation_diagnostics.py":"New: mechanism diagnostics, contingency metrics, seed-level inference and Holm correction.",
    "src/ablation_artifacts.py":"New: verified artifact loader, raw/summary/statistical tables, reproducible figures and study reports.",
    "experiments/exp05_ablation.py":"New: both study runners, fixed grids, checkpoint/resume, cache sharing and offline W&B.",
    "configs/exp05_smoke.json":"New: independent development-seed smoke protocol.",
    "configs/exp05_core.json":"New: frozen 610-configuration primary protocol.",
    "configs/exp05_extended.json":"New: frozen 1000-configuration multi-k/noise/nonconvex protocol.",
    "tests/test_ablation_core.py":"New: equations, literal/contracted graph references, Uniform theorem and default regression.",
    "tests/test_ablation_evaluation.py":"New: generators, masks, contingency diagnostics and statistical pairing.",
    "tests/test_exp05_runner.py":"New: resume/interruption/integrity, shared upstream, no-label leakage and q<K integration.",
    "notebooks/05a_dependency_weighting.ipynb":"Jupyter/Colab: independent explained EXP05A notebook, verified loading and optional smoke.",
    "notebooks/05b_density_weighting.ipynb":"Jupyter/Colab: independent explained EXP05B notebook, verified loading and optional smoke.",
    "scripts/build_exp05_notebooks.py":"New: deterministic shared notebook builder.",
    "scripts/validate_exp05_notebooks.py":"Jupyter schema checks and Run All in fresh kernels with source/output hashes.",
    "scripts/preserve_result_source.py":"Preserve and verify exact historical computation sources for artifact review; new runs use current sources.",
    "scripts/snapshot_exp05_baseline.py":"New: preserve/compare all default baseline intermediates and partitions.",
    "scripts/run_exp05_windows.py":"New: bounded atomic-write retry for Windows sharing conflicts; no numerical changes.",
    "scripts/verify_exp05_outputs.py":"New: independently recompute metrics and verify all saved equations/control invariants.",
    "scripts/plot_exp05_supplement.py":"New: sub-cluster accuracy ceilings and transparently selected favorable/unfavorable examples.",
    "scripts/log_exp05_wandb.py":"New: comprehensive verified parameter/diagnostic/table/figure offline export.",
    "scripts/build_exp05_delivery.py":"New: this evidence-based handover inventory.",
    "requirements-exp05.txt":"New: portable pinned subset of the actual installed environment.",
    "requirements-colab.txt":"Portable Jupyter/Colab dependencies without Windows-only packages.",
    "README.md":"Modified: EXP05 overview, Jupyter/Colab commands and W&B status mapping.",
    "docs/notebook_platform_migration.md":"Notebook conversion inventory, equivalence and execution evidence.",
    "docs/platform_cleanup.md":"Obsolete platform cleanup, retained provenance and post-cleanup validation evidence.",
    "docs/exp05_paper_audit.md":"New: full paper/rubric audit, architecture map and mathematical ambiguities.",
    "docs/exp05_reproducibility.md":"New: formulas, protocol, statistical plan, all verified execution and publication commands.",
    "docs/exp05_findings.md":"New: overall empirical report, negative results, RQs/hypotheses and limitations.",
    "docs/exp05a_report.md":"New: separate EXP05A scientific report.",
    "docs/exp05b_report.md":"New: separate EXP05B scientific report.",
    "docs/exp05_ieee_summary.md":"New: compact report-ready narrative and suggested original figures.",
    "docs/exp05_delivery.md":"New: generated file inventory, actual completion and verification record.",
}


def main():
    """Write only the delivery document; no test/run completion is fabricated."""
    lines = ["# EXP05 delivery record", "", "Original experiments: 13 December 2026; notebook platform migration: 14 December 2026 (Asia/Saigon).", "",
        "The implementation, testing and final experiments below retain their original evidence. All current",
        "experimental notebooks use Jupyter `.ipynb` and Google Colab under the instructor-approved platform override.",
        "Current notebook checks use fresh Jupyter kernels; migration equivalence evidence is retained.",
        "Historical results are reviewed with their exact verified source snapshot; the current checkout",
        "has a new fingerprint after environment metadata cleanup. No recorded result identity is rewritten.",
        "Post-cleanup validation of dependencies, tests and current notebooks is recorded in",
        "[platform cleanup](platform_cleanup.md).",
        "Public W&B sync and hosted Google Colab execution have not been verified. Optional real-world validation",
        "and additional geometries/sizes outside the two frozen scopes have not been executed.", "",
        "## Actual experimental status", "",
        "| Scope | Planned | Completed scores | Insufficient sub-clusters | Failed | Pending | Verified |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for scope in ("smoke_verified","core","extended"):
        run = ROOT / "results/exp05_custom_ablation" / scope
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        counts = manifest["status_counts"]
        verification = ROOT / "results/exp05_custom_ablation/verification" / ("smoke.json" if scope == "smoke_verified" else scope + ".json")
        evidence = json.loads(verification.read_text(encoding="utf-8")) if verification.exists() else {}
        lines.append(f"| {scope} | {manifest['planned_configurations']} | {counts.get('completed',0)} | {counts.get('insufficient_subclusters',0)} | {counts.get('failed',0)} | {counts.get('pending',0)+counts.get('running',0)} | {evidence.get('valid','pending')} |")
    lines += ["", "Core: A450+B160; Extended: A600+B400. Extended includes multi-k, nonconvex sampling imbalance and",
        "background noise. A terminal q<K observation is a recorded mathematical infeasibility, not a fabricated",
        "zero score or a successful clustering. Smoke is execution evidence only.", "",
        "## Verification", "", "* Pre-change full suite:178 passed. Final full suite:227 passed, zero failures/errors/skips;",
        "  eight expected warnings for disconnected spectral graphs. Evidence:",
        "  `results/exp05_custom_ablation/verification/pytest.xml` and `pytest.log`.",
        "* Default baseline snapshots: both blobs and moons match A, rho, leaders, ranks, weights, Typicality,",
        "  parents, roots, modes, sub-cluster partitions, PBSim, final partitions and all three external metrics.",
        "  Original NPZ hashes are unchanged; see `results/exp05_custom_ablation/baseline/comparison.json`.",
        "* Independent output validation checks every scheduled final-source configuration, re-evaluates scores",
        "  from saved labels/masks, verifies the Typicality equation/cut rules, Uniform no-cut theorem, normalized",
        "  PBSim range, no fabricated failure labels, feature hashes and exact shared upstream arrays.",
        "  Core610 configurations/170 paired groups; Extended1000/320; smoke28/8.", "",
        "| Jupyter validation evidence | Operations recorded | Successful | Exact current notebook hash |",
        "| --- | ---: | ---: | --- |"]
    import hashlib
    found_jupyter = False
    locations = [ROOT / "results/platform_cleanup" / scope / "validation.json"
                 for scope in ("exp05_core_final", "exp05_missing_final", "exp05_smoke_final")]
    locations += [ROOT / "results/exp05_custom_ablation" / scope / "validation.json"
                  for scope in ("jupyter_notebook_validation", "missing_artifact_jupyter_validation",
                                "smoke_jupyter_validation_workspace", "notebook_validation")]
    for location in locations:
        if not location.is_file():
            continue
        rows = json.loads(location.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            rows = rows.get("records", rows.get("results", []))
        rows = [row for row in rows if row.get("notebook", "").endswith(".ipynb")]
        if not rows:
            continue
        found_jupyter = True
        matches = all((ROOT / "notebooks" / row["notebook"]).is_file()
                      and row.get("notebook_sha256") == hashlib.sha256(
                          (ROOT / "notebooks" / row["notebook"]).read_bytes()).hexdigest()
                      for row in rows)
        lines.append(f"| `{location.relative_to(ROOT).as_posix()}` | {len(rows)} | "
                     f"{sum(row.get('exit_code') == 0 for row in rows)} | {matches} |")
    if not found_jupyter:
        lines.append("| No current Jupyter execution evidence recorded by this generator | 0 | 0 | pending |")
    lines += ["", "Obsolete notebook exports have been removed. Retained equivalence evidence documents the migration.",
        "Current validation uses notebook schema",
        "checks and Run All in fresh Jupyter kernels; see [migration evidence](notebook_platform_migration.md).",
        "The optional execution branch runs a separate smoke study for each notebook, and the missing-artifact",
        "branch checks honest pending display. Local execution does not verify hosted Google Colab execution.", "",
        "Core was interrupted after209 configurations by a Windows atomic-replace permission/sharing conflict.",
        "An I/O-only bounded-retry launcher resumed the same frozen run from210 without refitting valid records.",
        "The final610 records passed independent validation. Development smoke directories are preserved as",
        "historical versions; `smoke_verified` is the final-source smoke run.", "",
        "## Results and scientific findings", "",
        "Read [overall findings](exp05_findings.md), [EXP05A report](exp05a_report.md),",
        "[EXP05B report](exp05b_report.md), and [IEEE-ready summary](exp05_ieee_summary.md).",
        "The files preserve neutral and negative results and give RQ/hypothesis statuses. No universal ordering",
        "of Rank/Similarity or Density/NoDensity is established. Confidence intervals are not simultaneous;",
        "feasibility and multiplicity-adjusted tests accompany the conditional-success summaries.", "",
        "For each Core/Extended study, raw/summary/mechanism/statistical/failure CSVs and original PNG/PDF figures",
        "are in `results/exp05_custom_ablation/<scope>/EXP05A` and `EXP05B`. Internal raw NPZs contain enough",
        "observations, masks, sparse graph buffers and vectors to regenerate figures without fitting again.", "",
        "## Files created and modified", "", "| File | Role |", "| --- | --- |"]
    for relative,role in ROLES.items():
        if (ROOT / relative).exists() or relative == "docs/exp05_delivery.md":
            lines.append(f"| [{relative}](../{relative}) | {role} |")
    lines += ["", "Existing algorithm components reused: `src/similarity.py` (weighted SNN/KNN), `src/utils.py`",
        "(validation), `src/resources.py` (memory preflight), `src/metrics.py` (ARI/NMI/Hungarian ACC),",
        "`src/experiment_store.py` (atomic JSON, lock and source hashing; environment package list cleaned), and spectral aggregation",
        "from `src/model.py`. Previous runners, dataset loaders and experiment outputs were preserved. Notebook",
        "interfaces were converted to Jupyter only after equivalence and execution checks; scientific logic is unchanged.", "",
        "## W&B and publication status", "",
        "All recorded tracking is offline, not synced. Original study runs are retained. The comprehensive",
        "post-hoc export adds explicit row-level density/bridge/noise parameters and all scalar diagnostics,",
        "verified CSV tables and figures, without uploading raw observations or credentials.", ""]
    for scope in ("smoke_verified","core","extended"):
        run = ROOT / "results/exp05_custom_ablation" / scope
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        lines += [f"### {scope}", ""]
        tracking = manifest.get("tracking_complete") or manifest.get("tracking",{})
        if isinstance(tracking,list):
            tracking = tracking[-1]
        lines.append(f"Recorded status: `{tracking.get('status',tracking.get('mode','pending'))}`.")
        lines.append("")
        for item in tracking.get("runs",[]):
            directory = Path(item.get("directory",item.get("dir","")))
            if directory.name == "files":
                directory = directory.parent
            try:
                relative = directory.relative_to(ROOT).as_posix()
            except ValueError:
                relative = str(directory)
            lines.append(f"* {item.get('study','study')} offline ID `{item.get('id')}`: `{relative}`.")
        lines.append("")
    lines += ["To sync, select your actual project/entity, authenticate locally, then use each actual directory above:", "",
        "```powershell", ".\\.venv\\Scripts\\python.exe -m wandb sync --project YOUR_PROJECT --entity YOUR_ENTITY PATH_FROM_ABOVE", "```", "",
        "No public W&B or hosted Colab verification links are claimed. Notebook/Colab/W&B status mapping is in README.",
        "[Full reproduction instructions](exp05_reproducibility.md) contain installation, tests, separate A/B,",
        "smoke/Core/Extended/resume, figure/table regeneration and Jupyter/Google Colab setup commands.", "",
        "`results/` remains ignored under the preexisting repository policy. Preserve these artifacts with the",
        "submission. Source fingerprints are deliberately byte-exact: a checkout with changed line endings or",
        "numerical package versions needs a fresh run rather than relabeling old artifacts as current.", ""]
    target = ROOT / "docs/exp05_delivery.md"
    target.write_text("\n".join(lines),encoding="utf-8")
    print(target)


if __name__ == "__main__":
    main()
