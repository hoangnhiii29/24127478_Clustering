"""Frozen pre-refactor scientific contract, independent of source-dependent IDs."""

import ast
import copy
import hashlib
import json
from pathlib import Path

from experiments import common, exp05_ablation, exp06_new_datasets
from src.experiment_store import implementation_version, stable_digest
from src.provenance import source_identity

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = Path(__file__).parent / "fixtures/tracking_identity_contract.json"
FUNCTIONS = {
    "src/experiment_store.py": ["stable_digest", "implementation_version", "valid_record", "validate_run"],
    "src/provenance.py": ["source_identity", "verify_source", "layered_identity", "validate_layered"],
    "experiments/common.py": ["_configuration", "_reported_parameters", "configurations", "paper_protocol",
                               "_save_predictions", "_reuse_predictions", "_cache_index", "_run_locked"],
    "experiments/exp05_ablation.py": ["configurations", "checkpoint_valid", "execute"],
    "experiments/exp06_new_datasets.py": ["computation_version", "build_plan", "fit_candidate", "_execute",
        "_verify", "_select_and_score", "_repeat_plan", "run_experiment"],
}


class PresentationOnly(ast.NodeTransformer):
    """Normalize only the explicitly reviewed tracking and cache-location edits."""
    def visit_Expr(self, node):
        if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute)
                and isinstance(node.value.func.value, ast.Name)
                and node.value.func.value.id == "tracker" and node.value.func.attr == "log"):
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        result = self.generic_visit(node)
        return result if result.body or result.orelse else None

    def visit_Call(self, node):
        if isinstance(node.func, ast.Name) and node.func.id == "WandbTracker":
            node.keywords = [k for k in node.keywords if k.arg not in {"scope", "stage"}]
        return self.generic_visit(node)


def function_contract(root):
    result = {}
    for relative, functions in FUNCTIONS.items():
        tree = ast.parse((Path(root) / relative).read_text(encoding="utf-8-sig"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name not in functions:
                continue
            node = copy.deepcopy(node)
            if node.name == "_run_locked":
                node = PresentationOnly().visit(node)
            if node.name == "_reuse_predictions":
                node.body = [n for n in node.body if not (isinstance(n, ast.Assign) and
                    any(ast.unparse(t) in {"producer", "record['reused_from']"} for t in n.targets))]
            if node.name == "_cache_index":
                node.body = [n for n in node.body if not (isinstance(n, ast.Assign) and
                    any(ast.unparse(t) == "cache_root" for t in n.targets))]
                for n in ast.walk(node):
                    if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "path":
                        n.iter = ast.Constant(value="reviewed cache location; matching/reuse guards unchanged")
            # Only the tracking destination default changes on EXP06's public
            # runner. Its entire body, including scientific/identity guards, is exact.
            if relative.endswith("exp06_new_datasets.py") and node.name == "run_experiment":
                defaults_start = len(node.args.args) - len(node.args.defaults)
                for i, arg in enumerate(node.args.args):
                    if arg.arg == "wandb_project":
                        node.args.defaults[i-defaults_start] = ast.Constant(value="tracking destination")
            # Python 3.12 adds an empty type_params field to these same functions.
            # Ignore that parser-schema addition across supported Colab Pythons.
            canonical = ast.dump(node).replace(", type_params=[]", "")
            result[relative + ":" + node.name] = hashlib.sha256(canonical.encode()).hexdigest()
        missing = set(functions) - {key.split(":")[1] for key in result if key.startswith(relative + ":")}
        if missing:
            raise AssertionError(f"Missing contract functions: {relative}: {missing}")
    return result


def specification_contract():
    result = {}
    for experiment in ("EXP01", "EXP02", "EXP03", "EXP04"):
        for scope in ("smoke", "full"):
            for stage in (("reported", "grid") if experiment == "EXP02" else ("reported",)):
                specs = list(common.configurations(experiment, scope, stage))
                result[f"{experiment}/{scope}/{stage}"] = {"count": len(specs), "sha256": stable_digest(specs)}
    for scope in ("smoke", "core", "extended"):
        config = json.loads((ROOT / f"configs/exp05_{scope}.json").read_text())
        for study in ("A", "B"):
            specs = list(exp05_ablation.configurations(config, study))
            result[f"EXP05{study}/{scope}"] = {"count": len(specs), "sha256": stable_digest(specs)}
    return result


def test_identity_formulas_resume_guards_and_scientific_runner_bodies_unchanged():
    assert function_contract(ROOT) == json.loads(CONTRACT.read_text())["functions"]


def test_frozen_scientific_inputs_and_core_source_bytes_unchanged():
    expected = json.loads(CONTRACT.read_text())
    for relative, checksum in expected["scientific_files"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == checksum, relative
    assert specification_contract() == expected["specifications"]


def test_same_revision_identity_is_deterministic_and_covers_tracking_source():
    version = implementation_version()
    assert version == implementation_version()
    assert "src/wandb_tracking.py" in version["sources"]
    assert version == source_identity(ROOT, version["numerical_packages"])
    source_changed = copy.deepcopy(version["sources"])
    source_changed["src/wandb_tracking.py"] = "different-source"
    assert stable_digest({"sources": source_changed, "packages": version["numerical_packages"]}) != version["sha256"]
    assert exp06_new_datasets.computation_version() == source_identity(ROOT, version["numerical_packages"], exp06=True)
