"""Audit existing W&B runs without executing or importing scientific code.

Default: a read-only dry run. Remote writes require a sealed mapping, an explicit
approval digest and --allow-mutations. The strict default changes display names
only. Separately approved --option-f permits two exact description outcomes.
"""

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from copy import deepcopy
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import errno
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import random
import socket
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import urlparse
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
ENTITY = "nhnhi2436-faculty-of-it-university-of-science-vnuhcm"
PROJECT = "tango_reproduction"
TARGET = f"{ENTITY}/{PROJECT}"
TERMINAL = {"finished", "failed", "crashed", "killed", "preempted"}
ACTIVE = {"running", "pending", "queued", "preempting"}
SCOPES = {"smoke", "full", "core", "extended"}
EXPERIMENTS = {"DEBUG", "EXP01", "EXP02", "EXP03", "EXP04", "EXP05A", "EXP05B", "EXP06"}
FIELDS = ["run_id", "run_url", "old_name", "proposed_name", "experiment", "scope",
          "benchmark_stage", "dataset", "method", "parameters", "seed", "run_state",
          "tracking_unit", "metadata_evidence", "confidence", "action", "reason",
          "proposed_tags", "snapshot_sha256", "workflow", "scientific_status", "source_revision",
          "display_name_resolution", "scope_provenance_status", "scope_dependent_selection"]
SENSITIVE = re.compile(r"api.?key|secret|password|credential|authorization|access.?token", re.I)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=True, allow_nan=True).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    """Exclude secret-bearing fields; never serialize credentials or exceptions."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items() if not SENSITIVE.search(str(k))}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"(?i)(?:bearer\s+|(?:api[_-]?key|token)=)[^\s&]+", "[REDACTED]", value)
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=True)
        stream.write("\n")


def write_csv(path, rows, fields=FIELDS):
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, sort_keys=True, ensure_ascii=False)
                             if isinstance(v, (dict, list)) else v for k, v in row.items()})


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def source_inventory():
    """Bind uncommitted as well as committed scientific/setup source bytes."""
    paths = [p for name in ("src", "experiments", "configs", "references", "notebooks", "scripts")
             for p in (ROOT / name).rglob("*")
             if p.is_file() and p.suffix in {".py", ".json", ".csv", ".ipynb"}]
    paths += [ROOT / "requirements.txt", ROOT / "requirements-colab.txt", ROOT / "AGENTS.md"]
    return {p.relative_to(ROOT).as_posix(): file_digest(p) for p in sorted(paths)}


def retry(call, attempts=4, sleep=time.sleep):
    """Retry reads and transient transport/rate errors with bounded backoff."""
    for attempt in range(attempts):
        try:
            return call()
        except Exception as error:
            code = getattr(getattr(error, "response", None), "status_code", None)
            if (code in {401, 403, 404} or type(error).__name__ in {
                    "AuthenticationError", "UnauthorizedError", "PermissionError", "ForbiddenError", "UsageError"}
                    or attempt == attempts - 1):
                raise
            if code is not None and code != 429 and code < 500:
                raise
            print(f"API read retry {attempt + 1}/{attempts - 1}: {type(error).__name__}", flush=True)
            sleep(min(2 ** attempt, 16))


def validate_identity(entity, project):
    if (entity, project) != (ENTITY, PROJECT):
        raise ValueError("Refusing a project other than the explicitly authorized target")


@dataclass(frozen=True)
class SDKInitRetry:
    attempts: int = 5
    initial_backoff: float = 5
    multiplier: float = 2
    max_backoff: float = 60
    total_budget: float = 300
    request_timeout: int = 15

    def validate(self):
        values = asdict(self)
        if (not isinstance(self.attempts, int) or not 1 <= self.attempts <= 10
                or any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0
                       for v in values.values())
                or not 1 <= self.multiplier <= 4 or self.initial_backoff > self.max_backoff
                or self.max_backoff > 300 or self.total_budget > 1800
                or not isinstance(self.request_timeout, int) or self.request_timeout > 120):
            raise ValueError("Invalid bounded SDK initialization retry settings")
        return self


def sdk_init_settings(args=None):
    return SDKInitRetry(**{name: getattr(args, "sdk_init_" + name, default)
                          for name, default in asdict(SDKInitRetry()).items()}).validate()


def initialization_failure(error):
    """Classify causes without exporting exception text, bodies or credentials.

    A confirmed denial anywhere in the chain wins over transient indicators.
    SDK service errors may suppress display of their TimeoutError context; it
    is still inspected. An AuthenticationError alone remains ambiguous/fatal.
    """
    chain, seen = [], set()
    while error is not None and id(error) not in seen and len(chain) < 16:
        seen.add(id(error))
        chain.append(error)
        error = error.__cause__ or error.__context__
    statuses, transient, rejected, retry_after = [], False, False, 0.0
    kinds = []
    for item in chain:
        kind = type(item).__name__
        kinds.append(kind if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,79}", kind) else "Exception")
        response = getattr(item, "response", None)
        status = getattr(response, "status_code", None) or getattr(response, "http_status", None)
        if isinstance(status, int) and 100 <= status <= 599:
            statuses.append(status)
        try:
            message = str(item).lower()  # Never serialized, including in logs.
        except Exception:
            message = ""
        rejected |= (status in {401, 403, 404} or isinstance(item, PermissionError)
                     or kind in {"UnauthorizedError", "ForbiddenError", "UsageError"}
                     or any(s in message for s in ("invalid api key", "invalid credentials", "incorrect api key",
                         "credentials rejected", "permission denied", "unauthorized", "forbidden")))
        transient |= (isinstance(item, (TimeoutError, ConnectionError))
                      or kind in {"ReadTimeout", "ConnectTimeout", "ConnectionError", "Timeout", "ServiceStartTimeoutError"}
                      or status in {429, 500, 502, 503, 504}
                      or getattr(item, "errno", None) in {errno.ETIMEDOUT, errno.ECONNRESET, errno.ECONNREFUSED,
                          errno.ECONNABORTED, errno.EHOSTUNREACH, errno.ENETUNREACH, socket.EAI_AGAIN,
                          10054, 10060, 10061, 11002})
        if kind in {"AuthenticationError", "WandbApiFailedError", "CommError", "ServiceStartError"}:
            transient |= any(s in message for s in (
                "service process is busy", "service process is not running", "context deadline exceeded",
                "context canceled", "context cancelled", "operation was canceled", "operation was cancelled",
                "temporarily unavailable", "connection reset", "connection refused", "timed out"))
        headers = getattr(response, "headers", None)
        value = headers.get("Retry-After") if headers is not None else None
        if value is not None:
            try:
                seconds = float(value)
            except (ValueError, TypeError):
                try:
                    seconds = (parsedate_to_datetime(str(value)) - datetime.now(timezone.utc)).total_seconds()
                except (ValueError, TypeError, OverflowError):
                    seconds = 0
            if math.isfinite(seconds):
                retry_after = max(retry_after, seconds)
    # Other authoritative 4xx errors are not transient initialization failures.
    rejected |= any(400 <= s < 500 and s not in {408, 429} for s in statuses)
    transient |= 408 in statuses
    return {"cause_types": kinds, "http_statuses": statuses,
            "retryable": bool(transient and not rejected),
            "classification": "rejected" if rejected else "transient" if transient else "unknown",
            "retry_after_seconds": retry_after}


def initialize_public_api(factory, cleanup, settings=None, *, sleep=time.sleep, clock=time.monotonic,
                          jitter=None, log=None):
    """Only API construction is retried; no run updates enter this wrapper.

    Budget includes attempts, cleanup and sleeps. Requests receive the remaining
    budget as a timeout. Supported synchronous SDK startup/teardown is allowed
    to return safely; no abandoned timeout threads or killed service processes.
    """
    settings = (settings or SDKInitRetry()).validate()
    jitter = jitter or random.SystemRandom().random
    log = log or (lambda event: print(json.dumps({"at": now(), "event": "sdk_initialization", **event}), flush=True))
    started = clock()
    for attempt in range(1, settings.attempts + 1):
        remaining = settings.total_budget - (clock() - started)
        if remaining < 1:
            log({"status": "budget_exhausted", "attempt": attempt})
            raise TimeoutError("SDK initialization retry budget exhausted")
        try:
            api = factory(timeout=min(settings.request_timeout, int(remaining)))
            if clock() - started >= settings.total_budget:
                raise TimeoutError("SDK initialization completed outside retry budget")
        except BaseException as error:
            details = initialization_failure(error)
            # Public teardown releases this isolated maintenance process's SDK
            # resources even for permanent rejection or final retry exhaustion.
            try:
                log({"status": "failed", "attempt": attempt, **details})
            finally:
                try:
                    cleanup()
                except BaseException as cleanup_error:
                    log({"status": "cleanup_failed", "attempt": attempt,
                         "cause_types": initialization_failure(cleanup_error)["cause_types"]})
                    raise RuntimeError("Failed SDK initialization cleanup; no retry is safe") from None
            remaining = settings.total_budget - (clock() - started)
            if not isinstance(error, Exception) or not details["retryable"] or attempt == settings.attempts or remaining <= 0:
                log({"status": "halted", "attempt": attempt, "budget_exhausted": remaining <= 0})
                raise
            ceiling = min(settings.max_backoff, settings.initial_backoff * settings.multiplier ** (attempt - 1))
            delay = max(ceiling * (0.5 + 0.5 * min(1, max(0, jitter()))), details["retry_after_seconds"])
            if delay > settings.max_backoff or delay + 1 >= remaining:
                log({"status": "retry_wait_exceeds_budget", "attempt": attempt})
                raise
            log({"status": "retry_wait", "attempt": attempt, "seconds": delay})
            sleep(delay)
        else:
            try:
                log({"status": "ready", "attempt": attempt, "elapsed_seconds": round(clock() - started, 3)})
            except BaseException:
                cleanup()
                raise
            return api


def connect(entity, project, *, init_settings=None, init_log=None):
    validate_identity(entity, project)
    os.environ["WANDB_SILENT"] = "true"
    import wandb
    # Use SDK's existing environment/netrc authentication; never request or write a key.
    if getattr(wandb, "run", None) is not None:
        raise RuntimeError("Maintenance requires an isolated process without an active W&B run")
    api = initialize_public_api(wandb.Api, wandb.teardown, init_settings, log=init_log)
    if not retry(lambda: api.viewer):
        raise RuntimeError("Existing W&B authentication could not be verified")
    remote = retry(lambda: api.project(project, entity=entity))
    if remote.name != project or remote.entity != entity:
        raise ValueError("Remote project identity mismatch")
    return api


def snapshot(run):
    config, summary = dict(run.config or {}), dict(run.summary_metrics or {})
    result = {"run_id": run.id, "run_url": run.url, "name": run.name,
              "state": run.state, "entity": run.entity, "project": run.project,
              "group": run.group, "job_type": run.job_type, "tags": list(run.tags or []),
              "notes": run.notes, "description": run.description,
              "created_at": run.created_at, "config": clean(config), "summary": clean(summary),
              "config_sha256": digest(config), "summary_sha256": digest(summary)}
    validate_identity(result["entity"], result["project"])
    result["snapshot_sha256"] = digest(result)
    return result


def inventory(api):
    """Consume the complete SDK paginator; report failures instead of partial success."""
    api.flush()
    runs = api.runs(TARGET, per_page=100, order="+created_at", lazy=False)
    expected = retry(lambda: len(runs))
    records = []
    for run in runs:
        records.append(snapshot(run))
        if len(records) % 100 == 0:
            print(f"Read {len(records)}/{expected} runs", flush=True)
    if len(records) != expected or len({r["run_id"] for r in records}) != expected:
        raise RuntimeError("Incomplete or concurrently changed run inventory; repeat the read-only audit")
    return records


def token(value):
    return re.sub(r"[^A-Za-z0-9.+-]+", "-", str(value)).strip("-")


def choose(values, label):
    present = [v for v in values if v is not None and v != ""]
    if len({json.dumps(v, sort_keys=True) for v in present}) > 1:
        raise ValueError(f"Conflicting {label} evidence")
    return present[0] if present else ""


def _propose(record, evidence=None):
    """Use config/group and independently joined receipts, never the old run name."""
    config = record["config"]
    evidence = evidence or {}
    row = {k: "" for k in FIELDS}
    row.update(run_id=record["run_id"], run_url=record["run_url"], old_name=record["name"],
               proposed_name=record["name"], run_state=record["state"],
               snapshot_sha256=record["snapshot_sha256"], action="unresolved", confidence="none")
    row["scientific_status"] = record.get("summary", {}).get("execution_status", "aggregate-or-diagnostic")
    row["source_revision"] = config.get("environment", config.get("numerical_environment", {})).get("git_commit", "")
    if not row["source_revision"]:
        commits = {source.get("git_commit") for source in evidence.get("sources", []) if source.get("git_commit")}
        if len(commits) == 1:
            row["source_revision"] = commits.pop()
    row["workflow"] = config.get("workflow", evidence.get("workflow", "unverified"))
    try:
        if evidence and evidence.get("config_sha256") != record["config_sha256"]:
            raise ValueError("Local evidence is not bound to this remote scientific config")
        exp = choose([config.get("experiment"), config.get("experiment_id"), config.get("study"),
                      record.get("group") if record.get("group") in EXPERIMENTS else None,
                      evidence.get("experiment")], "experiment")
        row["experiment"] = exp
        if exp not in EXPERIMENTS:
            row.update(action="out_of_scope" if exp else "unresolved", reason="Unknown experiment identity")
            return row
        scope = choose([config.get("scope"), config.get("run_scope"), config.get("execution_mode"),
                        config.get("mode") if config.get("mode") in SCOPES else None,
                        config.get("protocol", {}).get("scope"), evidence.get("scope")], "scope")
        stage = choose([config.get("benchmark_stage"), config.get("stage") if exp == "EXP02" else None,
                        evidence.get("stage") if exp == "EXP02" else None], "benchmark stage")
        row.update(scope=scope, benchmark_stage=stage,
                   metadata_evidence={"remote_config_keys": sorted(config), "group": record.get("group"),
                                      "local": evidence.get("sources", [])})
        if scope not in SCOPES or (exp == "EXP02" and stage not in {"reported", "grid"}):
            row["reason"] = "Scope or EXP02 stage has no unambiguous metadata evidence"
            return row
        allowed = {"smoke"} if exp == "DEBUG" else ({"smoke", "core", "extended"} if exp.startswith("EXP05") else {"smoke", "full"})
        if scope not in allowed:
            raise ValueError("Scope is inconsistent with the audited experiment family")
        if exp in {"EXP05A", "EXP05B"}:
            unit = "study"
            parts = [exp, scope, "DependencyWeight" if exp == "EXP05A" else "DensityWeight", "study"]
        elif exp == "EXP06":
            unit, parts = "batch", [exp, scope, "batch", record["run_id"]]
        elif "dataset" not in config and config.get("manifest_sha256"):
            unit, parts = "manifest", [exp, scope, *([stage] if exp == "EXP02" else []), "manifest"]
        else:
            unit = "debug" if exp == "DEBUG" else "configuration"
            dataset, method = config.get("dataset"), config.get("algorithm")
            if exp == "DEBUG":
                method = "TANGO" if config.get("source_identity") else method
            if not dataset or not method:
                row["reason"] = "Missing dataset or algorithm for a configuration run"
                return row
            variant = config.get("variant")
            method_name = variant if variant and variant not in {"full", "original", "default"} else method
            display_method = {"Quick Shift": "QuickShift", "TANGO (typicality)": "TANGO-Typicality"}.get(method_name, token(method_name))
            parts = [exp, scope, *([stage] if exp == "EXP02" else []), token(dataset), display_method]
            parameters = config.get("parameters") or {}
            row.update(dataset=dataset, method=method_name, parameters=parameters, seed=config.get("seed", ""))
            name_parameters = {k: v for k, v in parameters.items() if k in {"k", "n_clusters", "n_samples", "noise"}} if exp == "DEBUG" else parameters
            for key in sorted(name_parameters):
                value = parameters[key]
                if isinstance(value, (str, int, float)) and value is not None:
                    display_key = {"n_clusters": "K", "n_samples": "n"}.get(key, token(key)) if exp == "DEBUG" else token(key)
                    parts.append(display_key + token(value))
            if config.get("seed") is not None:
                parts.append("seed" + token(config["seed"]))
        row.update(tracking_unit=unit, proposed_name="_".join(parts), confidence="high", action="rename",
                   reason="Verified metadata; display name only")
        tags = [exp.lower(), scope] + ([stage] if exp == "EXP02" else [])
        if exp.startswith("EXP05"):
            tags.append("ablation")
        if evidence.get("colab_verified"):
            tags.append("colab")
        row["proposed_tags"] = sorted(set(record.get("tags", [])) | set(tags))
        if len(row["proposed_name"]) > 150:
            row["proposed_name"] = "_".join(parts[:5])[:115] + "_id" + record["run_id"]
        if row["proposed_name"] == record["name"]:
            row.update(action="unchanged", reason="Already has the deterministic display name")
    except (ValueError, TypeError, AttributeError) as error:
        row.update(action="unresolved", reason=str(error))
    if record["state"] not in TERMINAL:
        row.update(action="skip", reason="Active or unverified run state; no remote mutation")
    return row


def propose(record, evidence=None, allow_unknown_scope=False):
    row = _propose(record, evidence)
    evidence = evidence or {}
    conflict = bool(evidence.get("scope_recovery_conflicts")) or "Conflicting scope" in row["reason"]
    row.update(display_name_resolution="verified_scope" if row["scope"] in SCOPES else "unresolved",
               scope_provenance_status="verified_producer_chain" if evidence.get("scope_recovery_verified") else
                   ("verified_metadata" if row["scope"] in SCOPES else "unresolved"),
               scope_dependent_selection="existing_scientific_rules" if row["scope"] in SCOPES else "excluded_scope_unknown")
    if conflict:
        row.update(scope="", proposed_name=record["name"], action="unresolved",
                   display_name_resolution="unresolved", scope_provenance_status="conflicting_evidence",
                   scope_dependent_selection="excluded_scope_unknown", reason="Conflicting producer evidence; scope unresolved")
    if allow_unknown_scope and row["experiment"] == "EXP03" and not row["scope"] and row["action"] == "unresolved":
        config = record["config"]
        parts = ["EXP03", "scope-unknown"]
        dataset, method = config.get("dataset"), config.get("algorithm")
        if dataset and method:
            variant = config.get("variant")
            method_name = variant if variant and variant not in {"full", "original", "default"} else method
            parts += [token(dataset), token(method_name)]
            parameters = config.get("parameters") or {}
            if isinstance(parameters, dict):
                parts += [token(k) + token(v) for k, v in sorted(parameters.items())
                          if v is not None and isinstance(v, (str, int, float))]
            if config.get("seed") is not None:
                parts.append("seed" + token(config["seed"]))
            row.update(dataset=dataset, method=method_name, parameters=parameters, seed=config.get("seed", ""))
        else:
            parts += ["resume", record["run_id"]] if row["workflow"] == "resume" else [record["run_id"]]
        name = "_".join(parts)
        if len(name) > 150:
            name = "_".join(parts[:4])[:110] + "_id" + record["run_id"]
        row.update(proposed_name=name, action="unchanged" if name == record["name"] else "rename",
                   tracking_unit="configuration", confidence="high", display_name_resolution="scope_unknown_fallback",
                   reason="Display name only; original scientific scope remains unresolved: " + row["reason"],
                   proposed_tags=list(record.get("tags", [])))
    if record["state"] not in TERMINAL:
        row.update(action="skip", proposed_name=record["name"],
                   reason="Active or unverified run state; no remote mutation")
    return row


def scientific_digest(value):
    """Verify the existing producer serialization without altering any identity."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def recover_exp03_scopes(records, input_paths, target_ids, producer_evidence=None):
    """Inspect original ZIP/JSON evidence in memory; never extract, execute or edit it.

    Scope needs an immutable-ID receipt join, manifest/checkpoint hash chain,
    recomputed scoped fingerprint, exact remote metadata and source-bound fresh/
    resume session receipts. Paths select associated records, never supply scope.
    """
    remote = {r["run_id"]: r for r in records}
    targets = set(target_ids)
    producer_evidence = producer_evidence or {}
    sessions, inputs, candidates, bundle_checks = [], [], defaultdict(list), []
    git_hashes = {}
    def git_hash(revision_id, relative):
        key = (revision_id, relative)
        if key not in git_hashes:
            if not re.fullmatch(r"[0-9a-f]{40}", revision_id):
                raise ValueError("Producer revision must be an immutable Git SHA")
            if relative.startswith("/") or ".." in PurePosixPath(relative).parts:
                raise ValueError("Invalid producer source path")
            result = subprocess.run(["git", "show", revision_id + ":" + relative], cwd=ROOT, capture_output=True)
            if result.returncode:
                raise ValueError("Pinned producer source is unavailable in local Git")
            git_hashes[key] = hashlib.sha256(result.stdout).hexdigest()
        return git_hashes[key]
    for path in map(Path, input_paths):
        info = {"path": str(path.resolve()), "sha256": file_digest(path), "bytes": path.stat().st_size}
        inputs.append(info)
        if path.suffix.lower() == ".json":
            data = read_json(path)
            if data.get("experiment") == "EXP03" and data.get("workflow") in {"fresh", "resume"}:
                sessions.append((data, {"file": info["path"], "sha256": info["sha256"]}))
    with ExitStack() as stack:
        for info in inputs:
            if Path(info["path"]).suffix.lower() != ".zip":
                continue
            archive = stack.enter_context(ZipFile(info["path"]))
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Ambiguous duplicate members in evidence archive")
            def read_member(name):
                pure = PurePosixPath(name)
                if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                    raise ValueError("Invalid evidence member path")
                return archive.read(name)
            def member_hash(name):
                # Stream checksums, including arrays, without loading or deserializing them.
                pure = PurePosixPath(name)
                if pure.is_absolute() or ".." in pure.parts or "\\" in name:
                    raise ValueError("Invalid evidence member path")
                hasher = hashlib.sha256()
                with archive.open(name) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        hasher.update(chunk)
                return hasher.hexdigest()
            for manifest_member in [n for n in names if n.endswith("/manifest.json") and "/wandb/" not in n]:
                manifest = json.loads(read_member(manifest_member))
                if manifest.get("experiment") != "EXP03":
                    continue
                prefix = manifest_member.rsplit("/", 1)[0] + "/"
                tracking_member = prefix + "tracking.json"
                if tracking_member not in names:
                    continue
                tracking = json.loads(read_member(tracking_member))
                joined = targets & {r.get("id") for r in tracking.get("runs", [])}
                check = {"archive": info["path"], "archive_sha256": info["sha256"],
                         "manifest_member": manifest_member, "manifest_sha256": member_hash(manifest_member),
                         "explicit_scope": manifest.get("execution_mode"), "target_run_ids": sorted(joined),
                         "missing_artifacts": [], "artifact_hash_mismatches": []}
                for relative, expected in manifest.get("artifact_hashes", {}).items():
                    if prefix + relative not in names:
                        check["missing_artifacts"].append(relative)
                    elif member_hash(prefix + relative) != expected:
                        check["artifact_hash_mismatches"].append(relative)
                check["artifacts_checked"] = len(manifest.get("artifact_hashes", {}))
                bundle_checks.append(check)
                if not joined:
                    # A separately verified smoke bundle is a negative control, not an association by dataset/k.
                    continue
                try:
                    scope = manifest.get("execution_mode")
                    if scope not in {"smoke", "full"}:
                        raise ValueError("No explicit original EXP03 scientific scope")
                    if check["missing_artifacts"] or check["artifact_hash_mismatches"]:
                        raise ValueError("Manifest artifact hash chain failed")
                    if "tracking.json" not in manifest.get("artifact_hashes", {}):
                        raise ValueError("Tracking receipt is not bound by manifest hash")
                    active = manifest["active_configuration_ids"]
                    if len(active) != len(set(active)):
                        raise ValueError("Duplicate configuration IDs in manifest")
                    stored = {cid: json.loads(read_member(prefix + "configurations/" + cid + ".json")) for cid in active}
                    spec_keys = ("dataset", "algorithm", "variant", "parameters", "unavailable_scope", "unavailable_configuration_count")
                    specs = [{k: stored[cid][k] for k in spec_keys if k in stored[cid]} for cid in active]
                    config_layer = {"scope": scope, "stage": manifest["stage"], "seed": manifest["seed"],
                                    "specs": specs, "max_memory_gb": manifest["execution_settings"]["max_memory_gb"]}
                    if scientific_digest(config_layer) != manifest["provenance"]["configuration_sha256"]:
                        raise ValueError("Manifest scoped configuration layer differs")
                    implementation = manifest["implementation"]
                    if scientific_digest({"sources": implementation["sources"], "packages": implementation["numerical_packages"]}) != implementation["sha256"]:
                        raise ValueError("Producer implementation fingerprint differs")
                    revision_id = manifest["environment"]["git_commit"]
                    global_source = manifest["provenance"]["global_source"]
                    if scientific_digest(global_source["sources"]) != global_source["sha256"]:
                        raise ValueError("Manifest global source fingerprint differs")
                    for relative, expected in {**global_source["sources"], **implementation["sources"]}.items():
                        if git_hash(revision_id, relative) != expected:
                            raise ValueError("Recorded scientific source differs from pinned producer bytes")
                    matching_sessions = [(s, ref) for s, ref in sessions if s.get("active_run") == manifest.get("output_path")]
                    if {s["workflow"] for s, _ in matching_sessions} != {"fresh", "resume"}:
                        raise ValueError("Both source-bound fresh and resume session receipts are required")
                    roots = {s.get("tracking_root") for s, _ in matching_sessions}
                    if len(roots) != 1 or not next(iter(roots)):
                        raise ValueError("Fresh/resume tracking-root association differs")
                    for session, ref in matching_sessions:
                        if (session.get("scope") != scope or session.get("requested_execution_scope") != scope
                                or session.get("source_ref") != revision_id or session.get("source_pin") != revision_id
                                or session.get("source_worktree_status") != ""
                                or session.get("benchmark_stage") != manifest.get("stage")):
                            raise ValueError("Conflicting fresh/resume session scope or producer revision")
                        tracking_identity = session.get("wandb_tracking", {})
                        if (tracking_identity.get("entity"), tracking_identity.get("project")) != (ENTITY, PROJECT):
                            raise ValueError("Session W&B project identity differs")
                        for relative, expected in session.get("config_sha256", {}).items():
                            if git_hash(revision_id, "configs/" + relative) != expected:
                                raise ValueError("Session frozen configuration bytes differ from pinned producer")
                    check.update(source_revision=revision_id, scoped_configuration_fingerprint_verified=True,
                                 scientific_source_bytes_verified=True, fresh_resume_sessions_verified=True,
                                 source_verification="Local Git objects read only; no producer code imported or executed")
                except (ValueError, KeyError, TypeError) as error:
                    check["scope_recovery_error"] = str(error)
                    for rid in joined:
                        candidates[rid].append({"error": str(error), "source": check})
                    continue
                for rid in sorted(joined):
                    try:
                        receipts = [r for r in tracking["runs"] if r.get("id") == rid]
                        if len({r.get("config_id") for r in receipts}) != 1:
                            raise ValueError("Run ID points to conflicting configurations")
                        receipt = receipts[0]
                        cid = receipt["config_id"]
                        if cid not in active or not re.fullmatch(r"[0-9a-f]{64}", cid):
                            raise ValueError("Receipt configuration ID is not active in manifest")
                        saved = stored[cid]
                        config = remote[rid]["config"]
                        if saved.get("config_id") != cid or saved.get("execution_mode") != scope:
                            raise ValueError("Checkpoint identity or scientific scope differs")
                        record_relative = "configurations/" + cid + ".json"
                        if record_relative not in manifest["artifact_hashes"]:
                            raise ValueError("Checkpoint is not bound by manifest hash")
                        keys = ("experiment", "dataset", "algorithm", "variant", "parameters", "seed", "implementation_version", "dataset_checksum")
                        if any(config.get(k) != saved.get(k) for k in keys):
                            raise ValueError("Remote scientific configuration differs from receipt-bound checkpoint")
                        if saved.get("implementation_version") != implementation["sha256"]:
                            raise ValueError("Checkpoint producer fingerprint differs from manifest")
                        if saved.get("numerical_environment_identity") != manifest["provenance"]["numerical_environment"]["sha256"]:
                            raise ValueError("Checkpoint numerical environment identity differs from manifest")
                        computation = {"dataset": saved["dataset"], "dataset_checksum": saved["dataset_checksum"],
                            "preprocessing": saved["dataset_metadata"].get("preprocessing"), "algorithm": saved["algorithm"],
                            "variant": saved["variant"], "parameters": saved["parameters"], "seed": saved["seed"],
                            "implementation": saved["implementation_version"], "native_thread_limit": 1}
                        scientific_identity = {"experiment": "EXP03", "scope": scope, "stage": manifest["stage"],
                            "computation": computation, "execution_settings": manifest["execution_settings"]}
                        if scientific_digest(scientific_identity) != cid or scientific_digest(computation) != saved.get("computation_id"):
                            raise ValueError("Recomputed original configuration/computation fingerprint differs")
                        scientific_keys = ("ARI", "NMI", "ACC", "runtime_seconds", "n_predicted_clusters", "n_modes")
                        if any(remote[rid]["summary"].get(k) != saved.get(k) for k in scientific_keys):
                            raise ValueError("Remote scientific summary differs from original checkpoint")
                        if remote[rid]["summary"].get("execution_status") != saved.get("status"):
                            raise ValueError("Remote scientific execution status differs")
                        if receipt.get("url") != remote[rid]["run_url"]:
                            raise ValueError("Tracking receipt URL differs from immutable remote identity")
                        if "/wandb/" not in receipt.get("directory", ""):
                            raise ValueError("Receipt has no exact producer file association")
                        producer_member = prefix + "wandb/" + receipt["directory"].rsplit("/wandb/", 1)[1] + "/wandb-metadata.json"
                        producer_hash = member_hash(producer_member)
                        cached = producer_evidence.get(rid, {})
                        if (cached.get("config_sha256") != remote[rid]["config_sha256"] or
                                not any(s.get("file") == "wandb-metadata.json" and s.get("sha256") == producer_hash for s in cached.get("sources", []))):
                            raise ValueError("Archived producer metadata is not bound to independently read W&B metadata")
                        producer = execution_evidence(remote[rid], json.loads(read_member(producer_member)), producer_hash)
                        if producer.get("experiment") != "EXP03" or producer.get("workflow") != "resume":
                            raise ValueError("Producer does not verify the resumed EXP03 invocation")
                        evidence = {"experiment": "EXP03", "scope": scope, "workflow": "resume",
                            "config_sha256": remote[rid]["config_sha256"], "scope_recovery_verified": True,
                            "config_id": cid, "computation_id": saved["computation_id"], "sources": [{
                                **check, "tracking_member": tracking_member, "tracking_sha256": member_hash(tracking_member),
                                "checkpoint_member": prefix + record_relative, "checkpoint_sha256": member_hash(prefix + record_relative),
                                "producer_metadata_member": producer_member, "producer_metadata_sha256": producer_hash,
                                "fresh_resume_sessions": [{**ref, **{k: s.get(k) for k in (
                                    "workflow", "scope", "requested_execution_scope", "source_ref", "active_run", "tracking_root", "evidence_kind", "in_colab_runtime", "pip_check_exit")}}
                                    for s, ref in matching_sessions],
                                "run_id": rid, "config_id": cid, "computation_id": saved["computation_id"],
                                "run_label": PurePosixPath(manifest["output_path"]).name,
                                "join": "immutable run ID -> receipt -> scoped checkpoint fingerprint -> manifest -> pinned fresh/resume sessions",
                                "original_start_timestamp": manifest.get("start_timestamp"), "resume_timestamp": manifest.get("resume_timestamp"),
                                "checks": {k: True for k in ("immutable_run_id_receipt_join", "manifest_tracking_checkpoint_hashes", "original_scoped_config_id_recomputed",
                                    "computation_id_recomputed", "source_revision_and_bytes", "fresh_resume_session_scopes", "remote_config_equality", "remote_metric_equality",
                                    "execution_status_preserved", "archived_and_remote_producer_metadata_hash_match")},
                                "remaining_uncertainty": "Downloaded evidence is not signed producer-time chronology; session receipts are setup-only; pip_check_exit values="
                                    + str([s.get("pip_check_exit") for s, _ in matching_sessions]) + "; no complete executed notebook inspected"}]}
                        candidates[rid].append(evidence)
                    except (ValueError, KeyError, TypeError) as error:
                        candidates[rid].append({"error": str(error), "source": check})
    resolved = {}
    for rid in sorted(targets):
        hits = candidates[rid]
        failures = [h["error"] for h in hits if "error" in h]
        scopes = {h["scope"] for h in hits if "scope" in h}
        if failures or len(scopes) > 1:
            resolved[rid] = {"experiment": "EXP03", "workflow": "resume", "config_sha256": remote[rid]["config_sha256"],
                            "scope_recovery_conflicts": failures or ["Conflicting producer scopes"], "sources": []}
        elif len(scopes) == 1:
            valid = [h for h in hits if "scope" in h]
            resolved[rid] = {**valid[0], "sources": [s for h in valid for s in h["sources"]]}
    return {"evidence": resolved, "input_files": inputs, "bundle_checks": bundle_checks,
            "target_run_ids": sorted(targets), "google_drive_access": "Not accessed; inspected only user-supplied local downloads"}


def collect_local_evidence(records, root=ROOT):
    """Join original receipts by immutable run ID, checking scientific identities.

    Scope is never inferred from a path, display name, seed or dataset. A copied
    receipt cannot by itself establish a new run's execution platform/workflow.
    """
    by_id = {r["run_id"]: r for r in records}
    candidates = defaultdict(list)
    examined = 0
    for parent, dirs, files in os.walk(Path(root) / "results"):
        dirs[:] = [d for d in dirs if d not in {"wandb", "tracking_cache", "source_snapshots", "historical_sources"}
                   and "pytest" not in d]
        if "manifest.json" not in files:
            continue
        base = Path(parent)
        try:
            manifest = read_json(base / "manifest.json")
        except (ValueError, OSError):
            # Intentionally malformed fixtures are evidence of neither scope nor identity.
            continue
        for filename in ("tracking.json", "tracking_complete.json", "wandb_status.json"):
            if filename not in files:
                continue
            examined += 1
            try:
                receipt = read_json(base / filename)
            except (ValueError, OSError):
                continue
            for entry in receipt.get("runs", []):
                run_id = entry.get("id") or entry.get("run_id")
                if run_id not in by_id:
                    continue
                remote = by_id[run_id]
                config = remote["config"]
                scope = manifest.get("execution_mode", manifest.get("scope", manifest.get("mode")))
                exp = entry.get("study") or manifest.get("experiment", "EXP06" if config.get("experiment_id") == "EXP06" else None)
                if entry.get("config_id"):
                    checkpoint = base / "configurations" / (entry["config_id"] + ".json")
                    if not checkpoint.is_file():
                        continue
                    saved = read_json(checkpoint)
                    keys = ("experiment", "dataset", "algorithm", "variant", "parameters", "seed", "implementation_version", "dataset_checksum")
                    if any(config.get(key) != saved.get(key) for key in keys):
                        continue
                    if saved.get("config_id") not in manifest.get("active_configuration_ids", []):
                        continue
                elif config.get("protocol"):
                    if config["protocol"] != manifest.get("config") or config.get("config_hash") != manifest.get("config_hash"):
                        continue
                elif config.get("experiment_id") == "EXP06":
                    if config.get("config") != manifest.get("config") or config.get("source_version") != manifest.get("implementation", {}).get("sha256"):
                        continue
                else:
                    continue
                candidates[run_id].append({"experiment": exp, "scope": scope,
                    "stage": manifest.get("stage"), "config_sha256": remote["config_sha256"],
                    "sources": [{"receipt": str((base / filename).relative_to(root)),
                                 "receipt_sha256": file_digest(base / filename),
                                 "manifest": str((base / "manifest.json").relative_to(root)),
                                 "manifest_sha256": file_digest(base / "manifest.json"),
                                 "join": "immutable run ID plus scientific metadata equality"}]})
    result = {}
    for run_id, matches in candidates.items():
        signatures = {(m["experiment"], m["scope"], m["stage"]) for m in matches}
        if len(signatures) == 1:
            result[run_id] = {**matches[0], "sources": [s for m in matches for s in m["sources"]]}
    # DEBUG's current producer source explicitly supports only fresh/smoke.
    notebook = Path(root) / "notebooks/00_algorithm_debug.ipynb"
    for record in records:
        config = record["config"]
        sources = config.get("source_identity", {}).get("debug_dependencies", {})
        producer_hash = sources.get("notebooks/00_algorithm_debug.ipynb")
        controls_hash = config.get("source_identity", {}).get("implementation", {}).get("sources", {}).get("src/notebook_controls.py")
        producer_commit = config.get("numerical_environment", {}).get("git_commit", "")
        producer_bytes = notebook.read_bytes()
        if config.get("experiment") == "DEBUG" and re.fullmatch(r"[0-9a-f]{40}", producer_commit):
            saved = subprocess.run(["git", "show", producer_commit + ":notebooks/00_algorithm_debug.ipynb"],
                                   cwd=root, capture_output=True)
            if saved.returncode == 0:
                producer_bytes = saved.stdout
        if (config.get("experiment") == "DEBUG" and hashlib.sha256(producer_bytes).hexdigest() == producer_hash
                and controls_hash == file_digest(Path(root) / "src/notebook_controls.py")):
            result[record["run_id"]] = {"experiment": "DEBUG", "scope": "smoke", "config_sha256": record["config_sha256"],
                "sources": [{"source": "notebooks/00_algorithm_debug.ipynb", "sha256": producer_hash,
                             "producer_commit": producer_commit, "controls_sha256": controls_hash,
                             "join": "exact producer notebook bytes from Git and remote controls hash; DEBUG supports smoke only"}]}
    print(f"Examined {examined} local tracking receipts; {len(result)} exact joins", flush=True)
    return result


PROGRAMS = {"exp01_synthetic": "EXP01", "exp02_benchmark": "EXP02",
            "exp03_sensitivity": "EXP03", "exp04_ablation": "EXP04",
            "exp05_ablation": "EXP05", "exp06_new_datasets": "EXP06"}


def execution_evidence(record, metadata, content_sha256):
    """Extract explicit producer arguments; never persist arbitrary args or host data."""
    program = metadata.get("codePath") or metadata.get("program") or ""
    match = next((exp for stem, exp in PROGRAMS.items() if stem in program), None)
    args = metadata.get("args", [])
    def option(name):
        for index, item in enumerate(args):
            if item.startswith(name + "="):
                return item[len(name) + 1:]
            if item == name and index + 1 < len(args):
                return args[index + 1]
        return None
    exp = record["config"].get("experiment", record["config"].get("experiment_id", record["group"]))
    scope = option("--mode")
    result = {"config_sha256": record["config_sha256"], "sources": [{
        "file": "wandb-metadata.json", "sha256": content_sha256,
        "program": next((stem for stem in PROGRAMS if stem in program), "unrecognized"),
        "mode_argument": scope if scope in SCOPES | {"resume"} else None,
        "stage_argument": option("--stage") if option("--stage") in {"reported", "grid"} else None,
        "git_commit": metadata.get("git", {}).get("commit") if re.fullmatch(r"[0-9a-f]{40}", metadata.get("git", {}).get("commit", "")) else None,
        "join": "Public API file of immutable run ID; explicit producer CLI arguments"}]}
    if match and (match == exp or (match == "EXP05" and exp in {"EXP05A", "EXP05B"})):
        result["experiment"] = exp
        if scope in SCOPES:
            result["scope"] = scope
        if exp == "EXP02" and option("--stage") in {"grid", "reported"}:
            result["stage"] = option("--stage")
        if scope == "resume":
            result["workflow"] = "resume"
    # SDK-recorded Colab notebook URL is positive platform evidence; Linux is not.
    colab = metadata.get("colab")
    if isinstance(colab, str) and urlparse(colab).hostname == "colab.research.google.com":
        result["colab_verified"] = True
    return result


def collect_execution_evidence(api, records, cache, limit=None):
    """Read existing run files in memory over their documented public File URLs.

    Retain only whitelisted provenance fields and their content digest. Raw files,
    signed URLs, arbitrary CLI arguments and credentials are never written.
    """
    import requests
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    results = {}
    stopped = threading.Event()
    def fetch(record):
        if stopped.is_set():
            raise RuntimeError("Metadata inventory stopped after an earlier error")
        path = cache / (record["run_id"] + ".json")
        if path.exists():
            saved = read_json(path)
            if saved.get("config_sha256") == record["config_sha256"]:
                return record["run_id"], saved
            raise ValueError("Execution evidence cache belongs to a different config")
        run = retry(lambda: api.run(TARGET + "/" + record["run_id"]))
        files = retry(lambda: list(run.files(names=["wandb-metadata.json"])))
        if not files:
            saved = {"config_sha256": record["config_sha256"], "sources": [], "unresolved_reason": "Producer metadata file absent"}
        else:
            file = files[0]
            # URLs may be signed. Never display them or serialize HTTP exceptions.
            auth = ("api", api.api_key) if urlparse(file.url).hostname == urlparse(api.settings["base_url"]).hostname else None
            def request():
                response = requests.get(file.url, auth=auth, timeout=25)
                response.raise_for_status()
                return response
            response = retry(request)
            saved = execution_evidence(record, response.json(), hashlib.sha256(response.content).hexdigest())
        write_json(path, saved)
        return record["run_id"], saved
    selected = records[:limit] if limit else records
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fetch, r) for r in selected]
        for index, future in enumerate(as_completed(futures), 1):
            try:
                run_id, saved = future.result()
            except Exception:
                stopped.set()
                for pending in futures:
                    pending.cancel()
                raise
            results[run_id] = saved
            if index % 50 == 0 or index == len(selected):
                print(f"Read producer metadata {index}/{len(selected)}", flush=True)
    return results


def build_mapping(records, local=None, allow_unknown_scope=False):
    local = local or {}
    rows = [propose(r, local.get(r["run_id"]), allow_unknown_scope) for r in sorted(records, key=lambda r: r["run_id"])]
    groups = defaultdict(list)
    # Include unchanged and skipped names to avoid collisions with preserved names.
    for row in rows:
        groups[row["proposed_name"]].append(row)
    collisions = []
    for name, group in groups.items():
        if len(group) > 1:
            for row in group:
                if row["action"] in {"rename", "unchanged"}:
                    row["proposed_name"] = name + "_id" + row["run_id"]
                    row["action"] = "unchanged" if row["proposed_name"] == row["old_name"] else "rename"
                    collisions.append({"run_id": row["run_id"], "base_name": name,
                                       "resolved_name": row["proposed_name"]})
    # A suffix uses the entire immutable ID, including after subsequent audits.
    for row in rows:
        suffix = "_id" + row["run_id"]
        if row["old_name"] == row["proposed_name"] + suffix and row["action"] == "rename":
            row.update(proposed_name=row["old_name"], action="unchanged")
    preserved = {r["old_name"] for r in rows if r["action"] not in {"rename", "unchanged"}}
    for row in rows:
        if row["action"] in {"rename", "unchanged"} and row["proposed_name"] in preserved:
            row.update(action="unresolved", proposed_name=row["old_name"], confidence="none",
                       reason="Proposed name conflicts with a preserved unresolved/skipped run")
    final_names = [r["proposed_name"] for r in rows if r["action"] in {"rename", "unchanged"}]
    if len(set(final_names)) != len(final_names):
        raise ValueError("Unresolved naming collision")
    return rows, collisions


def emit_exp03_review(folder, records, rows, local, review):
    """Write per-run decisions and audit limits, keeping display/scientific resolution separate."""
    recovery = review["recovery"]
    previous = {r["run_id"]: r for r in review["previous_rows"]}
    by_id = {r["run_id"]: r for r in records}
    per_run = []
    for row in rows:
        rid = row["run_id"]
        if rid not in recovery["target_run_ids"]:
            continue
        evidence = local.get(rid, {})
        original = recovery["evidence"].get(rid, {})
        sources = original.get("sources", [])
        uncertainties = [s.get("remaining_uncertainty") for s in sources if s.get("remaining_uncertainty")]
        if not row["scope"]:
            uncertainties += ["Original scientific scope unverified; excluded from scope-dependent selections"]
        per_run.append({"run_id": rid, "run_url": row["run_url"], "original_display_name": previous[rid]["old_name"],
            "current_display_name": row["old_name"], "proposed_display_name": row["proposed_name"],
            "verified_scope": row["scope"], "workflow": row["workflow"], "dataset": row["dataset"],
            "method": row["method"], "parameters": row["parameters"], "seed": row["seed"],
            "execution_status": row["scientific_status"], "producer_source_revision": row["source_revision"],
            "config_id": evidence.get("config_id", ""), "computation_id": evidence.get("computation_id", ""),
            "resolution_method": row["scope_provenance_status"] if row["display_name_resolution"] != "scope_unknown_fallback" else "scope_unknown_display_fallback",
            "scientific_provenance_status": row["scope_provenance_status"],
            "scope_dependent_selection": row["scope_dependent_selection"], "action": row["action"],
            "evidence_used": sources, "evidence_conflicts": original.get("scope_recovery_conflicts", []),
            "remaining_uncertainty": uncertainties, "remote_config_sha256": by_id[rid]["config_sha256"]})
    differences = [{"run_id": r["run_id"], "previous_proposed_name": previous[r["run_id"]]["proposed_name"],
                    "new_proposed_name": r["proposed_name"], "reason": r["reason"]}
                   for r in rows if r["run_id"] in previous and previous[r["run_id"]]["action"] in {"rename", "unchanged"}
                   and previous[r["run_id"]]["proposed_name"] != r["proposed_name"]]
    old_runs = {r["run_id"]: r for r in review["previous_inventory"]["runs"]}
    comparison = {"previous_total": len(old_runs), "current_total": len(records),
        "same_run_id_set": set(old_runs) == set(by_id),
        "changed_snapshots": [rid for rid, r in by_id.items() if r != old_runs.get(rid)],
        "previously_proposed_names": sum(r["action"] in {"rename", "unchanged"} for r in previous.values()),
        "previous_proposal_differences": differences, "remote_mutations": 0}
    summary = {"total_runs": len(records), "previously_resolved_display_names": comparison["previously_proposed_names"],
        "original_exp03_scope_recovered": sum(r["scientific_provenance_status"] == "verified_producer_chain" for r in per_run),
        "exp03_scope_unknown_fallback": sum(r["resolution_method"] == "scope_unknown_display_fallback" for r in per_run),
        "remaining_cannot_rename": sum(r["action"] == "unresolved" for r in rows),
        "total_proposed_display_name_updates": sum(r["action"] == "rename" for r in rows),
        "remaining_unresolved_scientific_scope_provenance": sum(r["scope_provenance_status"] in {"unresolved", "conflicting_evidence"} for r in rows),
        "active_or_unknown_state_runs": sum(r["state"] not in TERMINAL for r in records),
        "remote_mutations": 0, "previously_resolved_name_differences": len(differences),
        "google_drive_access": recovery["google_drive_access"],
        "previous_audit": str(review["previous_audit"]), "previous_approval_manifest_sha256": review["previous_manifest_sha256"]}
    write_json(folder / "exp03_scope_resolution.json", {"summary": summary, "runs": per_run, "bundle_checks": recovery["bundle_checks"]})
    write_csv(folder / "per_run_evidence_mapping.csv", per_run, list(per_run[0]) if per_run else ["run_id", "resolution_method"])
    write_json(folder / "evidence_file_inventory.json", recovery["input_files"])
    write_json(folder / "previous_mapping_comparison.json", comparison)
    write_json(folder / "fallback_naming_report.json", {"marker": "scope-unknown", "scientific_scope": "never written or inferred",
        "used": summary["exp03_scope_unknown_fallback"], "policy": "Opt-in EXP03 display fallback; scope remains blank and scientific provenance unresolved",
        "runs": [r for r in per_run if r["resolution_method"] == "scope_unknown_display_fallback"]})
    exp02 = [r for r in rows if r["experiment"] == "EXP02"]
    failed = [r for r in rows if r["scientific_status"] == "failed"]
    write_csv(folder / "failed_scientific_runs.csv", failed)
    separate = {"EXP02": {"run_count": len(exp02), "verified_stage_counts": dict(Counter(r["benchmark_stage"] or "unknown" for r in exp02)),
        "grid_tracking_evidence": "No verified remote grid runs in this inventory; repository historical grid artifacts do not establish online tracking"},
        "failed_scientific_configuration_runs": [{k: r[k] for k in ("run_id", "run_url", "experiment", "dataset", "parameters", "seed", "scientific_status", "run_state")} for r in failed],
        "execution_limits": ["Session receipts explicitly describe setup only; not proof of complete hosted Notebook Run All",
            "Supplied sessions record pip_check_exit=1; no environment changes made",
            "No complete executed notebook was supplied", "Google account identity and Drive service not directly inspected",
            "Downloaded hash chains are not signed producer-time chronology", "Scientific metrics/selection correctness not re-evaluated or rerun"]}
    write_json(folder / "separate_issues.json", separate)
    lines = ["# EXP03 scope resolution — new approval candidate", "", "Remote mutations: **0**. Original evidence and all previous bundles are read-only.",
             "", "| Item | Count |", "|---|---:|"]
    lines += [f"| {key} | {value} |" for key, value in summary.items() if isinstance(value, int)]
    lines += ["", "## Provenance method", "", "Immutable W&B ID -> tracking receipt -> full config ID -> manifest-hashed checkpoint -> recomputed scope-bound config/computation IDs -> explicit manifest scope -> pinned-source fresh/resume session receipts. Original producer metadata bytes also match independently captured W&B file hashes. Dataset, k, timestamps, paths and hex names are not used alone to assign scope.",
        "", "Both supplied full and smoke result archives were inspected in memory. Their manifest-listed artifact hashes were checked without loading arrays or reading tracking binaries. Smoke receipts do not contain the target IDs; they are a negative control.",
        "", "The supplied final resume manifest retains the original start timestamp. No separate producer-time frozen fresh manifest or complete executed notebook was supplied. Setup receipts and matching hashes support scope identity, not an independently signed execution timeline or complete Run All claim.",
        "", "## Per-run decisions", "", "| Run ID | Original display name | Proposed name | Scope | Method | Remaining uncertainty |", "|---|---|---|---|---|---|"]
    for r in per_run:
        lines.append(f"| {r['run_id']} | {r['original_display_name']} | {r['proposed_display_name']} | {r['verified_scope'] or 'unverified'} | {r['resolution_method']} | Setup-only receipts; chronology/Run All limits above |")
    lines += ["", "Full config IDs, computation fingerprints, file/archive/session/checkpoint hashes and individual evidence links are in per_run_evidence_mapping.csv and exp03_scope_resolution.json.",
        "", "## Separate issues", "", f"EXP02 stage counts: `{separate['EXP02']['verified_stage_counts']}`. Missing grid tracking evidence remains unresolved; nothing uploaded.",
        f"Scientific failed configurations: **{len(failed)}**, listed in failed_scientific_runs.csv. Status, metrics and history remain unchanged; W&B finished is not scientific success.",
        "", "## Approval boundary", "", f"This candidate supersedes `{review['previous_audit']}` for approval. Previously resolved name differences: **{len(differences)}**; see previous_mapping_comparison.json. Previous bundles remain untouched.",
        "Only approved display-name updates may proceed after explicit approval. No group/job type/tag changes. No pilot/apply/rollback/sync executed.", ""]
    (folder / "exp03_scope_resolution_report.md").write_text("\n".join(lines), encoding="utf-8")
    request = "No further downloaded evidence is required to classify these target scopes. Google Drive itself was not accessed.\n" if not summary["remaining_unresolved_scientific_scope_provenance"] else (
        "For each unresolved run ID in per_run_evidence_mapping.csv, provide its original output directory's tracking.json, manifest.json, configurations/<receipt config_id>.json, corresponding wandb/<receipt directory>/files/wandb-metadata.json, and matching fresh/resume session JSONs from MyDrive/TANGO/colab_runs/_sessions/. The immutable-ID receipt and scoped fingerprint are required; filenames or timestamps alone are insufficient. Provide read-only ZIP downloads and standalone receipts in a separate local directory. Never include API keys or credential files.\n")
    (folder / "evidence_request.md").write_text(request, encoding="utf-8")
    return ["exp03_scope_resolution.json", "per_run_evidence_mapping.csv", "evidence_file_inventory.json",
            "previous_mapping_comparison.json", "fallback_naming_report.json", "failed_scientific_runs.csv",
            "separate_issues.json", "exp03_scope_resolution_report.md", "evidence_request.md"]


def emit_audit(folder, records, local=None, inventory_origin=None, allow_unknown_scope=False, exp03_review=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    header = {"schema": 1, "target": TARGET, "created_at": now(), "source_revision": revision(),
              "utility_sha256": file_digest(__file__), "source_inventory": source_inventory(),
              "complete": True, "runs": records}
    header["inventory_origin"] = inventory_origin or {"read_completed_at": header["created_at"], "source": "live Public API pagination"}
    write_json(folder / "remote_inventory.json", header)
    write_json(folder / "original_metadata_backup.json", header)
    write_csv(folder / "remote_inventory.csv", records,
              ["run_id", "run_url", "name", "state", "group", "job_type", "tags", "created_at", "config", "summary"])
    rows, collisions = build_mapping(records, local, allow_unknown_scope)
    write_csv(folder / "rename_mapping.csv", rows)
    write_csv(folder / "unresolved_runs.csv", [r for r in rows if r["scope_provenance_status"] in {"unresolved", "conflicting_evidence"} or r["action"] == "unresolved"])
    write_csv(folder / "cannot_rename_runs.csv", [r for r in rows if r["action"] == "unresolved"])
    write_csv(folder / "skipped_runs.csv", [r for r in rows if r["action"] in {"skip", "out_of_scope"}])
    write_csv(folder / "collision_report.csv", collisions, ["run_id", "base_name", "resolved_name"])
    write_csv(folder / "final_run_index.csv", rows)
    write_json(folder / "local_evidence.json", local or {})
    extra_sealed = []
    if exp03_review is not None:
        extra_sealed = emit_exp03_review(folder, records, rows, local or {}, exp03_review)
    seal = {"target": TARGET, "source_revision": header["source_revision"],
            "files": {name: file_digest(folder / name) for name in
                      ["rename_mapping.csv", "original_metadata_backup.json", "local_evidence.json", *extra_sealed]}}
    write_json(folder / "approval_manifest.json", seal)
    actions = Counter(r["action"] for r in rows)
    active = [r for r in records if r["state"] not in TERMINAL]
    lines = ["# W&B organization dry run", "", f"Target: `{TARGET}`",
             f"Inventory read completed: {header['inventory_origin']['read_completed_at']}",
             f"Report generated: {header['created_at']}",
             "", "Remote mutations performed: **0**. No experiments or notebooks executed.", "",
             f"Complete paginated inventory: **{len(records)}** runs.", f"Actions: `{dict(actions)}`.",
             f"Eligible display-name changes: **{actions['rename']}**; already correct: **{actions['unchanged']}**; unresolved metadata: **{actions['unresolved']}**.",
             f"Skipped: **{actions['skip']}**; out of scope: **{actions['out_of_scope']}**.",
             f"Unresolved scientific scope/provenance: **{sum(r['scope_provenance_status'] in {'unresolved', 'conflicting_evidence'} for r in rows)}**; scope-unknown display fallbacks: **{sum(r['display_name_resolution'] == 'scope_unknown_fallback' for r in rows)}**.",
             f"Active or unverified states: **{len(active)}**. Entire project blocked for writes while any exist.",
             f"Runs involved in resolved name collisions: **{len(collisions)}**.", ""]
    for label, values in (("Experiment", [r["experiment"] or "unknown" for r in rows]),
                          ("Scope", [r["scope"] or "unknown" for r in rows]),
                          ("State", [r["state"] or "unknown" for r in records]),
                          ("Scientific execution status", [r["scientific_status"] for r in rows]),
                          ("Workflow evidence", [r["workflow"] for r in rows])):
        lines += [f"## {label} counts", "", "| Value | Runs |", "|---|---:|"]
        lines += [f"| {k} | {v} |" for k, v in sorted(Counter(values).items())]
        lines.append("")
    lines += ["## Representative proposals", "", "| Experiment | Before | Proposed | Unit |", "|---|---|---|---|"]
    for exp in sorted(EXPERIMENTS):
        examples = [r for r in rows if r["experiment"] == exp and r["action"] in {"rename", "unchanged"}]
        if examples:
            r = examples[0]
            lines.append(f"| {exp} | {r['old_name']} | {r['proposed_name']} | {r['tracking_unit']} |")
        else:
            lines.append(f"| {exp} | — | No evidence-qualified proposal | — |")
    lines += ["", "## Scope of approval", "", "Proposed write: display name only. Tags are suggestions requiring separate approval; group/job type remain unchanged.",
              "Preserve IDs, URLs, config, summary, history, artifacts, files, provenance, local receipts and binaries.",
              "SDK Run.update() also transmits config/group/tags/notes and calls summary.update(); values must remain identical. A verified pilot is required before later batches.",
              "No compare-and-swap is provided by the Public API. Stop experiment writers before approval; immediate rereads narrow but cannot remove the race window.",
              "History and artifact preservation are not claimed from this metadata-only inventory. Apply takes per-run read-only history/artifact/file fingerprints before and after.",
              "Raw audit files remain local under the repository's ignored reports/ tree. No automatic commit or push.",
              "", f"Approval manifest SHA256: `{file_digest(folder / 'approval_manifest.json')}`", "",
              "Stop here for user review. Apply/rollback have not been executed.", ""]
    (folder / "dry_run_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"report": str(folder), "total": len(records), "actions": dict(actions),
                      "active_or_unknown": len(active), "collisions": len(collisions)}), flush=True)
    return rows


def load_approved(folder, approval_sha):
    """Validate the exact reviewed bytes, project, backup and each mapping row."""
    folder = Path(folder)
    seal_path = folder / "approval_manifest.json"
    if not approval_sha or file_digest(seal_path) != approval_sha:
        raise ValueError("Explicit approval of this manifest SHA256 is required")
    seal = read_json(seal_path)
    if seal["target"] != TARGET:
        raise ValueError("Approved target mismatch")
    if not {"rename_mapping.csv", "original_metadata_backup.json"} <= set(seal["files"]):
        raise ValueError("Approval manifest is missing required mapping/backup hashes")
    for name in seal["files"]:
        if Path(name).name != name:
            raise ValueError("Approval manifest file must be within the audit bundle")
        if file_digest(folder / name) != seal["files"][name]:
            raise ValueError("Approved mapping or backup has changed")
    backup = read_json(folder / "original_metadata_backup.json")
    if backup["target"] != TARGET or not backup["complete"]:
        raise ValueError("A complete backup of the authorized project is required")
    original = {r["run_id"]: r for r in backup["runs"]}
    if len(original) != len(backup["runs"]):
        raise ValueError("Duplicate run IDs in backup")
    with (folder / "rename_mapping.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if {r["run_id"] for r in rows} != set(original) or len(rows) != len(original):
        raise ValueError("Mapping run identity set differs from backup")
    names = []
    for row in rows:
        old = original[row["run_id"]]
        validate_identity(old["entity"], old["project"])
        if (row["old_name"], row["run_url"], row["snapshot_sha256"]) != (
                old["name"], old["run_url"], old["snapshot_sha256"]):
            raise ValueError("Mapping does not match the backup")
        if row["action"] not in {"rename", "unchanged", "unresolved", "skip", "out_of_scope"}:
            raise ValueError("Invalid mapping action")
        if row["action"] == "rename":
            if old["state"] not in TERMINAL or row["confidence"] != "high":
                raise ValueError("Mapping includes an unsafe rename")
            if not row["proposed_name"].startswith(row["experiment"] + "_") or row["experiment"] not in EXPERIMENTS:
                raise ValueError("Invalid experiment in approved name")
            names.append(row["proposed_name"])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate names in approved mapping")
    return backup, original, rows


def same_protected(before, after):
    return {k: v for k, v in before.items() if k not in {"name", "snapshot_sha256"}} == {
        k: v for k, v in after.items() if k not in {"name", "snapshot_sha256"}}


def assess_presentation_transition(before, after, proposed_transition=None):
    """Read-only diagnostics for a proposal, never an exception to preservation.

    Matching an exact proposed delta is NOT approval, proof of alias semantics,
    or permission to resume/rollback. Mutation paths retain same_protected().
    Presence, null and empty values are deliberately distinct.
    """
    def exact_field(record, key):
        return {"presence": "present", "value": deepcopy(record[key])} if key in record else {"presence": "missing"}
    changed = [key for key in sorted(set(before) | set(after))
               if key != "snapshot_sha256" and exact_field(before, key) != exact_field(after, key)]
    identities_match = exact_field(before, "run_id") == exact_field(after, "run_id") and "run_id" in before
    other_fields_unchanged = set(changed) <= {"name", "description"} and identities_match
    fields = {key: {"before": exact_field(before, key), "after": exact_field(after, key)}
              for key in ("run_id", "name", "description", "notes")}
    exact = False
    if proposed_transition:
        exact = (other_fields_unchanged and proposed_transition.get("run_id") == before.get("run_id")
            and proposed_transition.get("before_snapshot_sha256") == before.get("snapshot_sha256")
            and proposed_transition.get("after_snapshot_sha256") == after.get("snapshot_sha256")
            and proposed_transition.get("old_name") == exact_field(before, "name")
            and proposed_transition.get("new_name") == exact_field(after, "name")
            and proposed_transition.get("old_description") == exact_field(before, "description")
            and proposed_transition.get("new_description") == exact_field(after, "description"))
    strict = same_protected(before, after)
    name_changed = "name" in changed
    description_changed = "description" in changed
    return {"run_id": before.get("run_id"), "changed_fields": changed, "exact_fields": fields,
        "strict_preservation_passed": strict, "other_protected_fields_unchanged": other_fields_unchanged,
        "description_equals_name_before": "description" in before and "name" in before and before["description"] == before["name"],
        "description_equals_name_after": "description" in after and "name" in after and after["description"] == after["name"],
        "notes_exactly_preserved": exact_field(before, "notes") == exact_field(after, "notes"),
        "exact_proposed_transition_matches": exact,
        "alias_or_derived_semantics_established": False,
        "proposal_authorizes_remote_mutation": False,
        "requires_explicit_new_review": not strict,
        "state": "already_renamed_with_protected_delta" if name_changed and not strict else
                 ("already_renamed_without_protected_delta" if name_changed else "no_name_transition"),
        "description_transition_observed": description_changed}


OPTION_F_POLICY = "option-f-exact-description-transition-v1"
OPTION_F_PILOT = "000nbee1"


def exact_metadata_field(record, key):
    """Keep missing, null and empty separate in plans and guards."""
    return {"presence": "present", "value": deepcopy(record[key])} if key in record else {"presence": "missing"}


def option_f_transition(original, current, proposed_name, presentation, prior_pilot=None):
    """Build one proposal from the original baseline, never the modified state."""
    rid = original["run_id"]
    old_description = exact_metadata_field(original, "description")
    current_description = presentation.get("description", {"presence": "missing"})
    original_notes = exact_metadata_field(original, "notes")
    allowed = list(dict.fromkeys([original["name"], proposed_name]))
    row = {"run_id": rid, "run_url": original["run_url"], "original_display_name": original["name"],
        "original_description": old_description, "current_display_name": current.get("name"),
        "current_description": current_description, "proposed_display_name": proposed_name,
        "allowed_post_update_description_values": allowed, "original_notes": original_notes,
        "original_snapshot_sha256": original["snapshot_sha256"], "current_snapshot_sha256": current.get("snapshot_sha256"),
        "storage_id_pin": presentation.get("storage_id", {"presence": "missing"}),
        "eligible": False, "expected_action": "excluded", "classified_as_verified": False,
        "config_sha256": original["config_sha256"], "summary_sha256": original["summary_sha256"],
        "preservation_evidence": "Original snapshot/config/summary hashes and exact current fields; deep fingerprints checked before/after future writes",
        "reason": ""}
    if (old_description["presence"] != "present" or not isinstance(old_description.get("value"), str)
            or not old_description["value"] or old_description["value"] != original.get("name")):
        row["reason"] = "Original description is missing/null/empty or independent of original name; protect it"
        return row
    if (current_description["presence"] != "present" or not isinstance(current_description.get("value"), str)
            or not current_description["value"]):
        row["reason"] = "Current description missing/null/empty; no automatic qualification"
        return row
    if presentation.get("notes", {"presence": "missing"}) != original_notes:
        row["reason"] = "Notes presence/value changed"
        return row
    pin = row["storage_id_pin"]
    if pin.get("presence") != "present" or not isinstance(pin.get("value"), str) or not pin["value"]:
        row["reason"] = "Current storage ID not available for exact identity pinning"
        return row
    if current.get("state") != "finished":
        row["reason"] = "Only finished runs qualify for this candidate"
        return row
    pristine = current == original and current_description == old_description
    prior_pilot = prior_pilot or {}
    if rid == OPTION_F_PILOT and not pristine:
        captured = prior_pilot.get("snapshot")
        if (captured != current or not prior_pilot.get("exactly_matches_recorded_halted_snapshot")
                or not prior_pilot.get("deep_fingerprints_match_original_pilot")
                or current.get("name") != proposed_name or current_description.get("value") not in allowed):
            row["reason"] = "Existing pilot does not exactly match its original journal/recorded halted state and fingerprints"
            return row
        expected = deepcopy(original)
        expected.update(name=proposed_name, description=current_description["value"])
        expected["snapshot_sha256"] = digest({k: v for k, v in expected.items() if k != "snapshot_sha256"})
        if expected != current:
            row["reason"] = "Existing pilot has protected changes beyond the exact proposed name/description transition"
            return row
        row.update(eligible=True, expected_action="reconcile_existing_pilot_after_approval",
                   reason="Already renamed under prior attempt; reconcilable pending new Option F approval and fresh checks")
    elif pristine:
        row.update(eligible=True, expected_action="rename_after_approval", reason="Exact original name/description match; all protected metadata unchanged")
    else:
        row["reason"] = "Concurrent, unjournaled or conflicting current state; not an untouched run"
    return row


def option_f_state_matches(original, observed, row, expected_name, presentation=None, *, option_f_enabled=False):
    """F-specific exact reconstruction; never weakens the strict default guard."""
    if not option_f_enabled:
        raise ValueError("Option F must be explicitly activated")
    if not row.get("eligible") or row.get("run_id") != original.get("run_id"):
        return False
    if row.get("original_snapshot_sha256") != original.get("snapshot_sha256"):
        return False
    old = exact_metadata_field(original, "description")
    if (old != row.get("original_description") or old.get("presence") != "present"
            or not isinstance(old.get("value"), str) or not old["value"] or old["value"] != original.get("name")):
        return False
    allowed = list(dict.fromkeys([original["name"], row["proposed_display_name"]]))
    if row.get("allowed_post_update_description_values") != allowed:
        return False
    if expected_name not in {original["name"], row["proposed_display_name"]} or observed.get("name") != expected_name:
        return False
    if "description" not in observed or observed["description"] not in allowed:
        return False
    if expected_name == original["name"] and observed["description"] != original["description"]:
        return False
    if presentation is not None:
        if (presentation.get("description") != exact_metadata_field(observed, "description")
                or presentation.get("notes") != row["original_notes"]
                or presentation.get("storage_id") != row["storage_id_pin"]):
            return False
    expected = deepcopy(original)
    expected.update(name=expected_name, description=observed["description"])
    expected["snapshot_sha256"] = digest({k: v for k, v in expected.items() if k != "snapshot_sha256"})
    return expected == observed


def option_f_observe(run):
    """Public SDK values with exact attribute presence; no field setters."""
    def value(name):
        try:
            return {"presence": "present", "value": deepcopy(getattr(run, name))}
        except AttributeError:
            return {"presence": "missing"}
    return snapshot(run), {"description": value("description"), "notes": value("notes"), "storage_id": value("storage_id")}


def option_f_validate_row(original, old_name_mapping, row):
    """Do not trust an edited transition JSON even if its manifest is re-sealed."""
    if (row["run_id"] != original["run_id"] or row["original_snapshot_sha256"] != original["snapshot_sha256"]
            or row["original_display_name"] != original["name"] or row["run_url"] != original["run_url"]
            or row["proposed_display_name"] != old_name_mapping["proposed_name"]
            or row["original_description"] != exact_metadata_field(original, "description")
            or row["original_notes"] != exact_metadata_field(original, "notes")
            or row["config_sha256"] != original["config_sha256"] or row["summary_sha256"] != original["summary_sha256"]):
        raise ValueError("Option F row differs from original baseline or previously approved scientific name")
    if row["allowed_post_update_description_values"] != list(dict.fromkeys([original["name"], row["proposed_display_name"]])):
        raise ValueError("Option F description set exceeds exact original/proposed values")
    if row["eligible"]:
        desc = row["original_description"]
        if desc.get("presence") != "present" or not isinstance(desc.get("value"), str) or not desc["value"] or desc["value"] != original["name"]:
            raise ValueError("Independent/missing/null/empty original description cannot be eligible")
        if row["expected_action"] not in {"rename_after_approval", "reconcile_existing_pilot_after_approval"}:
            raise ValueError("Unexpected Option F action")
        if row["expected_action"] == "reconcile_existing_pilot_after_approval" and row["run_id"] != OPTION_F_PILOT:
            raise ValueError("Only the exact previously halted pilot can be reconciled as pre-existing")


def load_option_f_approved(folder, approval_sha, *, option_f_enabled=False, check_source=True):
    if not option_f_enabled:
        raise ValueError("Separate --option-f activation is required")
    folder = Path(folder)
    manifest_path = folder / "approval_manifest.json"
    if not approval_sha or file_digest(manifest_path) != approval_sha:
        raise ValueError("Exact separate Option F approval-manifest SHA256 is required")
    manifest = read_json(manifest_path)
    if manifest.get("policy_id") != OPTION_F_POLICY or manifest.get("schema") != "TANGO-WANDB-OPTION-F-1" or manifest.get("target") != TARGET:
        raise ValueError("This is not a separate Option F approval manifest for the authorized project")
    required = {"option_f_policy.json", "transition_mapping.json", "transition_mapping.csv", "original_backup_references.json",
                "current_remote_inventory.json", "existing_pilot_reconciliation.json", "source_fingerprints.json", "controlled_pilot_plan.json", "test_results.json"}
    if not required <= set(manifest["files"]):
        raise ValueError("Option F manifest is missing required sealed files")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or file_digest(folder / name) != expected:
            raise ValueError("Option F candidate file hash mismatch")
    refs = read_json(folder / "original_backup_references.json")
    for ref in refs["files"]:
        if file_digest(ref["path"]) != ref["sha256"]:
            raise ValueError("Original backup/journal/evidence reference changed")
    _, originals, original_mapping = load_approved(refs["original_audit_directory"], refs["original_approval_manifest_sha256"])
    original_by_id = {r["run_id"]: r for r in original_mapping}
    rows = read_json(folder / "transition_mapping.json")
    if len(rows) != len(originals) or {r["run_id"] for r in rows} != set(originals):
        raise ValueError("Option F run set differs from original backup")
    for row in rows:
        option_f_validate_row(originals[row["run_id"]], original_by_id[row["run_id"]], row)
    current = read_json(folder / "current_remote_inventory.json")
    captured = {r["run_id"]: r for r in current["runs"]}
    if current.get("target") != TARGET or current.get("complete") is not True or len(captured) != len(current["runs"]) or set(captured) != set(originals):
        raise ValueError("Option F current inventory is incomplete")
    reconciliation = read_json(folder / "existing_pilot_reconciliation.json")
    halted_dir = Path(refs["halted_operation_directory"])
    halted_pilot = read_json(halted_dir / "pilot_observed_after_stop.json")[OPTION_F_PILOT]
    before_pilot = read_json(halted_dir / "pilot_before.json")[OPTION_F_PILOT]
    old_events = [json.loads(line) for line in (halted_dir / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    prepared_pilot = [e for e in old_events if e.get("event") == "prepared" and e.get("run_id") == OPTION_F_PILOT]
    if (reconciliation["original_snapshot"] != originals[OPTION_F_PILOT]
            or before_pilot["snapshot"] != originals[OPTION_F_PILOT]
            or reconciliation["recorded_halted_snapshot"] != halted_pilot["snapshot"]
            or reconciliation["current_snapshot"] != captured[OPTION_F_PILOT]
            or reconciliation["original_fingerprint_proof"] != before_pilot["proof"]
            or reconciliation["current_fingerprint_proof"] != before_pilot["proof"]
            or len(prepared_pilot) != 1 or prepared_pilot[0]["proof"] != before_pilot["proof"]
            or prepared_pilot[0]["old_name"] != originals[OPTION_F_PILOT]["name"]
            or prepared_pilot[0]["target_name"] != original_by_id[OPTION_F_PILOT]["proposed_name"]
            or reconciliation.get("classified_as_verified_under_option_f") is not False):
        raise ValueError("Existing pilot reconciliation differs from original baseline and halted journal")
    prior = {"snapshot": reconciliation["current_snapshot"],
             "exactly_matches_recorded_halted_snapshot": reconciliation["current_snapshot"] == reconciliation["recorded_halted_snapshot"],
             "deep_fingerprints_match_original_pilot": reconciliation["current_fingerprint_proof"] == reconciliation["original_fingerprint_proof"]}
    for row in rows:
        rebuilt = option_f_transition(originals[row["run_id"]], captured[row["run_id"]],
                                      original_by_id[row["run_id"]]["proposed_name"], current["presentation_fields"].get(row["run_id"], {}), prior)
        if row != rebuilt:
            raise ValueError("Option F transition differs from verified original/current evidence")
    source = read_json(folder / "source_fingerprints.json")
    if check_source:
        import importlib.metadata
        if (source["source_revision"] != revision() or source["utility_sha256"] != file_digest(__file__)
                or source["source_inventory"] != source_inventory()
                or source["sdk_version"] != importlib.metadata.version("wandb")):
            raise ValueError("Option F source revision/bytes/SDK differs from the new approved candidate")
        for relative, expected in source["maintenance_review_sources"].items():
            if file_digest(ROOT / relative) != expected:
                raise ValueError("Reviewed maintenance tests/documentation changed")
    if read_json(folder / "test_results.json").get("status") != "passed":
        raise ValueError("Option F maintenance tests must have passed")
    policy = read_json(folder / "option_f_policy.json")
    if policy.get("policy_id") != OPTION_F_POLICY or policy.get("allowed_mutable_fields") != ["displayName", "description"]:
        raise ValueError("Option F policy broadens the permitted fields")
    plan = read_json(folder / "controlled_pilot_plan.json")
    pilot_ids = plan["new_pilot_run_ids"]
    indexed = {r["run_id"]: r for r in rows}
    if len(pilot_ids) != 3 or len(set(pilot_ids)) != 3 or any(
            rid == OPTION_F_PILOT or rid not in indexed or not indexed[rid]["eligible"]
            or indexed[rid]["expected_action"] != "rename_after_approval" for rid in pilot_ids):
        raise ValueError("Exactly three eligible previously unmodified new pilots are required")
    if "executable_revision" in manifest:
        validate_option_f_retry_revision(folder, manifest, originals, rows)
    return manifest, originals, rows, plan


def option_f_checkpoint(journal_bytes, originals, rows, reconciliation):
    """Reconstruct a completed prefix without mutating or replacing any baseline."""
    if not journal_bytes.endswith(b"\n"):
        raise ValueError("Journal prefix must end at a complete durable record")
    indexed = {r["run_id"]: r for r in rows}
    prepared, successful, reconciled = {}, set(), False
    for event in (json.loads(line) for line in journal_bytes.decode("utf-8").splitlines()):
        rid = event.get("run_id")
        if rid is not None and rid not in originals:
            raise ValueError("Journal contains an unexpected run ID")
        if event.get("event") == "prepared":
            if rid not in indexed:
                raise ValueError("Journal contains an unexpected run ID")
            row = indexed[rid]
            expected = {"old_name": originals[rid]["name"], "target_name": row["proposed_display_name"],
                        "original_snapshot_sha256": originals[rid]["snapshot_sha256"],
                        "original_description": row["original_description"],
                        "allowed_description_values": row["allowed_post_update_description_values"],
                        "storage_id_pin": row["storage_id_pin"]}
            if (row["expected_action"] != "rename_after_approval" or any(event.get(k) != v for k, v in expected.items())
                    or not isinstance(event.get("proof"), dict)
                    or rid in prepared and prepared[rid] != event["proof"]):
                raise ValueError("Journal prepared entry differs from original Option F transition")
            prepared[rid] = event["proof"]
        if event.get("event") == "result" and event.get("status") in {"updated_verified", "already_verified"}:
            if rid not in prepared or event.get("proof") != prepared[rid]:
                raise ValueError("Verified journal result has no matching original prepared proof")
            successful.add(rid)
        if event.get("event") == "result" and event.get("status") == "reconciled_verified":
            if rid != OPTION_F_PILOT or event.get("proof") != reconciliation["original_fingerprint_proof"]:
                raise ValueError("Existing pilot journal proof differs from original")
            reconciled = True
    if not reconciled or set(prepared) != successful:
        raise ValueError("Journal checkpoint contains an uncertain write or missing existing-pilot reconciliation")
    processed = successful | {OPTION_F_PILOT}
    return {"processed_run_ids": sorted(processed), "pending_run_ids": sorted(set(originals) - processed),
            "prepared_proofs": prepared, "uncertain_write_run_ids": []}


def validate_option_f_retry_revision(folder, manifest, originals, rows):
    """Validate a newly approved executable against sealed historical evidence.

    Historical source bytes are checked against their archived bytes, not
    against the revised live executable. The caller always checks this new
    candidate's current source/SDK guards before using it for execution.
    """
    revision_info = manifest["executable_revision"]
    required = {"resume_checkpoint.json", "journal_prefix.jsonl", "previous_utility.py", "retry_settings.json"}
    if (revision_info.get("kind") != "bounded-sdk-initialization-retry-v1"
            or not required <= set(manifest["files"])):
        raise ValueError("Unknown or incomplete Option F executable revision")
    checkpoint = read_json(folder / "resume_checkpoint.json")
    previous = Path(checkpoint["previous_audit_directory"])
    previous_sha = checkpoint["previous_manifest_sha256"]
    previous_manifest, previous_originals, previous_rows, _ = load_option_f_approved(
        previous, previous_sha, option_f_enabled=True, check_source=False)
    if previous_manifest.get("executable_revision"):
        raise ValueError("This compatible extension requires the original Option F candidate")
    previous_source = read_json(previous / "source_fingerprints.json")
    if file_digest(folder / "previous_utility.py") != previous_source["utility_sha256"]:
        raise ValueError("Archived prior executable does not match original source approval")
    if originals != previous_originals or rows != previous_rows:
        raise ValueError("Executable revision changed the original mapping or backup")
    for name in ("option_f_policy.json", "transition_mapping.json", "transition_mapping.csv",
                 "original_backup_references.json", "current_remote_inventory.json",
                 "existing_pilot_reconciliation.json", "controlled_pilot_plan.json"):
        if manifest["files"][name] != previous_manifest["files"][name]:
            raise ValueError("Executable revision changed the original Option F policy/evidence")
    current_source = read_json(folder / "source_fingerprints.json")["source_inventory"]
    allowed = {"scripts/organize_wandb_runs.py", "tests/test_organize_wandb_runs.py", "docs/wandb_run_organization.md"}
    old_source = previous_source["source_inventory"]
    if any(current_source.get(k) != old_source.get(k) for k in (set(current_source) | set(old_source)) - allowed):
        raise ValueError("Executable revision changed non-maintenance scientific/source bytes")
    settings = read_json(folder / "retry_settings.json")
    SDKInitRetry(**settings).validate()
    prefix = (folder / "journal_prefix.jsonl").read_bytes()
    if (len(prefix) != checkpoint["journal_prefix_bytes"]
            or hashlib.sha256(prefix).hexdigest() != checkpoint["journal_prefix_sha256"]):
        raise ValueError("Sealed journal prefix differs from checkpoint")
    rebuilt = option_f_checkpoint(prefix, originals, rows, read_json(folder / "existing_pilot_reconciliation.json"))
    if any(checkpoint.get(k) != v for k, v in rebuilt.items()):
        raise ValueError("Processed/pending checkpoint differs from authoritative journal")
    operation = Path(checkpoint["operation_directory"])
    identity = {"target": TARGET, "policy_id": OPTION_F_POLICY, "approval_manifest_sha256": previous_sha}
    if (read_json(operation / "operation.json") != identity
            or file_digest(operation / "operation.json") != checkpoint["operation_identity_sha256"]
            or not (operation / "journal.jsonl").read_bytes().startswith(prefix)):
        raise ValueError("Authoritative operation identity or original journal prefix changed")
    return checkpoint


def prepare_option_f_retry_candidate(folder, previous, previous_sha, operation, previous_utility,
                                     test_results, settings=None):
    """Offline, versioned source review; no API initialization or run mutation."""
    folder, previous, operation = Path(folder), Path(previous), Path(operation).resolve()
    settings = (settings or SDKInitRetry()).validate()
    manifest, originals, rows, _ = load_option_f_approved(previous, previous_sha, option_f_enabled=True, check_source=False)
    if manifest.get("executable_revision") or test_results.get("status") != "passed":
        raise ValueError("Original Option F approval and passing complete maintenance tests are required")
    archived = Path(previous_utility).read_bytes()
    if hashlib.sha256(archived).hexdigest() != read_json(previous / "source_fingerprints.json")["utility_sha256"]:
        raise ValueError("Previous executable archive does not match approved bytes")
    def functions(text):
        return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)}
    old_functions, new_functions = functions(archived), functions(Path(__file__).read_bytes())
    unchanged = ["same_protected", "change_name", "option_f_transition", "option_f_state_matches", "option_f_validate_row",
                 "option_f_change_name", "option_f_reconcile_existing", "deep_fingerprint", "reread", "retry"]
    if any(old_functions[k] != new_functions[k] for k in unchanged):
        raise ValueError("Core Option F mutation/preservation/read-retry semantics changed")
    journal = (operation / "journal.jsonl").read_bytes()
    reconstructed = option_f_checkpoint(journal, originals, rows, read_json(previous / "existing_pilot_reconciliation.json"))
    folder.mkdir(parents=True, exist_ok=False)
    latest_path = ROOT / "reports/wandb_organization/LATEST_APPROVAL_CANDIDATE.json"
    register_latest = folder.resolve().is_relative_to(ROOT / "reports/wandb_organization")
    if register_latest and latest_path.exists():
        (folder / "previous_latest_pointer.json").write_bytes(latest_path.read_bytes())
    replaced = {"source_fingerprints.json", "test_results.json", "README.md", "REVIEW_NOTES.md"}
    for name in manifest["files"]:
        if name not in replaced:
            (folder / name).write_bytes((previous / name).read_bytes())
    (folder / "previous_utility.py").write_bytes(archived)
    (folder / "journal_prefix.jsonl").write_bytes(journal)
    write_json(folder / "resume_checkpoint.json", {"previous_audit_directory": str(previous.resolve()),
        "previous_manifest_sha256": previous_sha, "operation_directory": str(operation),
        "operation_identity_sha256": file_digest(operation / "operation.json"),
        "journal_prefix_bytes": len(journal), "journal_prefix_sha256": hashlib.sha256(journal).hexdigest(), **reconstructed})
    write_json(folder / "retry_settings.json", asdict(settings))
    write_json(folder / "test_results.json", test_results)
    if test_results.get("junit_xml_path"):
        junit = Path(test_results["junit_xml_path"])
        if file_digest(junit) != test_results["junit_xml_sha256"]:
            raise ValueError("Maintenance test evidence changed")
        (folder / "maintenance_tests.xml").write_bytes(junit.read_bytes())
    write_json(folder / "source_fingerprints.json", {"source_revision": revision(), "utility_sha256": file_digest(__file__),
        "source_inventory": source_inventory(), "sdk_version": __import__("importlib.metadata", fromlist=["version"]).version("wandb"),
        "maintenance_review_sources": {n: file_digest(ROOT / n) for n in ("tests/test_organize_wandb_runs.py", "docs/wandb_run_organization.md")}})
    write_json(folder / "implementation_review.json", {"policy_id": OPTION_F_POLICY,
        "unchanged_core_function_ASTs": unchanged, "processed": len(reconstructed["processed_run_ids"]),
        "pending": len(reconstructed["pending_run_ids"]), "original_mapping_and_policy_bytes_unchanged": True,
        "changes": ["Bounded, classified SDK initialization retry and safe public teardown",
                    "Compatible append-only executable-approval activation; original operation identity is retained",
                    "Revised-candidate verification gate records and enforcement before/between batches",
                    "Local failure reports include SDK initialization failures"],
        "retry_budget_limit": "No new attempt/sleep after budget; SDK synchronous startup/teardown is allowed to return safely and can overrun the scheduling deadline.",
        "remote_calls_during_preparation": 0, "prior_pilot_mutations_will_not_be_repeated": True})
    (folder / "README.md").write_text(
        "# Revised Option F executable candidate — awaiting explicit manifest approval\n\n"
        f"Same Option F policy and all {len(rows)} original proposed names. Resume {len(reconstructed['pending_run_ids'])} pending runs; "
        f"preserve {len(reconstructed['processed_run_ids'])} verified transitions and the original baseline/journal.\n\n"
        "Review implementation_review.json, retry_settings.json, resume_checkpoint.json, source_fingerprints.json and test_results.json. "
        "Original planning inventory remains historical evidence; a fresh complete verify gate is mandatory after approval. "
        "No remote calls or mutations occurred during candidate preparation. No prior approval manifest was edited.\n", encoding="utf-8")
    (folder / "REVIEW_NOTES.md").write_text(
        "# Review boundary\n\nOnly the exact new approval_manifest.json digest can authorize this executable. "
        "Use the existing operation directory and --option-f. First run verify, then apply --continue-after-pilot. "
        "Original operation.json and journal prefix are immutable. Approval activation and completed gates append new event types. "
        "No rollback permission. Full default metric history/reference fingerprints are preserved; full artifact payloads/system events are not exhaustively compared.\n", encoding="utf-8")
    revised = {**manifest, "created_at": now(), "status": "AWAITING_EXPLICIT_REVISED_EXECUTABLE_APPROVAL",
        "executable_revision": {"kind": "bounded-sdk-initialization-retry-v1"},
        "files": {p.name: file_digest(p) for p in sorted(folder.iterdir()) if p.is_file()}}
    write_json(folder / "approval_manifest.json", revised)
    sha = file_digest(folder / "approval_manifest.json")
    load_option_f_approved(folder, sha, option_f_enabled=True)
    if register_latest:
        pointer = {"audit_directory": str(folder.resolve()), "approval_manifest_sha256": sha,
            "policy_id": OPTION_F_POLICY, "status": "awaiting_explicit_revised_executable_approval",
            "supersedes_audit_directory": str(previous.resolve()), "remote_mutations_during_preparation": 0,
            "authoritative_operation_directory": str(operation)}
        temporary = latest_path.with_name("LATEST_APPROVAL_CANDIDATE." + sha + ".tmp")
        write_json(temporary, pointer)
        os.replace(temporary, latest_path)
    return sha


def prepare_option_f_candidate(folder, original_audit, halted_operation, current_inventory, pilot_inputs, test_results, preservation_checks=None):
    """Create a separate review-only candidate; all originals remain references."""
    import importlib.metadata
    folder, original_audit, halted_operation = map(Path, (folder, original_audit, halted_operation))
    old_approval_sha = file_digest(original_audit / "approval_manifest.json")
    _, originals, old_mapping = load_approved(original_audit, old_approval_sha)
    data = read_json(current_inventory) if isinstance(current_inventory, (str, Path)) else deepcopy(current_inventory)
    if data.get("target") != TARGET or data.get("complete") is not True:
        raise ValueError("A fresh complete target inventory is required")
    current = {r["run_id"]: r for r in data["runs"]}
    if len(current) != len(data["runs"]) or set(current) != set(originals):
        raise ValueError("Current run set differs from the original baseline")
    pilot_inputs = read_json(pilot_inputs) if isinstance(pilot_inputs, (str, Path)) else deepcopy(pilot_inputs)
    halted = read_json(halted_operation / "pilot_observed_after_stop.json")[OPTION_F_PILOT]
    original_pilot = read_json(halted_operation / "pilot_before.json")[OPTION_F_PILOT]
    events = [json.loads(line) for line in (halted_operation / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
    old_by_id = {r["run_id"]: r for r in old_mapping}
    prepared = [e for e in events if e.get("event") == "prepared" and e.get("run_id") == OPTION_F_PILOT]
    if (len(prepared) != 1 or prepared[0]["old_name"] != originals[OPTION_F_PILOT]["name"]
            or prepared[0]["target_name"] != old_by_id[OPTION_F_PILOT]["proposed_name"]
            or prepared[0]["proof"] != original_pilot["proof"]
            or pilot_inputs.get("snapshot") != halted["snapshot"] or pilot_inputs.get("proof") != original_pilot["proof"]
            or pilot_inputs.get("snapshot") != current[OPTION_F_PILOT]):
        raise ValueError("The existing pilot cannot be reconciled with its original backup and durable journal")
    fields = data.get("presentation_fields", {})
    rows = [option_f_transition(originals[rid], current[rid], old_by_id[rid]["proposed_name"], fields.get(rid, {}), pilot_inputs)
            for rid in sorted(originals)]
    for row in rows:
        option_f_validate_row(originals[row["run_id"]], old_by_id[row["run_id"]], row)
    eligible = [r for r in rows if r["eligible"]]
    unmodified = [r for r in eligible if r["expected_action"] == "rename_after_approval"]
    preferred = ["0j5lif0p", "fy52r1ra", "d35111b4c294c078"]
    candidates = {r["run_id"]: r for r in unmodified}
    pilot_ids = [rid for rid in preferred if rid in candidates]
    for row in unmodified:
        if len(pilot_ids) >= 3:
            break
        if row["run_id"] not in pilot_ids:
            pilot_ids.append(row["run_id"])
    if len(pilot_ids) != 3:
        raise ValueError("Three eligible previously unmodified runs are required for a new pilot")
    folder.mkdir(parents=True, exist_ok=False)
    paths = list(original_audit / name for name in read_json(original_audit / "approval_manifest.json")["files"])
    paths += [original_audit / "approval_manifest.json", original_audit / "evidence_file_inventory.json",
              halted_operation / "journal.jsonl", halted_operation / "pilot_before.json", halted_operation / "pilot_observed_after_stop.json"]
    refs = [{"path": str(p.resolve()), "sha256": file_digest(p)} for p in dict.fromkeys(paths)]
    for original_file in read_json(original_audit / "evidence_file_inventory.json"):
        if file_digest(original_file["path"]) != original_file["sha256"]:
            raise ValueError("Original downloaded evidence changed")
        refs.append({"path": original_file["path"], "sha256": original_file["sha256"]})
    write_json(folder / "original_backup_references.json", {"original_audit_directory": str(original_audit.resolve()),
        "halted_operation_directory": str(halted_operation.resolve()),
        "original_approval_manifest_sha256": old_approval_sha, "files": refs,
        "baseline_policy": "Always the original pre-pilot backup; current inventory never replaces it"})
    write_json(folder / "current_remote_inventory.json", data)
    write_json(folder / "transition_mapping.json", rows)
    csv_rows = []
    for r in rows:
        csv_rows.append({"run_id": r["run_id"], "original_display_name": r["original_display_name"],
            "original_description_presence": r["original_description"]["presence"],
            "original_description_json": json.dumps(r["original_description"].get("value")) if r["original_description"]["presence"] == "present" else "MISSING",
            "current_display_name": r["current_display_name"], "current_description_presence": r["current_description"]["presence"],
            "current_description_json": json.dumps(r["current_description"].get("value")) if r["current_description"]["presence"] == "present" else "MISSING",
            "proposed_display_name": r["proposed_display_name"], "allowed_post_update_description_values": r["allowed_post_update_description_values"],
            "original_notes_presence": r["original_notes"]["presence"],
            "original_notes_json": json.dumps(r["original_notes"].get("value")) if r["original_notes"]["presence"] == "present" else "MISSING",
            "eligible": r["eligible"], "expected_action": r["expected_action"], "preservation_evidence": r["preservation_evidence"],
            "reason": r["reason"], "original_snapshot_sha256": r["original_snapshot_sha256"], "current_snapshot_sha256": r["current_snapshot_sha256"]})
    write_csv(folder / "transition_mapping.csv", csv_rows, list(csv_rows[0]))
    policy = {"policy_id": OPTION_F_POLICY, "status": "PROPOSED_REQUIRES_SEPARATE_EXPLICIT_APPROVAL",
        "allowed_mutable_fields": ["displayName", "description"], "snapshot_field_for_displayName": "name",
        "immutable_api_name_and_run_id": "Never changed", "strict_name_only_remains_default": True,
        "alias_claim": False, "description_unchanged_claim": "Only when the exact observed value is unchanged; otherwise log an intentional permitted transition",
        "required_activation_flag": "--option-f", "required_approval": "Exact SHA256 of this separate approval_manifest.json",
        "description_rule": "Nonempty original description must equal original name. Post-update description must be exactly original or proposed name. No other value allowed.",
        "independent_missing_null_empty_descriptions": "Excluded and protected", "notes_and_all_scientific_metadata": "Exact preservation",
        "sdk_method": "Assign run.name only and call supported Public Run.update; do not set description or notes; validate both allowed outcomes",
        "rollback_authorization": "Not granted by forward Option F policy; separate exact recovery review required"}
    write_json(folder / "option_f_policy.json", policy)
    reconciliation = {"run_id": OPTION_F_PILOT, "original_snapshot": originals[OPTION_F_PILOT],
        "recorded_halted_snapshot": halted["snapshot"], "current_snapshot": current[OPTION_F_PILOT],
        "original_fingerprint_proof": original_pilot["proof"], "current_fingerprint_proof": pilot_inputs["proof"],
        "read_only_checks_passed": pilot_inputs["snapshot"] == halted["snapshot"] and pilot_inputs["proof"] == original_pilot["proof"],
        "eligible_for_reconciliation_pending_approval": next(r["eligible"] for r in rows if r["run_id"] == OPTION_F_PILOT),
        "classified_as_verified_under_option_f": False, "mutate_or_repeat_prior_pilot": False,
        "reason": "New policy must receive explicit approval, then fresh metadata and deep fingerprints must pass before verified classification"}
    write_json(folder / "existing_pilot_reconciliation.json", reconciliation)
    write_json(folder / "eligibility_report.json", {"total": len(rows), "eligible": len(eligible), "excluded": len(rows) - len(eligible),
        "already_renamed_pending_approval": sum(r["expected_action"] == "reconcile_existing_pilot_after_approval" for r in rows),
        "unmodified_pending_updates": len(unmodified), "excluded_runs": [r for r in rows if not r["eligible"]], "remote_mutations": 0})
    write_json(folder / "preserved_names_comparison.json", {"original_name_proposals": len(rows), "changed_proposed_names": [],
        "all_proposed_names_match_previous_approved_scientific_labels": all(r["proposed_display_name"] == old_by_id[r["run_id"]]["proposed_name"] for r in rows)})
    write_json(folder / "controlled_pilot_plan.json", {"existing_pilot_reconcile_first": OPTION_F_PILOT, "new_pilot_run_ids": pilot_ids,
        "representatives": [{"run_id": rid, "experiment": old_by_id[rid]["experiment"], "tracking_unit": old_by_id[rid]["tracking_unit"]} for rid in pilot_ids],
        "pilot_count": 3, "previously_unmodified_only": True, "existing_reconciled_pilot_counts_toward_new_pilot": False,
        "continue_after_pilot_requires_all_three_verified": True, "default_max_new_writes_per_continuation": 100,
        "execution_requires_new_explicit_approval_and_writers_stopped_confirmation": True})
    write_json(folder / "source_fingerprints.json", {"source_revision": revision(), "utility_sha256": file_digest(__file__),
        "source_inventory": source_inventory(), "sdk_version": importlib.metadata.version("wandb"),
        "maintenance_review_sources": {name: file_digest(ROOT / name) for name in ("tests/test_organize_wandb_runs.py", "docs/wandb_run_organization.md")}})
    write_json(folder / "test_results.json", test_results)
    validation = {"total": len(rows), "original_description_exactly_original_name": sum(
        r["original_description"] == {"presence": "present", "value": r["original_display_name"]} for r in rows),
        "current_description_exactly_current_name": sum(
        r["current_description"] == {"presence": "present", "value": r["current_display_name"]} for r in rows),
        "allowed_sets_are_exact_original_or_proposed": True, "independent_descriptions_are_excluded": True,
        "alias_semantics_established": False, "description_transition_is_intentionally_proposed": True,
        "active_or_unknown_state_runs": sum(r["state"] != "finished" for r in current.values()),
        "remote_mutations_during_this_task": 0}
    write_json(folder / "description_transition_validation.json", validation)
    write_json(folder / "remaining_uncertainties.json", {
        "description_semantics": "Equality is observed, not proof of aliases or backend storage semantics; both exact allowed outcomes remain possible",
        "current_read_completed_at": data.get("read_completed_at"), "fresh_checks_required_at_execution": True,
        "deep_fingerprints_read_for_existing_pilot_only_during_this_preparation": True,
        "other_runs": "Current snapshot/config/summary/description/notes checked against original; deep history/artifact/file checks required before and after each future write",
        "no_atomic_compare_and_swap": True, "external_writers_must_remain_stopped": True,
        "sdk_can_resend_protected_metadata": "Supported Run.update is not a field-mask API; values must remain exact on readback",
        "not_exhaustively_verified": ["Full artifact payload bytes", "System-event histories", "Complete original hosted Colab Run All", "Shared workspace viewer access"],
        "separate_scientific_issues": "Original EXP02 Grid evidence gap and seven failed scientific configurations remain as reported; no scientific status or evidence changed",
        "execution_approval": "This bundle is only a proposal; no new pilot or reconciliation classification is executed"})
    previous_issues = original_audit / "separate_issues.json"
    if previous_issues.exists():
        write_json(folder / "unchanged_separate_issues.json", {"source": str(previous_issues.resolve()), "sha256": file_digest(previous_issues), "findings": read_json(previous_issues)})
    (folder / "REVIEW_NOTES.md").write_text(
        "# Option F review notes\n\nPreparation only; remote mutations: 0. No alias claim. No apply, rollback, workspace edits, experiments or sync.\n\n"
        f"Total runs: {len(rows)}; eligible presentation transitions: {len(eligible)}; unmodified pending updates: {len(unmodified)}; excluded: {len(rows) - len(eligible)}. "
        "All previously approved proposed names are preserved. Missing/null/empty/independent descriptions are protected and excluded by policy.\n\n"
        "000nbee1 remains already renamed under the earlier halted operation, not verified under Option F. Original backup and failed journal remain authoritative and untouched. "
        "Read-only current snapshot and original deep fingerprints match the recorded halted state. Reconciliation can only be classified after new explicit approval and fresh checks.\n\n"
        f"Three new previously unmodified representative pilots are pinned: {', '.join(pilot_ids)}. The existing pilot does not count toward them. "
        "Execution is a separate step: stop writers; verify new manifest/source/reference hashes; reconcile prior pilot read-only; mutate and verify each new pilot; "
        "continue in bounded batches only after all three pass. Any unexpected description or protected difference halts. No automatic rollback.\n\n"
        "The earlier approval cannot authorize this revised policy. Review exact transition_mapping.csv/json and the new approval_manifest.json. "
        "Current inventory is a dated observation, never a replacement original baseline. Remaining uncertainty and separate EXP02/failed-configuration/Colab issues are recorded in companion files.\n",
        encoding="utf-8")
    latest = ROOT / "reports/wandb_organization/LATEST_APPROVAL_CANDIDATE.json"
    if latest.exists():
        write_json(folder / "superseded_candidate_pointer.json", {"path": str(latest), "sha256": file_digest(latest), "previous_content": read_json(latest)})
    if preservation_checks is not None:
        write_json(folder / "preservation_checks.json", preservation_checks)
    (folder / "recovery_and_rollback_limitations.md").write_text(
        "# Recovery/rollback limits\n\nOption F is a forward presentation-transition proposal, not proof of alias semantics or a generic rollback exemption. "
        "Do not rewrite or mutate 000nbee1 merely to repeat a pilot. Reconcile it read-only after separate approval and exact checks. "
        "The old failed journal remains failed under its old policy. A new verified reconciliation, if later performed, belongs only to a new Option F journal.\n\n"
        "Automatic rollback is not authorized by this forward candidate. Original names/descriptions/backups remain available; a reverse operation needs an "
        "explicit separately reviewed exact transition and guard. Do not use a broad description-ignore rule. "
        "History proof covers unsampled default metric history, artifact references and run-file checksums; full payload bytes/system-event histories/public UI access are not exhaustively verified.\n",
        encoding="utf-8")
    (folder / "README.md").write_text(
        "# Option F — separate approval candidate\n\nStatus: PROPOSED; execution not authorized by generating this bundle. "
        f"Runs: {len(rows)}. Eligible: {len(eligible)}. Unmodified pending updates: {len(unmodified)}. "
        "The existing pilot is explicitly recorded as already renamed and reconcilable pending approval, not already verified. Remote mutations in planning: 0.\n\n"
        "Option F intentionally permits only the approved display name and one of two exact description values: original or proposed name. "
        "It does not assert an alias. Original independent/missing/null/empty descriptions do not qualify. Notes and every other protected snapshot field remain exact. "
        "The strict name-only default and its guard remain unchanged.\n\n"
        "Review transition_mapping.csv/json, option_f_policy.json, original_backup_references.json, existing_pilot_reconciliation.json, "
        "eligibility_report.json, test_results.json, source_fingerprints.json and controlled_pilot_plan.json. "
        "No original backup, manifest, journal or evidence file is overwritten.\n\n"
        "Only after separate approval: confirm all writers stopped; validate exact new manifest/source/ref hashes; reconcile 000nbee1 read-only; "
        "mutate and verify the three new unmodified representative pilots; continue bounded batches only after all three verify. "
        "Any unexpected description, notes/scientific metadata drift or fingerprint mismatch halts immediately. No automatic rollback.\n", encoding="utf-8")
    file_hashes = {p.name: file_digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
    manifest = {"schema": "TANGO-WANDB-OPTION-F-1", "policy_id": OPTION_F_POLICY, "target": TARGET,
        "created_at": now(), "status": "AWAITING_SEPARATE_EXPLICIT_OPTION_F_APPROVAL", "requires_explicit_activation": True,
        "original_baseline_approval_sha256": old_approval_sha, "files": file_hashes}
    write_json(folder / "approval_manifest.json", manifest)
    print(json.dumps({"candidate": str(folder), "eligible": len(eligible), "unmodified": len(unmodified),
        "new_pilots": pilot_ids, "approval_manifest_sha256": file_digest(folder / "approval_manifest.json"), "remote_mutations": 0}), flush=True)
    return manifest


def option_f_change_name(api, row, original, log, proof=None, *, option_f_enabled=False, policy_approved=False):
    """Future approved F writes only; exact reconstruction and no blind retry."""
    if not option_f_enabled or not policy_approved:
        raise ValueError("Explicit Option F activation and separate approval are required")
    if row.get("expected_action") != "rename_after_approval" or row.get("run_id") == OPTION_F_PILOT:
        raise ValueError("Existing pilot/excluded runs cannot enter the mutation path")
    rid, target = row["run_id"], row["proposed_display_name"]
    run = reread(api, rid)
    before, fields = option_f_observe(run)
    expected = target if before["name"] == target else original["name"]
    if not option_f_state_matches(original, before, row, expected, fields, option_f_enabled=True):
        raise RuntimeError("Concurrent or unapproved metadata change; halt")
    if before["name"] == target and proof is None:
        raise RuntimeError("Unjournaled target state; halt")
    before_proof = retry(lambda: deep_fingerprint(run))
    if proof is not None and before_proof != proof:
        raise RuntimeError("History/artifacts/files differ from this operation's prepared proof")
    run = reread(api, rid)
    if option_f_observe(run) != (before, fields):
        raise RuntimeError("Concurrent change during fingerprint read; halt before write")
    status = "already_verified"
    if before["name"] != target:
        log({"event": "prepared", "run_id": rid, "old_name": original["name"], "target_name": target,
             "original_snapshot_sha256": original["snapshot_sha256"], "proof": before_proof,
             "original_description": row["original_description"],
             "allowed_description_values": row["allowed_post_update_description_values"],
             "storage_id_pin": row["storage_id_pin"]})
        run.name = target
        try:
            run.update()  # Supported Public API; no setters for description/notes/config/summary.
        except Exception:
            # A lost response may follow a committed write. Read, never retry it.
            observed, _ = option_f_observe(reread(api, rid))
            if observed["name"] != target:
                raise
        status = "updated_verified"
    after_run = reread(api, rid)
    after, after_fields = option_f_observe(after_run)
    if not option_f_state_matches(original, after, row, target, after_fields, option_f_enabled=True):
        raise RuntimeError("Unexpected name/description or protected metadata change; halt immediately")
    if retry(lambda: deep_fingerprint(after_run)) != before_proof:
        raise RuntimeError("Post-update history/artifacts/files mismatch; halt immediately")
    if option_f_observe(reread(api, rid)) != (after, after_fields):
        raise RuntimeError("Concurrent metadata change during post-update fingerprint read")
    return {"status": status, "actual_description": after["description"],
            "description_outcome": "retained_original" if after["description"] == original["description"] else "changed_to_proposed_name",
            "proof": before_proof}


def option_f_reconcile_existing(api, original, row, reconciliation, *, option_f_enabled=False, policy_approved=False):
    """Reclassification after approval; never invokes an update or old rollback."""
    if not option_f_enabled or not policy_approved:
        raise ValueError("Existing pilot verification requires new explicit Option F approval")
    if row["run_id"] != OPTION_F_PILOT or row["expected_action"] != "reconcile_existing_pilot_after_approval":
        raise ValueError("Only the exact halted pilot is eligible for reconciliation")
    run = reread(api, OPTION_F_PILOT)
    observed, fields = option_f_observe(run)
    if (observed != reconciliation["recorded_halted_snapshot"]
            or not option_f_state_matches(original, observed, row, row["proposed_display_name"], fields, option_f_enabled=True)
            or retry(lambda: deep_fingerprint(run)) != reconciliation["original_fingerprint_proof"]
            or option_f_observe(reread(api, OPTION_F_PILOT)) != (observed, fields)):
        raise RuntimeError("Existing pilot no longer matches halted state and original fingerprint proof")
    return {"status": "reconciled_verified", "actual_description": observed["description"],
            "description_outcome": "retained_original" if observed["description"] == original["description"] else "changed_to_proposed_name",
            "proof": reconciliation["original_fingerprint_proof"], "counts_toward_new_pilot": False}


def option_f_live_inventory(api):
    api.flush()
    runs = api.runs(TARGET, per_page=100, order="+created_at", lazy=False)
    expected = retry(lambda: len(runs))
    observed = {}
    for run in runs:
        item, fields = option_f_observe(run)
        if item["run_id"] in observed:
            raise RuntimeError("Duplicate run in Option F inventory")
        observed[item["run_id"]] = (item, fields)
    if len(observed) != expected:
        raise RuntimeError("Incomplete Option F inventory")
    return observed


def option_f_maintenance(args, api=None):
    """Separate future execution route; never used by planning or strict default."""
    if not getattr(args, "option_f", False):
        raise ValueError("--option-f is required")
    if args.mode == "rollback":
        raise ValueError("Forward Option F approval does not authorize rollback; separate recovery review required")
    if args.mode not in {"apply", "verify"} or not args.audit or not args.output:
        raise ValueError("Option F execution requires apply/verify, --audit and a new --output journal")
    writing = args.mode == "apply"
    if writing and (not args.allow_mutations or not args.sessions_stopped):
        raise ValueError("New explicit approval, --allow-mutations and --sessions-stopped are required")
    if args.pilot_size != 3 or not 1 <= args.option_f_batch_size <= 100:
        raise ValueError("Option F requires three new pilots and continuation batches of 1..100")
    manifest, originals, rows, plan = load_option_f_approved(args.audit, args.approved_manifest_sha256, option_f_enabled=True)
    revised = "executable_revision" in manifest
    init_settings = sdk_init_settings(args)
    checkpoint = read_json(Path(args.audit) / "resume_checkpoint.json") if revised else None
    if revised and asdict(init_settings) != read_json(Path(args.audit) / "retry_settings.json"):
        raise ValueError("Runtime SDK retry settings differ from the approved executable candidate")
    if revised and (Path(args.output).resolve() != Path(checkpoint["operation_directory"]).resolve()
                    or writing and not args.continue_after_pilot):
        raise ValueError("Revised executable must resume the authoritative journal with --continue-after-pilot")
    folder, audit = Path(args.output).resolve(), Path(args.audit).resolve()
    latest_path = ROOT / "reports/wandb_organization/LATEST_APPROVAL_CANDIDATE.json"
    if writing and audit.is_relative_to(ROOT / "reports/wandb_organization"):
        latest = read_json(latest_path)
        if (Path(latest["audit_directory"]).resolve() != audit
                or latest["approval_manifest_sha256"] != args.approved_manifest_sha256
                or latest.get("policy_id") != OPTION_F_POLICY):
            raise ValueError("Only the latest separately approved Option F candidate may be used")
    refs = read_json(audit / "original_backup_references.json")
    protected_dirs = {audit, Path(refs["original_audit_directory"]).resolve()}
    protected_dirs.update(Path(ref["path"]).resolve().parent for ref in refs["files"])
    if any(folder.is_relative_to(p) for p in protected_dirs):
        raise ValueError("Operation output must not modify original evidence or approval bundles")
    identity = {"target": TARGET, "policy_id": OPTION_F_POLICY, "approval_manifest_sha256": args.approved_manifest_sha256}
    if (folder / "operation.json").exists():
        if read_json(folder / "operation.json") != identity and not revised:
            raise ValueError("Journal belongs to a different policy/approval; never reuse the halted journal")
    elif folder.exists() and any(folder.iterdir()):
        raise ValueError("A new empty operation directory is required")
    elif not writing:
        raise ValueError("Read-only verification requires an existing approved Option F operation")
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "operation.json").exists():
        write_json(folder / "operation.json", identity)
    journal = folder / "journal.jsonl"
    events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    indexed = {r["run_id"]: r for r in rows}
    prepared = {}
    for event in events:
        if event.get("event") == "prepared":
            rid = event["run_id"]
            row = indexed[rid]
            if (event.get("old_name") != originals[rid]["name"] or event.get("target_name") != row["proposed_display_name"]
                    or event.get("original_snapshot_sha256") != originals[rid]["snapshot_sha256"]
                    or event.get("original_description") != row["original_description"]
                    or event.get("allowed_description_values") != row["allowed_post_update_description_values"]
                    or event.get("storage_id_pin") != row["storage_id_pin"]
                    or row["expected_action"] != "rename_after_approval"):
                raise ValueError("Prepared journal differs from exact Option F mapping")
            prepared[rid] = event["proof"]
    pilot_ids = plan["new_pilot_run_ids"]
    successful = {e["run_id"] for e in events if e.get("event") == "result" and e.get("status") in {"updated_verified", "already_verified"}}
    if writing and args.continue_after_pilot and not set(pilot_ids) <= successful:
        raise ValueError("All three new pilots must have verified success records before continuation")
    if writing and revised:
        gates = [(i, e) for i, e in enumerate(events) if e.get("event") == "option_f_verification_completed"
                 and e.get("approval_manifest_sha256") == args.approved_manifest_sha256]
        invalidated = max((i for i, e in enumerate(events) if e.get("event") in {"prepared", "task_failed"}), default=-1)
        if not gates or gates[-1][0] <= invalidated:
            raise ValueError("A complete fresh verification gate under this executable approval is required")
        gate = gates[-1][1]
        gate_report = Path(gate["report"])
        if (not gate_report.resolve().is_relative_to(folder) or file_digest(gate_report) != gate["report_sha256"]
                or read_json(gate_report)["stopped_on_error"]):
            raise ValueError("Prior verification gate evidence is missing or changed")
    def log(event):
        payload = {"at": now(), "mode": args.mode, **event}
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        events.append(payload)
        if event.get("event") == "prepared":
            prepared[event["run_id"]] = event["proof"]
    if revised and not any(e.get("event") == "executable_approval_activated"
                           and e.get("approval_manifest_sha256") == args.approved_manifest_sha256 for e in events):
        log({"event": "executable_approval_activated", "approval_manifest_sha256": args.approved_manifest_sha256,
             "previous_manifest_sha256": checkpoint["previous_manifest_sha256"],
             "original_journal_prefix_sha256": checkpoint["journal_prefix_sha256"],
             "original_operation_identity_preserved": True})
    current = read_json(audit / "current_remote_inventory.json")
    planned = {r["run_id"]: r for r in current["runs"]}
    planned_fields = {rid: {key: value[key] for key in ("description", "notes", "storage_id")}
                      for rid, value in current["presentation_fields"].items()}
    out_of_policy = []
    def check_all(live):
        if set(live) != set(originals):
            out_of_policy.extend(sorted(set(live) ^ set(originals)))
            raise RuntimeError("Project run set changed; halt")
        mismatches = []
        for rid, (observed, fields) in live.items():
            row = indexed[rid]
            if observed["state"] != "finished":
                mismatches.append(rid)
            elif rid in prepared and observed["name"] == row["proposed_display_name"]:
                if not option_f_state_matches(originals[rid], observed, row, row["proposed_display_name"], fields, option_f_enabled=True):
                    mismatches.append(rid)
            elif (observed, fields) != (planned[rid], planned_fields[rid]):
                mismatches.append(rid)
        if mismatches:
            out_of_policy.extend(mismatches)
            raise RuntimeError("Protected/current metadata differs from approved planning state")
    report = folder / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report.mkdir(exist_ok=False)
    output, stopped, active_run_id = [], False, None
    try:
        api = api or connect(args.entity, args.project, init_settings=init_settings,
                             init_log=lambda event: log({"event": "sdk_initialization", **event}))
        check_all(option_f_live_inventory(api))
        active_run_id = OPTION_F_PILOT
        existing = indexed[OPTION_F_PILOT]
        reconciliation = read_json(audit / "existing_pilot_reconciliation.json")
        if not existing["eligible"]:
            raise RuntimeError("Existing pilot cannot be reconciled under this candidate")
        result = option_f_reconcile_existing(api, originals[OPTION_F_PILOT], existing, reconciliation,
                                            option_f_enabled=True, policy_approved=writing or any(e.get("status") == "reconciled_verified" for e in events))
        log({"event": "result", "run_id": OPTION_F_PILOT, **result})
        output.append({"run_id": OPTION_F_PILOT, **result})
        # Revalidate every prepared target, including all three pilots before continuation.
        for rid, proof in list(prepared.items()):
            active_run_id = rid
            run = reread(api, rid)
            observed, fields = option_f_observe(run)
            if observed["name"] == indexed[rid]["proposed_display_name"]:
                if (not option_f_state_matches(originals[rid], observed, indexed[rid], indexed[rid]["proposed_display_name"], fields, option_f_enabled=True)
                        or retry(lambda: deep_fingerprint(run)) != proof):
                    raise RuntimeError("Previously prepared target no longer passes preservation checks")
            elif rid in successful or not writing:
                raise RuntimeError("A previously verified target is no longer at its approved state")
        if writing and args.continue_after_pilot and not set(pilot_ids) <= set(prepared):
            raise RuntimeError("Three new prepared and verified pilot proofs are required")
        selected = (pilot_ids if not args.continue_after_pilot else
                    [r["run_id"] for r in rows if r["eligible"] and r["expected_action"] == "rename_after_approval" and r["run_id"] not in successful][:args.option_f_batch_size])
        if not writing:
            selected = list(prepared)
        for rid in selected:
            active_run_id = rid
            result = option_f_change_name(api, indexed[rid], originals[rid], log, prepared.get(rid),
                                          option_f_enabled=True, policy_approved=True) if writing else {
                "status": "verified", "proof": prepared[rid],
                "actual_description": option_f_observe(reread(api, rid))[0]["description"]}
            log({"event": "result", "run_id": rid, **result})
            output.append({"run_id": rid, **result})
        active_run_id = None
        check_all(option_f_live_inventory(api))
        # Full metric-history/reference verification for all targets of this operation.
        for rid, proof in list(prepared.items()):
            active_run_id = rid
            run = reread(api, rid)
            observed, fields = option_f_observe(run)
            if (not option_f_state_matches(originals[rid], observed, indexed[rid], indexed[rid]["proposed_display_name"], fields, option_f_enabled=True)
                    or retry(lambda: deep_fingerprint(run)) != proof):
                raise RuntimeError("Final protected target verification failed")
        final = option_f_live_inventory(api)
        active_run_id = None
        check_all(final)
        write_csv(report / "final_run_index.csv", [item for item, _ in final.values()], ["run_id", "run_url", "name", "description", "state", "group", "tags"])
    except Exception as error:
        stopped = True
        log({"event": "task_failed", "run_id": active_run_id, "error_type": type(error).__name__,
             "sanitized_diagnostic": initialization_failure(error), "out_of_policy_run_ids": sorted(set(out_of_policy))})
        output.append({"run_id": active_run_id, "status": "failed_" + type(error).__name__})
    done = {r["run_id"] for r in output if r["status"] in {"updated_verified", "already_verified", "reconciled_verified", "verified"}}
    write_json(report / "option_f_report.json", {"policy_id": OPTION_F_POLICY, "mode": args.mode, "results": output,
        "stopped_on_error": stopped, "out_of_policy_run_ids": sorted(set(out_of_policy)),
        "remaining_run_ids": [r["run_id"] for r in rows if r["eligible"] and r["run_id"] not in done and r["run_id"] not in successful],
        "existing_pilot_counts_toward_new_pilot": False, "rollback_authorized": False,
        "limitations": "No atomic compare-and-swap; external writers must remain stopped. Default metric history/reference hashes are checked, not full artifact payloads or system events."})
    if not stopped:
        log({"event": "option_f_verification_completed", "approval_manifest_sha256": args.approved_manifest_sha256,
             "report": str((report / "option_f_report.json").resolve()),
             "report_sha256": file_digest(report / "option_f_report.json"), "run_count": len(final)})
    return 1 if stopped else 0


def deep_fingerprint(run):
    """Read unsampled default history and all artifact/file references, no downloads."""
    history_hash = hashlib.sha256()
    history_count = 0
    for row in run.scan_history(page_size=1000):
        history_hash.update((digest(row) + "\n").encode())
        history_count += 1
    artifacts = {}
    for kind, iterator in (("logged", run.logged_artifacts()), ("used", run.used_artifacts())):
        artifacts[kind] = sorted(
            [{"id": a.id, "name": a.name, "digest": a.digest} for a in iterator],
            key=lambda a: a["id"])
    files = sorted([{"name": f.name, "md5": f.md5, "size": f.size} for f in run.files()],
                   key=lambda f: f["name"])
    return {"history_rows": history_count, "history_sha256": history_hash.hexdigest(),
            "artifact_references_sha256": digest(artifacts), "files_sha256": digest(files)}


def reread(api, run_id):
    api.flush()
    return retry(lambda: api.run(TARGET + "/" + run_id))


def change_name(api, row, baseline, expected_name, target_name, log, proof=None):
    """One supported Public API update, immediate readback and preservation checks.

    Never retry a write blindly. A lost response is reconciled by reading state;
    the next invocation can safely resume from the durable prepared journal.
    """
    run = reread(api, row["run_id"])
    current = snapshot(run)
    if current["state"] not in TERMINAL:
        raise RuntimeError("Run is active or its state cannot be verified")
    if not same_protected(baseline, current):
        return "skipped_concurrent_change"
    if current["name"] == target_name:
        if proof is None:
            return "skipped_unjournaled_target_name"
        if retry(lambda: deep_fingerprint(run)) != proof:
            raise RuntimeError("Protected history/artifacts/files differ from prepared journal")
        return "already_verified"
    if current["name"] != expected_name:
        return "skipped_concurrent_change"
    before_proof = retry(lambda: deep_fingerprint(run))
    if proof is not None and before_proof != proof:
        raise RuntimeError("Protected history/artifacts/files changed since prior maintenance")
    # Refresh after the potentially long history read, before transmitting metadata.
    run = reread(api, row["run_id"])
    if snapshot(run) != current:
        return "skipped_concurrent_change"
    log({"event": "prepared", "run_id": row["run_id"], "old_name": expected_name,
         "target_name": target_name, "proof": before_proof})
    run.name = target_name
    try:
        run.update()
    except Exception:
        # An update may have reached the server despite a lost response.
        observed = snapshot(reread(api, row["run_id"]))
        if observed["name"] != target_name:
            raise
    after_run = reread(api, row["run_id"])
    after = snapshot(after_run)
    if after["name"] != target_name or not same_protected(current, after):
        raise RuntimeError("Post-update name or protected metadata mismatch; stop immediately")
    if retry(lambda: deep_fingerprint(after_run)) != before_proof:
        raise RuntimeError("Post-update history/artifacts/files mismatch; stop immediately")
    return "updated_verified"


def maintenance(args, api=None):
    """Apply/verify/rollback a frozen audit, with durable incremental progress."""
    if not args.audit:
        raise ValueError("--audit is required")
    backup, originals, rows = load_approved(args.audit, args.approved_manifest_sha256)
    writing = args.mode in {"apply", "rollback"}
    latest_path = ROOT / "reports/wandb_organization/LATEST_APPROVAL_CANDIDATE.json"
    if writing and latest_path.exists() and Path(args.audit).resolve().is_relative_to(ROOT / "reports/wandb_organization"):
        latest = read_json(latest_path)
        if (Path(latest["audit_directory"]).resolve() != Path(args.audit).resolve()
                or latest["approval_manifest_sha256"] != args.approved_manifest_sha256):
            raise ValueError("This audit was superseded; only the latest review candidate can be approved")
    if writing and (not args.allow_mutations or not args.sessions_stopped):
        raise ValueError("Writes require --allow-mutations and --sessions-stopped")
    if writing and revision() != backup["source_revision"]:
        raise ValueError("Source revision differs from the reviewed audit")
    if writing and file_digest(__file__) != backup["utility_sha256"]:
        raise ValueError("Utility changed since audit; produce and approve a fresh dry run")
    if writing and source_inventory() != backup["source_inventory"]:
        raise ValueError("Scientific/setup source bytes differ from the reviewed audit")
    if args.pilot_size < 1:
        raise ValueError("Pilot size must be positive")
    if not args.output:
        raise ValueError("--output is required for a durable maintenance journal")
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    identity = {"target": TARGET, "approval_manifest_sha256": args.approved_manifest_sha256}
    if (folder / "operation.json").exists():
        if read_json(folder / "operation.json") != identity:
            raise ValueError("Output journal belongs to a different approved audit")
    else:
        write_json(folder / "operation.json", identity)
    journal_path = folder / "journal.jsonl"
    events = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()] if journal_path.exists() else []
    if writing and args.continue_after_pilot:
        pilot_done = {e["run_id"] for e in events if e.get("mode") == args.mode
                      and e.get("status") in {"updated_verified", "already_verified"}}
        if len(pilot_done) < args.pilot_size:
            raise ValueError("A verified pilot in this journal is required before continuation")
    def log(event):
        payload = {"at": now(), "mode": args.mode, **event}
        with journal_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    api = api or connect(args.entity, args.project, init_settings=sdk_init_settings(args))
    live = inventory(api)
    if set(originals) != {r["run_id"] for r in live}:
        raise RuntimeError("Project run set changed since the audit")
    if writing and any(r["state"] not in TERMINAL for r in live):
        raise RuntimeError("An active or unknown run blocks all remote writes")
    report_dir = folder / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report_dir.mkdir(exist_ok=False)
    candidates = [r for r in rows if r["action"] == "rename"]
    if args.mode == "rollback":
        # Only journaled writes from this operation can be rolled back.
        touched = {e["run_id"] for e in events if e.get("mode") == "apply" and e.get("event") == "prepared"}
        candidates = [r for r in candidates if r["run_id"] in touched]
    successes, output, stop = 0, [], False
    try:
        for index, row in enumerate(candidates):
            run_id = row["run_id"]
            status = "not_processed"
            proof_events = [e for e in events if e.get("run_id") == run_id and e.get("event") == "prepared"]
            proof = proof_events[-1]["proof"] if proof_events else None
            if stop or (writing and not args.continue_after_pilot and successes >= args.pilot_size):
                output.append({"run_id": run_id, "status": status})
                continue
            try:
                if args.mode == "verify":
                    run = reread(api, run_id)
                    current = snapshot(run)
                    expected_verified_name = proof_events[-1]["target_name"] if proof_events else row["proposed_name"]
                    verified = (current["name"] == expected_verified_name and
                                same_protected(originals[run_id], current) and proof is not None and
                                retry(lambda: deep_fingerprint(run)) == proof)
                    status = "verified" if verified else "not_verified"
                else:
                    expected, target = (row["old_name"], row["proposed_name"]) if args.mode == "apply" else (row["proposed_name"], row["old_name"])
                    status = change_name(api, row, originals[run_id], expected, target, log, proof)
                if status in {"updated_verified", "already_verified"}:
                    successes += 1
                log({"event": "result", "run_id": run_id, "status": status})
            except Exception as error:
                status = "failed_" + type(error).__name__
                log({"event": "result", "run_id": run_id, "status": status})
                stop = True
            output.append({"run_id": run_id, "status": status})
            print(f"{index + 1}/{len(candidates)} {run_id} {status}", flush=True)
        final_inventory = inventory(api)
        if set(originals) != {r["run_id"] for r in final_inventory}:
            stop = True
        # Check every run, including skipped/unapproved runs, for out-of-scope changes.
        final_by_id = {r["run_id"]: r for r in final_inventory}
        untouched = []
        latest_events = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()] if journal_path.exists() else []
        recorded_targets = {event["run_id"]: event["target_name"] for event in latest_events if event.get("event") == "prepared"}
        for run_id, original in originals.items():
            current = final_by_id.get(run_id)
            allowed_names = {original["name"]}
            if run_id in recorded_targets:
                allowed_names.add(recorded_targets[run_id])
            if current is None or not same_protected(original, current) or current["name"] not in allowed_names:
                untouched.append(run_id)
        if untouched:
            stop = True
        write_json(report_dir / "apply_report.json", {"mode": args.mode, "results": output,
                   "stopped_on_error": stop, "protected_metadata_mismatches": untouched})
        write_csv(report_dir / "apply_report.csv", output, ["run_id", "status"])
        write_csv(report_dir / "final_run_index.csv", final_inventory, ["run_id", "run_url", "name", "state", "group", "tags"])
        write_json(report_dir / "rollback_mapping.json", [{"run_id": r["run_id"], "original_name": r["old_name"],
                   "approved_name": r["proposed_name"]} for r in candidates])
        (report_dir / "verification_report.md").write_text(
            f"# Maintenance verification\n\nMode: {args.mode}\n\nCounts: {dict(Counter(r['status'] for r in output))}\n\n"
            f"Run set unchanged: {set(originals) == set(final_by_id)}. Protected metadata mismatches: {len(untouched)}.\n\n"
            "Per-run verified statuses include unsampled default metric history, artifact references and file checksums. "
            "Artifact payload bytes and system event histories were not downloaded or compared. "
            "This cannot exclude an external concurrent writer. The Public API has no atomic compare-and-swap.\n",
            encoding="utf-8")
    except Exception as error:
        log({"event": "task_failed", "error_type": type(error).__name__})
        write_json(report_dir / "interrupted_report.json", {"completed_results": output,
                   "unprocessed_run_ids": [r["run_id"] for r in candidates if r["run_id"] not in {x["run_id"] for x in output}],
                   "error_type": type(error).__name__, "journal": str(journal_path)})
        raise
    return 1 if stop or any(r["status"] == "not_verified" for r in output) else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["inventory", "dry-run", "plan-option-f", "plan-option-f-retry", "apply", "verify", "rollback"], default="dry-run")
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--from-inventory", type=Path, help="Read an existing complete inventory locally; remote only if supplementing producer files")
    parser.add_argument("--read-execution-metadata", action="store_true", help="Supplement inventory using existing producer files; read-only")
    parser.add_argument("--execution-cache", type=Path)
    parser.add_argument("--metadata-limit", type=int, help="Bound a provenance probe, not the project inventory")
    parser.add_argument("--allow-mutations", action="store_true")
    parser.add_argument("--approved-manifest-sha256")
    parser.add_argument("--pilot-size", type=int, default=3)
    parser.add_argument("--continue-after-pilot", action="store_true")
    parser.add_argument("--sessions-stopped", action="store_true")
    parser.add_argument("--option-f", action="store_true", help="Separate two-field policy; requires its own approved manifest")
    parser.add_argument("--option-f-batch-size", type=int, default=100, help="Future approved continuation: 1..100 new writes")
    for name, default in asdict(SDKInitRetry()).items():
        parser.add_argument("--sdk-init-" + name.replace("_", "-"), type=int if name in {"attempts", "request_timeout"} else float,
                            default=default, help="Bounded SDK initialization setting; pinned in revised Option F approval")
    parser.add_argument("--previous-manifest-sha256")
    parser.add_argument("--previous-utility", type=Path, help="Exact archived prior executable; never executed")
    parser.add_argument("--original-audit", type=Path)
    parser.add_argument("--halted-operation", type=Path)
    parser.add_argument("--pilot-reconciliation-input", type=Path)
    parser.add_argument("--test-results", type=Path)
    parser.add_argument("--preservation-checks", type=Path)
    parser.add_argument("--producer-evidence", nargs="+", type=Path, help="Original EXP03 ZIP/JSON downloads, read only and never extracted")
    parser.add_argument("--previous-audit", type=Path, help="Sealed prior candidate whose existing proposed names must be compared")
    parser.add_argument("--allow-exp03-scope-unknown", action="store_true", help="Display fallback only; never a scientific scope")
    args = parser.parse_args(argv)
    validate_identity(args.entity, args.project)
    if args.mode == "plan-option-f-retry":
        if args.allow_mutations or not args.option_f:
            raise ValueError("Retry candidate planning is read-only and requires --option-f")
        if not all((args.output, args.previous_audit, args.previous_manifest_sha256, args.halted_operation,
                    args.previous_utility, args.test_results)):
            raise ValueError("Retry candidate planning requires previous audit/hash/archive, authoritative operation and tests")
        sha = prepare_option_f_retry_candidate(args.output, args.previous_audit, args.previous_manifest_sha256,
            args.halted_operation, args.previous_utility, read_json(args.test_results), sdk_init_settings(args))
        print(json.dumps({"candidate": str(args.output.resolve()), "approval_manifest_sha256": sha,
                          "status": "AWAITING_EXPLICIT_REVISED_EXECUTABLE_APPROVAL"}), flush=True)
        return 0
    if args.mode == "plan-option-f":
        if args.allow_mutations or not args.option_f:
            raise ValueError("Planning is read-only and requires explicit --option-f")
        if not all((args.output, args.original_audit, args.halted_operation, args.from_inventory, args.pilot_reconciliation_input, args.test_results)):
            raise ValueError("Planning requires output, original audit, halted operation, current inventory, pilot input and test results")
        results = read_json(args.test_results)
        if results.get("status") != "passed":
            raise ValueError("Passing maintenance tests are required before sealing a candidate")
        prepare_option_f_candidate(args.output, args.original_audit, args.halted_operation, args.from_inventory,
                                   args.pilot_reconciliation_input, results,
                                   read_json(args.preservation_checks) if args.preservation_checks else None)
        return 0
    if args.mode in {"apply", "rollback", "verify"}:
        return option_f_maintenance(args) if args.option_f else maintenance(args)
    if args.option_f:
        raise ValueError("Use plan-option-f for Option F review preparation")
    if args.from_inventory:
        saved = read_json(args.from_inventory)
        if saved.get("target") != TARGET or saved.get("complete") is not True:
            raise ValueError("An exact, complete target inventory is required")
        records = saved["runs"]
    else:
        api = connect(args.entity, args.project, init_settings=sdk_init_settings(args))
        records = inventory(api)
    folder = args.output or ROOT / "reports" / "wandb_organization" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    local = read_json(args.evidence) if args.evidence else collect_local_evidence(records)
    remote_evidence = {}
    if args.read_execution_metadata:
        if not args.execution_cache:
            raise ValueError("An ignored --execution-cache directory is required")
        api = connect(args.entity, args.project, init_settings=sdk_init_settings(args))
        remote_evidence = collect_execution_evidence(api, records, args.execution_cache, args.metadata_limit)
    elif args.execution_cache:
        for record in records:
            path = args.execution_cache / (record["run_id"] + ".json")
            if path.exists():
                remote_evidence[record["run_id"]] = read_json(path)
    for run_id, item in remote_evidence.items():
        previous = local.get(run_id, {})
        if item.get("config_sha256") != next(r["config_sha256"] for r in records if r["run_id"] == run_id):
            raise ValueError("Cached producer evidence config mismatch")
        for key in ("scope", "stage", "experiment"):
            choose([previous.get(key), item.get(key)], key)
        local[run_id] = {**previous, **item, "sources": previous.get("sources", []) + item.get("sources", [])}
    exp03_review = None
    if args.producer_evidence or args.allow_exp03_scope_unknown:
        if not args.previous_audit:
            raise ValueError("EXP03 scope review requires --previous-audit")
        previous_sha = file_digest(args.previous_audit / "approval_manifest.json")
        _, _, previous_rows = load_approved(args.previous_audit, previous_sha)
        previous_inventory = read_json(args.previous_audit / "remote_inventory.json")
        target_ids = [r["run_id"] for r in previous_rows if r["experiment"] == "EXP03" and (
            r["action"] == "unresolved" or r.get("scope_provenance_status") in {"unresolved", "conflicting_evidence"})]
        recovery = recover_exp03_scopes(records, args.producer_evidence or [], target_ids, local)
        for rid, item in recovery["evidence"].items():
            previous = local.get(rid, {})
            try:
                choose([previous.get("scope"), item.get("scope")], "scope")
            except ValueError:
                item = {**item, "scope_recovery_conflicts": ["Conflicting existing and downloaded producer scopes"]}
                item.pop("scope", None)
            local[rid] = {**previous, **item, "sources": previous.get("sources", []) + item.get("sources", [])}
        exp03_review = {"recovery": recovery, "previous_rows": previous_rows, "previous_inventory": previous_inventory,
                        "previous_audit": str(args.previous_audit.resolve()), "previous_manifest_sha256": previous_sha}
    origin = None
    if args.from_inventory:
        origin = {"read_completed_at": saved.get("inventory_origin", {}).get("read_completed_at", saved["created_at"]),
                  "source": str(args.from_inventory), "sha256": file_digest(args.from_inventory)}
    emit_audit(folder, records, local, origin, args.allow_exp03_scope_unknown, exp03_review)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # SDK exception messages may contain request bodies or credentials.
        print(f"Maintenance stopped: {type(error).__name__}. No further requests will be made.", file=sys.stderr)
        print("Location: " + " > ".join(f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                                        for f in traceback.extract_tb(error.__traceback__)), file=sys.stderr)
        raise SystemExit(1)
