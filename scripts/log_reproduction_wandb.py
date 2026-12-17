"""Track saved experiment rows in W&B without recomputing or uploading datasets."""

import argparse
import json
import os
from pathlib import Path

from src.experiment_store import ROOT, digest_file, save_json, utc_now, validate_run
from src.wandb_tracking import FRESH_PROJECT, historical_review, init_wandb_run, run_mode, tracking_metadata


def main(argv=None):
    """Create one grouped W&B run per validated local experiment manifest.

    Tables retain all statuses and raw scores. Offline is the default and needs
    no credentials; online requires an explicit project. No source, raw feature
    arrays, labels, credentials or files are uploaded by this script.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--mode", choices=["offline","online","disabled"], default="offline")
    parser.add_argument("--project")
    parser.add_argument("--entity")
    parser.add_argument("--tracking-output", type=Path, help="New tracking-only directory; never overwrite existing tracking evidence")
    args = parser.parse_args(argv)
    if historical_review():
        raise ValueError("Historical review cannot export W&B runs")
    if args.mode == "online" and not args.project:
        parser.error("Online tracking requires --project")
    folder = (args.tracking_output or ROOT / "results" / "reproduction_tracking" / (str(__import__("time").time_ns()) + "_" + str(os.getpid()))).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    for name in ("WANDB_CONFIG_DIR","WANDB_CACHE_DIR","WANDB_DATA_DIR"):
        target = folder / name.lower()
        target.mkdir(exist_ok=True)
        os.environ.setdefault(name,str(target))
    import wandb
    fields = ["experiment","dataset","algorithm","variant","parameters","seed",
              "ARI","NMI","ACC","runtime_seconds","n_predicted_clusters","n_modes",
              "status","dataset_checksum","implementation_version","config_id",
              "error_type","error_message"]
    for output in args.outputs:
        if not output.is_absolute():
            output = ROOT / output
        validation = validate_run(output)
        if not validation["valid"]:
            raise ValueError(f"Refusing stale or corrupt results: {output}: {validation['errors']}")
        manifest = json.loads((output/"manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads((output/"configurations"/(cid+".json")).read_text(encoding="utf-8"))
                for cid in manifest["active_configuration_ids"]]
        metadata = tracking_metadata(manifest["experiment"], manifest["execution_mode"],
            stage=manifest["stage"], identity=digest_file(output / "manifest.json"),
            run_label=output.name, purpose="result-export")
        with init_wandb_run(project=args.project or FRESH_PROJECT,entity=args.entity,
                **metadata.init_kwargs(),mode=args.mode,dir=str(folder),config={
                    "experiment":manifest["experiment"],"execution_mode":manifest["execution_mode"],
                    "stage":manifest["stage"],"seed":manifest["seed"],
                    "implementation_version":manifest["implementation"]["sha256"],
                    "environment":manifest["environment"],
                    "manifest_sha256":digest_file(output/"manifest.json")},
                settings=wandb.Settings(init_timeout=30)) as run:
            table_data = []
            for row in rows:
                table_data.append([json.dumps(row.get(field),sort_keys=True) if isinstance(row.get(field),(dict,list))
                                   else row.get(field) for field in fields])
            run.log({"configurations":wandb.Table(columns=fields,data=table_data)})
            run.summary.update({"reproduction_status":manifest["reproduction_status"],
                **{f"count_{status}":count for status,count in manifest["status_counts"].items()}})
            record = {"experiment":manifest["experiment"],"source_output":output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else str(output),
                "mode":run_mode(run,args.mode),"run_id":run.id,"run_directory":Path(run.dir).relative_to(folder).as_posix(), "tracking_root":str(folder),
                "logged_rows":len(rows),"manifest_sha256":digest_file(output/"manifest.json"),
                "timestamp":utc_now(),"raw_data_uploaded":False}
        save_json(folder/(output.name+"_tracking.json"),record)
        print(json.dumps(record),flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
