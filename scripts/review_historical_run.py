"""Read-only historical artifact review with explicit, verified producer identity."""
import argparse
import json
from pathlib import Path
from src.provenance import review_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True); parser.add_argument("--source", required=True)
    args = parser.parse_args()
    print(json.dumps(review_run(Path(args.run), Path(args.source)), ensure_ascii=False, indent=2))
