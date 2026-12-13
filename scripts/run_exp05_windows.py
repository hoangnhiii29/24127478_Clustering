"""Run EXP05 with bounded retries for transient Windows file-sharing conflicts.

The numerical source/configuration and checkpoint format are unchanged. Readers
and antivirus scanners can briefly hold a destination file without delete-share
access, causing os.replace to raise WinError 5/32 inside a writable workspace.
Retries apply only to that atomic filesystem operation; persistent errors still
propagate. Use the same CLI arguments as experiments.exp05_ablation.
"""

import os
import time


def main():
    """Retry only atomic replacement, never a clustering operation or score."""
    original_replace = os.replace

    def replace_with_retry(source,destination,*args,**kwargs):
        for attempt in range(9):
            try:
                return original_replace(source,destination,*args,**kwargs)
            except PermissionError as error:
                if os.name != "nt" or getattr(error,"winerror",None) not in (5,32) or attempt == 8:
                    raise
                time.sleep(min(.025 * 2**attempt,.5))

    os.replace = replace_with_retry
    try:
        from experiments.exp05_ablation import main as run
        return run()
    finally:
        os.replace = original_replace


if __name__ == "__main__":
    raise SystemExit(main())
