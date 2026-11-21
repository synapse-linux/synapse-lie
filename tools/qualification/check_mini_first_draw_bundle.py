# SPDX-License-Identifier: MIT
"""Select a matching pair of first-draw readers or check an existing Mini plan."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[2]
READERS = ("sampling_initial_anchor_reader.py", "sampling_trace_reader.py")


def check_inputs(plan):
    with tempfile.TemporaryDirectory() as tmp:
        for name in READERS:
            source = (REPO / plan["local_inputs"][name]).resolve()
            source.relative_to(REPO)
            data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != plan["staged_sha256"][name]:
                raise ValueError(f"Planned module hash mismatch for {name}")
            (Path(tmp) / name).write_bytes(data)
        # Isolated mode keeps a checkout or PYTHONPATH from supplying a missing import.
        subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c",
             "import sys; sys.path.insert(0, sys.argv[1]); "
             "from sampling_initial_anchor_reader import read", tmp],
            check=True,
        )


def check(plan_path):
    check_inputs(json.loads(plan_path.read_bytes()))


def current_inputs():
    local = {name: str(Path(__file__).with_name(name).resolve().relative_to(REPO)) for name in READERS}
    bundle = {
        "local_inputs": local,
        "staged_sha256": {name: hashlib.sha256((REPO / path).read_bytes()).hexdigest()
                          for name, path in local.items()},
    }
    check_inputs(bundle)
    return bundle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("plan", type=Path, nargs="?")
    source.add_argument("--current-inputs", action="store_true",
                        help="Print both verified reader paths and hashes for a new plan")
    args = parser.parse_args()
    if args.current_inputs:
        print(json.dumps(current_inputs(), indent=2, sort_keys=True))
    else:
        check(args.plan)
