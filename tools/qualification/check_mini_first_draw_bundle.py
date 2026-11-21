# SPDX-License-Identifier: MIT
"""Check that the first-draw readers selected by a Mini plan work in isolation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def check(plan_path):
    repo = Path(__file__).resolve().parents[2]
    plan = json.loads(plan_path.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("sampling_initial_anchor_reader.py", "sampling_trace_reader.py"):
            source = (repo / plan["local_inputs"][name]).resolve()
            source.relative_to(repo)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    check(parser.parse_args().plan)
