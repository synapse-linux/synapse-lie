#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile only the generated Q4 seed branch against simulated per-row outcomes."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


def fixture(engine, library):
    here = Path(__file__).resolve().parent
    root = here.parents[3]
    path = root/"adapters/gufo-state/qwen-mtp-q4-seed-peers-edits.json"
    edit, = json.loads(path.read_bytes())["edits"]
    text = engine.read_text()
    if text.count(edit["new"]) != 1 or edit["old"] in text:
        raise ValueError("unrecognized adapter")
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        (out/"adapter.inc").write_text(edit["new"])
        executable = out/"seed-fixture"
        subprocess.run(["c++", "-std=c++20", "-g", "-O1", "-fsanitize=address,undefined",
                        "-I", root/"include", "-I", out, here/"seed-fixture.cpp", library,
                        "-o", executable], check=True)
        for switch in ("off", "on"):
            subprocess.run([executable, switch], check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", type=Path)
    cli.add_argument("library", type=Path)
    args = cli.parse_args()
    fixture(args.engine, args.library)
