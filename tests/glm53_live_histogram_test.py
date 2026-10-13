#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check aggregation and rejection of malformed live-tile trace lines."""

import importlib.util
import json
from pathlib import Path
import sys


def main():
    spec = importlib.util.spec_from_file_location("histogram", Path(sys.argv[1]))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [
        {"event": "glm53_iq2_live_histogram", "tokens": 2048,
         "experts": 5, "pair_tile": 128, "tasks": 5,
         "live_tiles": [1, 2, 0, 0, 1, 0, 0, 0, 2]},
        {"event": "glm53_iq2_live_histogram", "tokens": 2048,
         "experts": 5, "pair_tile": 128, "tasks": 2,
         "live_tiles": [3, 0, 0, 0, 1, 0, 1, 0, 0]},
    ]
    raw = b"unrelated stderr\n" + b"\n".join(
        json.dumps(row, separators=(",", ":")).encode() for row in rows) + b"\n"
    result = module.summarize(raw)
    assert result["calls"] == 2
    assert result["tasks"] == 7
    assert result["kyojin_6_7_8_tasks"] == 3
    assert result["kyojin_6_7_8_task_fraction"] == 3 / 7
    broken = dict(rows[0], tasks=6)
    for bad in (json.dumps(broken, separators=(",", ":")).encode() + b"\n",
                b"unrelated stderr\n"):
        try:
            module.summarize(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Malformed or absent histogram was accepted")
    print("GLM IQ2 live histogram aggregation and validation pass")


if __name__ == "__main__":
    main()
