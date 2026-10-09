#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Validate the exact-ID quality input path without opening a model or GPU."""

import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import tempfile


def run(binary, path, context=8, tg=2):
    return subprocess.run(
        [binary, "--suite", "glm-quality", "--tokens-file", str(path),
         "--context", str(context), "--tg", str(tg), "--validate-input-only"],
        capture_output=True, text=True, check=False,
    )


def main():
    binary = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="glm53-quality-input-") as scratch:
        root = pathlib.Path(scratch)
        valid = root / "valid.json"
        valid.write_text("[1, 7, 2147483647]\n", encoding="utf-8")
        result = run(binary, valid)
        assert result.returncode == 0, result.stderr
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(rows) == 1
        assert rows[0] == {
            "event": "input_validation", "gpu_executed": False,
            "prompt_tokens": 3,
            "file_sha256": hashlib.sha256(valid.read_bytes()).hexdigest(),
            "physical_ids_sha256": hashlib.sha256(struct.pack("<3i", 1, 7, 2147483647)).hexdigest(),
        }
        for name, content in (
            ("empty", "[]"),
            ("negative", "[1,-1]"),
            ("overflow", "[2147483648]"),
            ("nested", "[[1]]"),
            ("trailing", "[1]not-json"),
        ):
            path = root / (name + ".json")
            path.write_text(content, encoding="utf-8")
            result = run(binary, path)
            assert result.returncode == 2 and not result.stdout, (name, result)
        result = run(binary, valid, context=4, tg=2)
        assert result.returncode == 2 and not result.stdout, result
        linked = root / "linked.json"
        linked.symlink_to(valid)
        result = run(binary, linked)
        assert result.returncode == 2 and not result.stdout, result
        result = subprocess.run([binary, "--suite", "glm-quality", "--help"],
                                capture_output=True, text=True, check=False)
        assert result.returncode == 0 and "--validate-input-only" in result.stdout
    print("CPU-only GLM quality input validation: 9 cases passed; no model or GPU opened")


if __name__ == "__main__":
    main()
