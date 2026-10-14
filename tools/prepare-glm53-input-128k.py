#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze exact real-text 128K GLM IDs for the existing LIE core benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "config/glm53-existing-bench-input-16384.json"
REFERENCE_DIR = ROOT / "evidence/glm53-existing-bench-input-16384-r1"
TARGET = 131072
LIMIT = 1024 * 1024
LEAD = "The following independent project notes are reference material.\n"
TAIL = ("\nWrite a detailed analysis of the project notes, then a long fictional "
        "account of the teams solving their problems. Continue with substantial "
        "prose for at least 2000 words; do not give a short answer.")
PREFIX = "[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>"
SUFFIX = "<|assistant|><think>"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def identity(path):
    stat = path.stat()
    return {name: getattr(stat, name) for name in
            ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_atime_ns")}


def corpus(limit):
    pieces = []
    size = 0
    index = 0
    while size < limit:
        line = (f"In district {index}, team {1 + index % 17} reviews water, "
                f"transit and energy plans. Their survey records {13 + index % 97} "
                "observations, compares practical alternatives and schedules a "
                "public review. The report preserves budgets, reasons and "
                "unresolved questions.\n")
        pieces.append(line)
        size += len(line)
        index += 1
    return "".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(REFERENCE.read_text())
    model = Path(reference["model"])
    before = identity(model)
    for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"):
        assert before[name] == reference["model_stats"][name], f"Model identity changed: {name}"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    probes = []
    max_prefix = LIMIT - len(PREFIX) - len(SUFFIX) - len(LEAD) - len(TAIL)
    padding = corpus(max_prefix)
    previous = LEAD + padding[:reference["body_prefix_bytes"]] + TAIL
    assert previous.encode() == (REFERENCE_DIR / "user.txt").read_bytes(), "16K corpus source changed"
    candidate = output / "candidate.txt"

    def probe(length):
        user = LEAD + padding[:length] + TAIL
        rendered = PREFIX + user + SUFFIX
        raw = rendered.encode()
        assert len(raw) <= LIMIT
        candidate.write_bytes(raw)
        command = [str(args.tokenizer.resolve()), str(model), "--special", "--file", str(candidate)]
        result = subprocess.run(command, capture_output=True, timeout=180)
        entry = {"body_prefix_bytes": length, "rendered_bytes": len(raw),
                 "rendered_sha256": sha(raw), "exit_code": result.returncode,
                 "stdout_sha256": sha(result.stdout),
                 "stderr": result.stderr.decode(errors="replace")}
        probes.append(entry)
        if result.returncode:
            write_json(output / f"probe-{len(probes):02d}.json", entry)
            raise RuntimeError(f"Original tokenizer failed at {length} bytes: exit {result.returncode}")
        data = json.loads(result.stdout)
        assert data["special"] and data["model_forward"] is False
        assert bytes.fromhex(data["decoded_hex"]) == raw, "Tokenizer byte roundtrip failed"
        entry["physical_tokens"] = len(data["tokens"])
        write_json(output / f"probe-{len(probes):02d}.json", entry)
        return user, rendered, data, result.stdout

    try:
        low, high = 0, max_prefix
        best = None
        while low <= high:
            middle = (low + high) // 2
            user, rendered, data, stdout = probe(middle)
            count = len(data["tokens"])
            if count == TARGET:
                best = (middle, user, rendered, data, stdout)
                break
            if count < TARGET:
                low = middle + 1
            else:
                high = middle - 1
        if best is None:
            # BPE count can be locally non-monotone at a word boundary. Check
            # a bounded neighborhood before declaring that no exact point was found.
            for length in range(max(0, low - 128), min(max_prefix, low + 128) + 1):
                user, rendered, data, stdout = probe(length)
                if len(data["tokens"]) == TARGET:
                    best = (length, user, rendered, data, stdout)
                    break
        if best is None:
            raise RuntimeError("No exact 128K physical-token prefix found")
        length, user, rendered, data, stdout = best
        ids = data["tokens"]
        reference_ids = json.loads((REFERENCE_DIR / "physical-ids.json").read_text())
        assert ids[:10] == reference_ids[:10] and ids[-2:] == reference_ids[-2:]
        assert all(isinstance(value, int) and 0 <= value < 154880 for value in ids)
        (output / "user.txt").write_bytes(user.encode())
        (output / "rendered.txt").write_bytes(rendered.encode())
        (output / "physical-ids.json").write_text(json.dumps(ids, separators=(",", ":")) + "\n")
        (output / "tokenizer.json").write_bytes(stdout)
        write_json(output / "probes.json", probes)
        after = identity(model)
        assert before == after, "Model metadata changed during tokenization"
        files = {path.name: sha(path.read_bytes()) for path in output.iterdir()
                 if path.is_file() and path.name != candidate.name}
        receipt = {
            "schema": "synapse-lie.glm53-existing-bench-input-131072.v1",
            "SPDX-License-Identifier": "MIT",
            "scope": "Original-vocabulary real-text physical IDs for the unchanged synapse-lie-bench core suite",
            "physical_prompt_tokens": TARGET,
            "body_prefix_bytes": length,
            "rendered_bytes": len(rendered.encode()),
            "model": str(model),
            "model_identity_before_after_equal": True,
            "model_stats": after,
            "tokenizer_binary_sha256": sha(args.tokenizer.read_bytes()),
            "source_16k_user_sha256": sha((REFERENCE_DIR / "user.txt").read_bytes()),
            "ordinary_user_specials": False,
            "full_roundtrip": True,
            "original_stop_preserved": True,
            "token_id_padding": False,
            "model_forward": False,
            "gpu_access": False,
            "performance_qualification": False,
            "ids_little_endian_sha256": sha(struct.pack(f"<{len(ids)}i", *ids)),
            "files_sha256": files,
            "probe_count": len(probes),
            "limits": ["No model forward or 128K PP/TG was run.",
                       "The frozen IDs still require an admitted GPU numerical and performance run."]}
        write_json(output / "input.json", receipt)
        candidate.unlink()
        print(json.dumps({"physical_tokens": len(ids), "body_prefix_bytes": length,
                          "rendered_bytes": len(rendered.encode()), "probes": len(probes),
                          "ids_little_endian_sha256": receipt["ids_little_endian_sha256"]}))
    except BaseException as error:
        write_json(output / "failure.json", {"error": repr(error), "probes": probes})
        raise


if __name__ == "__main__":
    main()
