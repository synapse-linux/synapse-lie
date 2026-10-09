#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze exact 256K GLM physical IDs for the existing core benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import struct
import subprocess


ROOT = Path(__file__).resolve().parent.parent
SHARED_PATH = ROOT / "tools/prepare-glm53-input-128k.py"
SHARED = runpy.run_path(str(SHARED_PATH))
TARGET = 262144
RENDERED_LIMIT = 2 * 1024 * 1024
PREVIOUS = ROOT / "evidence/glm53-existing-bench-input-131072-r1"
REFERENCE = ROOT / "config/glm53-existing-bench-input-16384.json"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = Path(json.loads(REFERENCE.read_text())["model"])
    previous = json.loads((PREVIOUS / "input.json").read_text())
    before = SHARED["identity"](model)
    for field in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"):
        assert before[field] == previous["model_stats"][field], field
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    lead, tail = SHARED["LEAD"], SHARED["TAIL"]
    prefix, suffix = SHARED["PREFIX"], SHARED["SUFFIX"]
    maximum = RENDERED_LIMIT - len(prefix) - len(suffix) - len(lead) - len(tail)
    body = SHARED["corpus"](maximum)
    old_user = lead + body[:previous["body_prefix_bytes"]] + tail
    assert old_user.encode() == (PREVIOUS / "user.txt").read_bytes()
    candidate = output / "candidate.txt"
    probes = []

    def probe(length):
        user = lead + body[:length] + tail
        rendered = prefix + user + suffix
        raw = rendered.encode()
        assert len(raw) <= RENDERED_LIMIT
        candidate.write_bytes(raw)
        argv = [str(args.tokenizer.resolve()), str(model), "--special",
                "--file", str(candidate)]
        result = subprocess.run(argv, capture_output=True, timeout=240)
        entry = {"body_prefix_bytes": length, "rendered_bytes": len(raw),
                 "rendered_sha256": sha(raw), "exit_code": result.returncode,
                 "stdout_sha256": sha(result.stdout),
                 "stderr": result.stderr.decode(errors="replace")}
        if result.returncode:
            probes.append(entry)
            SHARED["write_json"](output / f"probe-{len(probes):02d}.json", entry)
            raise RuntimeError(f"Original tokenizer failed: exit {result.returncode}")
        data = json.loads(result.stdout)
        assert data["special"] and data["model_forward"] is False
        assert bytes.fromhex(data["decoded_hex"]) == raw
        entry["physical_tokens"] = len(data["tokens"])
        probes.append(entry)
        SHARED["write_json"](output / f"probe-{len(probes):02d}.json", entry)
        return user, rendered, data, result.stdout

    try:
        low, high = previous["body_prefix_bytes"], maximum
        found = None
        while low <= high:
            middle = (low + high) // 2
            values = probe(middle)
            count = len(values[2]["tokens"])
            if count == TARGET:
                found = (middle, *values)
                break
            if count < TARGET:
                low = middle + 1
            else:
                high = middle - 1
        if found is None:
            # BPE token count may change non-monotonically near a text cut.
            for length in range(max(0, low - 128), min(maximum, low + 128) + 1):
                values = probe(length)
                if len(values[2]["tokens"]) == TARGET:
                    found = (length, *values)
                    break
        if found is None:
            raise RuntimeError("No exact 256K physical-token prefix found")
        length, user, rendered, data, stdout = found
        ids = data["tokens"]
        assert len(ids) == TARGET
        assert all(isinstance(value, int) and 0 <= value < 154880 for value in ids)
        (output / "user.txt").write_bytes(user.encode())
        (output / "rendered.txt").write_bytes(rendered.encode())
        (output / "physical-ids.json").write_text(json.dumps(ids, separators=(",", ":")) + "\n")
        (output / "tokenizer.json").write_bytes(stdout)
        SHARED["write_json"](output / "probes.json", probes)
        after = SHARED["identity"](model)
        assert before == after
        hashes = {path.name: sha(path.read_bytes()) for path in output.iterdir()
                  if path.is_file() and path.name != candidate.name}
        receipt = {
            "schema": "synapse-lie.glm53-existing-bench-input-262144.v1",
            "SPDX-License-Identifier": "MIT",
            "scope": "Original-vocabulary physical IDs for the unchanged core benchmark project-note corpus",
            "physical_prompt_tokens": TARGET,
            "context_capacity_for_tg128": TARGET + 128,
            "body_prefix_bytes": length,
            "rendered_bytes": len(rendered.encode()),
            "model": str(model),
            "model_stats": after,
            "model_identity_before_after_equal": True,
            "tokenizer_binary_sha256": sha(args.tokenizer.read_bytes()),
            "calibration_tool_sha256": sha(Path(__file__).read_bytes()),
            "shared_corpus_source_sha256": sha(SHARED_PATH.read_bytes()),
            "source_128k_user_sha256": sha((PREVIOUS / "user.txt").read_bytes()),
            "full_roundtrip": True,
            "token_id_padding": False,
            "model_forward": False,
            "gpu_access": False,
            "performance_qualification": False,
            "ids_little_endian_sha256": sha(struct.pack(f"<{len(ids)}i", *ids)),
            "files_sha256": hashes,
            "probe_count": len(probes),
            "limits": ["No GPU, original-weight forward, 256K model fit or PP/TG was run.",
                       "The HTTP text/message limit is independent of the core tokens-file path."]}
        SHARED["write_json"](output / "input.json", receipt)
        candidate.unlink()
        print(json.dumps({"physical_tokens": len(ids), "body_prefix_bytes": length,
                          "rendered_bytes": len(rendered.encode()), "probes": len(probes),
                          "ids_little_endian_sha256": receipt["ids_little_endian_sha256"]}))
    except BaseException as error:
        SHARED["write_json"](output / "failure.json", {"error": repr(error), "probes": probes})
        raise


if __name__ == "__main__":
    main()
