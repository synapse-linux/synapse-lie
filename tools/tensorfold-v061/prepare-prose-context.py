# SPDX-License-Identifier: MIT
"""Prepare exact physical long-context IDs from the pinned public prose recipe.

This is CPU-only input preparation. It neither loads weights nor runs inference.
The source text stays in memory; the output contains physical IDs and hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys


def load_recipe(path: Path):
    spec = importlib.util.spec_from_file_location("tensorfold_public_bench", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, action="append", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    targets = sorted(set(args.target))
    if not targets or targets[0] < 8192 or targets[-1] > 260096:
        parser.error("targets must be between 8192 and 260096 physical tokens")
    source = args.source.resolve(strict=True)
    model = args.model.resolve(strict=True)
    recipe_path = source / "third_party/tensorfold-v061-recipe/tools/bench.py"
    tokenizer_path = model / "tokenizer.json"
    if not recipe_path.is_file() or not tokenizer_path.is_file():
        parser.error("pinned recipe or tokenizer is absent")
    sys.path.insert(0, str(source / "third_party/tensorfold-v061-path/src"))
    from tokenizers import Tokenizer
    from tensorfold.cuda.chat_template import ChatTemplate

    prose = load_recipe(recipe_path).prose(max(targets) * 2, args.seed)
    words = prose.split(" ")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template = ChatTemplate(model)
    instruction = "\n\nSummarize the text above in two paragraphs."

    def encode(count: int, padding: str = ""):
        prompt = " ".join(words[:count]) + padding + instruction
        rendered = template.render([{"role": "user", "content": prompt}],
                                   tools=None, enable_thinking=True)
        return tokenizer.encode(rendered, add_special_tokens=False).ids, rendered

    full_ids, _ = encode(len(words))
    if len(full_ids) < targets[-1]:
        raise RuntimeError("Pinned public prose generation is shorter than the requested context")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    manifest = {
        "schema": "synapse-lie.public-prose-physical-inputs.v1",
        "scope": "CPU tokenization only; public pinned TensorFold prose, no original weights or GPU inference",
        "recipe_sha256": hashlib.sha256(recipe_path.read_bytes()).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
        "seed": args.seed,
        "enable_thinking": True,
        "instruction": instruction.strip(),
        "inputs": {},
    }
    lower = 0
    for target in targets:
        lo, hi = lower, len(words)
        # A word-boundary search retains the original prose and chat suffix.
        while lo < hi:
            mid = (lo + hi + 1) // 2
            ids, _ = encode(mid)
            if len(ids) <= target:
                lo = mid
            else:
                hi = mid - 1
        ids, rendered = encode(lo)
        padding = ""
        if len(ids) < target:
            gap = target - len(ids)
            if gap > 32:
                raise RuntimeError(f"Unexpected token gap {gap} at target {target}")
            for word in (" x", " a", " 0", " .", " the", " and"):
                candidate, text = encode(lo, word * gap)
                if len(candidate) == target:
                    ids, rendered, padding = candidate, text, word * gap
                    break
            else:
                raise RuntimeError(f"No exact word-boundary padding at target {target}")
        if len(ids) != target:
            raise RuntimeError("Exact physical token target was not reached")
        name = f"context_{target}_public_prose_t0"
        token_file = inputs / (name + ".tokens")
        token_file.write_text(" ".join(map(str, ids)) + "\n")
        manifest["inputs"][name] = {
            "physical_tokens": target,
            "prose_words": lo,
            "padding_words": len(padding.split()) if padding else 0,
            "rendered_sha256": hashlib.sha256(rendered.encode()).hexdigest(),
            "packed_i32_le_sha256": hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest(),
            "file_sha256": hashlib.sha256(token_file.read_bytes()).hexdigest(),
            "file": str(token_file),
        }
        lower = lo
    (output / "physical-inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"targets": targets, "inputs": manifest["inputs"],
                      "scope": manifest["scope"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
