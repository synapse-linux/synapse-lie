#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the released C8 text-only cohort against independently rendered GGUF prompts."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct

from gdn_quality import evaluate
from gdn_quality_report import PHASES, REPAIR
from q4_serving import inventory
from report import check, read
from seed_peers.serving import stream


TEMPLATE_SHA = "c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041"
SPECIAL = re.compile(r"(<\|im_start\|>|<\|im_end\|>|<think>|</think>)")
# ASCII subset of qwen35. Reject other inputs rather than guessing Unicode boundaries.
PIECE = re.compile(r"(?i:'(?:s|t|re|ve|m|ll|d))|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]"
                   r"| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+")


def load_metadata(path, asset):
    """Only parse known keys in the pinned 12 MiB GGUF v3 prefixes."""
    check(path.stat().st_size == asset["header_bytes"] == 12 << 20, "expected header prefix only")
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == asset["header_sha256"], "header drift")
    check(raw.startswith(b"GGUF\x03\0\0\0"), "GGUF format")

    def field(name, kind):
        key = struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", kind)
        check(raw.count(key) == 1, name)
        return raw.index(key) + len(key)

    def string(name):
        start = field(name, 8)
        size, = struct.unpack_from("<Q", raw, start)
        return raw[start+8:start+8+size]

    def array(name, entries):
        start = field(name, 9)
        check(struct.unpack_from("<IQ", raw, start) == (8, entries), name)
        offset = start + 12
        values = []
        for _ in range(entries):
            size, = struct.unpack_from("<Q", raw, offset)
            end = offset + 8 + size
            check(end <= len(raw), name)
            values.append(raw[offset+8:end].decode())
            offset = end
        return values, hashlib.sha256(raw[start+12:offset]).hexdigest()

    check(string("tokenizer.ggml.model") == b"gpt2" and string("tokenizer.ggml.pre") == b"qwen35",
          "unexpected tokenizer")
    template = string("tokenizer.chat_template")
    check(hashlib.sha256(template).hexdigest() == TEMPLATE_SHA, "unknown template")
    vocab, vocab_sha = array("tokenizer.ggml.tokens", 248320)
    merges, merges_sha = array("tokenizer.ggml.merges", 247587)
    return (template.decode(), vocab, merges,
            dict(template=TEMPLATE_SHA, tokens=vocab_sha, merges=merges_sha))


def encode(text, ids, ranks):
    check(text.isascii() and set(text).issubset(chr(i) for i in [10, *range(32, 127)]),
          "unsupported text in ASCII cohort")
    output = []
    for pos, part in enumerate(SPECIAL.split(text)):
        if pos % 2:
            output.append(ids[part])
            continue
        pieces = PIECE.findall(part)
        check("".join(pieces) == part, "incomplete split")
        for piece in pieces:
            units = list(piece.replace(" ", "Ġ").replace("\n", "Ċ"))
            while len(units) > 1:
                pairs = [(ranks[pair], i) for i, pair in enumerate(zip(units, units[1:]))
                         if pair in ranks]
                if not pairs:
                    break
                _, i = min(pairs)
                units[i:i+2] = [units[i] + units[i+1]]
            output.extend(ids[unit] for unit in units)
    return output


def audit(scope, headers):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    check(__debug__, "enable Python assertions")
    root = scope / "remote"
    receipt = inventory(scope, REPAIR, PHASES)
    check(not receipt["failure"] and receipt["review_exit"] == 0, "missing review")
    models = read(root / "plan.json")["model_assets"]
    metadata = {}
    rows = {}
    for model, header in headers.items():
        template, vocab, merges, metadata[model] = load_metadata(header, models["qwen_"+model])
        render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template).render
        ids = {token: i for i, token in enumerate(vocab)}
        ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(merges)}
        for phase in PHASES:
            if phase.split("-")[1] != model:
                continue
            review = evaluate(root, phase)
            folder = root / (phase+"-witness")
            inputs = [0, 0]
            outputs = 0
            for turn, group in enumerate(read(root / (phase+".result.json"))["groups"]):
                for reply in group["replies"]:
                    prefix = reply["id"]
                    req = read(folder / (prefix+".request.json"))
                    check(req["chat_template_kwargs"] == {"preserve_thinking": True}, "thinking history")
                    args = dict(messages=req["messages"], add_generation_prompt=True, enable_thinking=False)
                    original = render(**args, preserve_thinking=True)
                    expected = encode(original, ids, ranks)
                    check(read(folder / (prefix+".0.prompt.json")) == expected, phase+" "+reply["case"])
                    if turn:
                        control = render(**args, preserve_thinking=False)
                        check(encode(control, ids, ranks) != expected, "insensitive history control")
                    inputs[turn] += len(expected)
                    output = read(folder / (prefix+".0.output.json"))
                    text = "".join(vocab[token] for token in output).replace("Ġ", " ").replace("Ċ", "\n")
                    check(text == stream(reply), "stream mismatch "+reply["case"])
                    outputs += len(output)
            rows[phase] = dict(prompt_tokens=inputs, output_tokens=outputs, passed=review["passed"])
    check(set(rows) == set(PHASES) and metadata["q2"] == metadata["q4"], "different tokenizers")
    return dict(plan_sha256=REPAIR, tokenizer_sha256=metadata["q2"], phases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("q2", type=Path)
    parser.add_argument("q4", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.scope, dict(q2=args.q2, q4=args.q4)), indent=2))
