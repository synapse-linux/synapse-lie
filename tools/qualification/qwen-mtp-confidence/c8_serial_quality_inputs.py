#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare independent long-prompt versions of the 16 Q2 task controls, offline."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from gdn_pair.quality_cases import cases
from gdn_quality import oracle
from gdn_template import encode, load_metadata
from report import check, read

Q2 = dict(header_bytes=12 << 20, header_sha256="f56aa92712cf71aa3a4bca0b3a376dadc3eb65e84e945df039c8cf5bd2804f4a")
LENGTH = 8192
BOUNDARY = "\nEnd archive. Use only the following task.\n\n"


def background(key):
    """Neutral numeric records. Keep the same leading records in both turns."""
    for index in range(512):
        digest = sha256(f"q2-c8-record-{key}-{index}".encode()).digest()
        yield f"Archive {key} {index:03d} record {int.from_bytes(digest[:8], 'big'):020d}\n"


def extend(key, messages, tokenize):
    """Preserve existing turns and finish a record at the exact physical frontier."""
    extended = deepcopy(messages)
    prefix = "Ignore these unrelated archive records. The task follows the archive.\n"
    initial = messages[0]["content"]

    def render(records, tail):
        extended[0]["content"] = prefix + records + "End marker " + tail + BOUNDARY + initial
        return tokenize(extended)

    records = list(background(key))
    # Find the longest complete record population with space for a numeric marker.
    # The pinned Qwen tokenizer gives every decimal digit its own ID.
    left, right = 0, len(records)
    while left+1 < right:
        mid = (left+right)//2
        if len(render("".join(records[:mid]), "0")) <= LENGTH:
            left = mid
        else:
            right = mid
    content = "".join(records[:left])
    remaining = LENGTH-len(render(content, "0"))
    check(0 <= remaining < 64, "invalid marker size")
    tokens = render(content, "0"*(1+remaining))
    check(len(tokens) == LENGTH and extended[0]["content"].endswith(BOUNDARY+initial)
          and extended[1:] == messages[1:], "task or physical length changed")
    return extended, tokens


def native_check(header, build, samples, sanitize, *, variable=False):
    """Compare with the C17 byte BPE on a temporary vocabulary fixture, without weights."""
    root = Path(__file__).resolve().parents[3]
    source = Path(__file__).with_name("c8_serial_encode.c")
    libs = ("qwen_gguf_tokenizer", "gguf", "weights", "row_gather", "file_mapping", "gguf_geometry",
            "text", "prompt")
    raw = header.read_bytes()
    check(sha256(raw).hexdigest() == Q2["header_sha256"], "unexpected vocabulary")
    # Keep every metadata field. A single dummy F32 satisfies the catalog reader.
    first = raw.index(struct.pack("<Q", 17)+b"token_embd.weight")
    fixture = raw[:8] + struct.pack("<Q", 1) + raw[16:first]
    fixture += struct.pack("<Q4sIQIQ", 4, b"stub", 1, 1, 0, 0)
    with tempfile.TemporaryDirectory() as directory:
        catalog = Path(directory)/"vocabulary.gguf"
        catalog.write_bytes(fixture + bytes((-len(fixture)) % 32 + 4))
        checker = Path(directory)/"encode"
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if sanitize else []
        subprocess.run(["cc", "-std=c17", *flags, "-I", root/"include", source, "-o", checker,
                        *(build/f"liblie_{name}.a" for name in libs)], check=True)
        texts = b"".join(text.encode("ascii")+b"\0" for text, _ in samples)
        sizes = []
        if variable:
            check(1 <= len(samples) <= 16, "expected up to 16 HTTP prompts")
            sizes = [str(len(tokens)) for _, tokens in samples]
        result = subprocess.run([checker, catalog, *sizes], input=texts, stdout=subprocess.PIPE, check=True)
        ids = [int(x) for x in result.stdout.split()]
        check(ids == [x for _, tokens in samples for x in tokens], "C17 physical token mismatch")


def prepare(header, controls, build=None, sanitize=False):
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    template, vocab, merges, identity = load_metadata(header, Q2)
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template).render
    ids = {token: i for i, token in enumerate(vocab)}
    ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(merges)}

    def rendered(messages):
        return render(messages=messages, add_generation_prompt=True, enable_thinking=False, preserve_thinking=True)

    def tokenize(messages):
        return encode(rendered(messages), ids, ranks)

    requests = list(controls.glob("*.request.json"))
    check(len(requests) == 16, "missing original tasks")
    groups, seen, prefixes = {}, set(), {}
    for turn, name in enumerate(("direct", "corrected")):
        group = groups[name] = []
        for case, messages in cases(turn):
            matches = [p for p in requests if read(p)["messages"] == messages]
            check(len(matches) == 1, "ambiguous task witness")
            prompt = matches[0].with_suffix("").with_suffix(".0.prompt.json")
            check(tokenize(messages) == read(prompt), "archived prompt mismatch")
            key = case.removesuffix("-"+name)
            long_messages, tokens = extend(key, messages, tokenize)
            if not turn:
                prefixes[key] = tokens[:6144]
            check(tokens[:6144] == prefixes[key], "different first three chunks")
            seen.add(case)
            group.append(dict(case=case, messages=long_messages, tokens=tokens))
    check(seen == set(oracle()) and len({tuple(v) for v in prefixes.values()}) == 8,
          "missing tasks or repeated user prefixes")
    if build:
        native_check(header, build, [(rendered(j["messages"]), j["tokens"])
                                     for group in groups.values() for j in group], sanitize)
    return identity, groups


def materialize(groups, output=None):
    """No implicit writes. A new directory holds only two flattened input arrays."""
    result = {}
    if output:
        output.mkdir()
    for name, group in groups.items():
        ids = [token for job in group for token in job["tokens"]]
        check(len(group) == 8 and len(ids) == 8*LENGTH, "wrong cohort size")
        raw = json.dumps(ids, separators=(",", ":")).encode()+b"\n"
        result[name] = dict(cases=[job["case"] for job in group], tokens=len(ids),
                            sha256=sha256(raw).hexdigest())
        if output:
            with (output/(name+".json")).open("xb") as file:
                file.write(raw)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-native", type=Path, metavar="BUILD")
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args()
    if args.sanitize and not args.check_native:
        parser.error("--sanitize requires --check-native")
    header = args.evidence/"g01-q2-sparse-dpp-auto-quality-20261216-r1/q2-prefix.bin"
    controls = args.evidence/"g01-q2-hc-mixed-quality-20261217-r3/remote"
    metadata, groups = prepare(header, controls, args.check_native, args.sanitize)
    print(json.dumps(dict(metadata=metadata, inputs=materialize(groups, args.output)), sort_keys=True))
