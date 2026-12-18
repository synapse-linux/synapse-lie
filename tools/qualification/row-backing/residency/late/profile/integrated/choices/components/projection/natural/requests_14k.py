# SPDX-License-Identifier: MIT
"""Fixed tasks with independently rendered original Qwen input tokens."""
from pathlib import Path
import json
import struct
import hashlib
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

from gdn_template import encode, load_metadata

TASKS = ("exact_recall", "structured_math")
LENGTH = 14336


def fixture(task):
    start, correction, question = {
        "exact_recall": ("The initial case label is GREEN-18.",
                         "Correction from the case owner. Replace the case label with VIOLET-42.",
                         "Return only the current case label exactly."),
        "structured_math": ("A depot has 17 boxes containing 23 brass washers each.",
                            "The mechanic removed 29 individual brass washers.",
                            "How many brass washers remain? Answer only with a JSON object with the single key remaining and its integer value."),
    }[task]
    log = [f"Log entry {i}: the lamps are blue, the gate is open, and the river is quiet."
           for i in range(599)]
    log.insert(285, correction)
    tail = ("End of log. The clerk placed a copy of the log on the desk for later review."
            if task == "exact_recall" else "End of this log.")
    content = "\n".join([start, *log, tail, question])
    return dict(messages=[dict(role="user", content=content)], model="g01-original-qwen",
                stream=False, temperature=0, max_tokens=64)


def render_inputs(evidence, validation):
    header = evidence/"g01-q2-sparse-dpp-auto-quality-20261216-r1"/"q2-prefix.bin"
    plan = json.loads((evidence/"g01-q2-hc-auto-20261217-r1"/"plan.json").read_bytes())
    proof = json.loads((validation/"g01-halo-qwen-c8-template-2026-12-13.json").read_bytes())
    template, vocab, merges, identity = load_metadata(header, plan["model_assets"]["qwen_q2"])
    if identity != proof["tokenizer_sha256"]:
        raise ValueError("unverified shared tokenizer")
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template).render
    ids = {token: i for i, token in enumerate(vocab)}
    ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(merges)}

    def tokens(chat):
        return encode(render(messages=chat["messages"], add_generation_prompt=True,
                             enable_thinking=False), ids, ranks)

    outputs = {}
    for task in TASKS:
        chat = fixture(task)
        seq = tokens(chat)
        if len(seq) != LENGTH:
            raise ValueError((task, len(seq)))
        outputs[task] = (chat, hashlib.sha256(struct.pack(f"<{LENGTH}i", *seq)).hexdigest())
    return outputs, identity, vocab


if __name__ == "__main__":
    stage, validation = map(Path, sys.argv[1:])
    outputs, identity, _ = render_inputs(stage.parent, validation)
    for task, (request, pin) in outputs.items():
        (stage/(task+".json")).write_text(json.dumps(request, sort_keys=True))
    print(json.dumps(dict(prefixes={k: v[1] for k, v in outputs.items()}, tokenizer=identity)))
