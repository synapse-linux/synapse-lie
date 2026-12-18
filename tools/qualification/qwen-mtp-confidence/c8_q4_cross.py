# SPDX-License-Identifier: MIT
"""Pair each physical C8 slice across complementary prompt masks in a loaded model."""
import json
from pathlib import Path

import c8_q4_prompt as native
from c8_q4_prompt import commands as all_commands, extract as native_extract, require
import c8_q4_repeat


def source():
    """Assemble a standalone CPU review from the same checked-in functions."""
    prelude, main = Path(native.__file__).read_text().split('if __name__ == "__main__":')
    controls = prelude.replace("def commands(", "def all_commands(").replace("def extract(", "def native_extract(")
    return (controls + Path(__file__).read_text().split("# Crossed prompts\n")[1]
            + '\nif __name__ == "__main__":' + main)


def reviewer():
    module = c8_q4_repeat.reviewer()
    module.LABEL, module.ORDER = LABEL, ORDER
    module.commands, module.extract = commands, extract
    return module


# Crossed prompts
LABEL = "g01-q4-c8-cross-20261217-r1"
ORDER = ("ar-on-a", "mtp-on-b", "mtp-on-a", "ar-on-b")


def pattern(name):
    return "01100110" if name.endswith("-a") else "10011001"


def commands(dest, model):
    steps = {step["name"]: step for step in all_commands(dest, model)}
    for name in ORDER:
        steps[name]["env"]["G01_C8_ORDER"] = pattern(name)
    return [steps["preflight-bench"], *(steps[k] for k in ORDER)]


def measure(ple, io, route, index, enabled):
    i, tag, rows, elements, submitted, ready, start, begin, left, right, end, finish = ple
    j, sequence, c0, n0, b0, c1, n1, b1 = io
    k, selected, decisions, admitted, triples, first, last = route
    require((i, j, k) == (index,)*3 and tag == index+1 and rows == 32768 and elements == 5242880,
            "owner identity or PLE shape")
    require(sequence == tag and c1 >= c0 and n1 >= n0 and b1 >= b0, "I/O counters")
    require(selected == enabled and decisions == 12 and admitted == triples == 12*enabled,
            "unexpected dense prompt dispatch")
    require(0 < submitted <= start <= begin <= end <= finish and submitted <= ready <= end
            and start <= first <= last <= finish, "invalid prefill clocks")
    if not left and not right:
        left = right = begin
    require(begin <= left <= right <= end and ready <= right, "missing or invalid wait")
    return dict(user=index, sequence=sequence, enabled=bool(enabled), triples=triples,
                call_ns=finish-start, reader_ns=ready-submitted, wait_ns=right-left,
                pending_ns=max(0, ready-left), outside_wait_ns=finish-start-(right-left),
                before_first_ns=first-start, between_ns=last-first, after_last_ns=finish-last,
                rchar=c1-c0, syscr=n1-n0, read_bytes=b1-b0)


def extract(root, name, corpus):
    result = native_extract(root, name, corpus)
    lines = (root/(name+".stderr")).read_text().splitlines()
    def markers(key):
        return [json.loads(row[len(key):]) for row in lines if row.startswith(key)]
    samples = zip(markers("G01_PLE "), markers("G01_IO "), markers("G01_C8 "),
                  pattern(name), strict=True)
    chunks = [measure(ple, io, route, index, int(flag))
              for index, (ple, io, route, flag) in enumerate(samples)]
    require(len(chunks) == 8 and len({c["sequence"] for c in chunks}) == 8, "preparation identity")
    result["chunks"] = chunks
    return result
