# SPDX-License-Identifier: MIT
"""Observe automatic C8 prefill admission against explicit opt-out on the same binary."""
from inspect import getsource
from types import ModuleType

import c8_q4_exclusive as parent
from c8_q4_prompt import require

LABEL = "g01-q4-c8-auto-20261217-r1"
BUILD = "a80caeb7a1b5404614273e188f085847c37a873d"
ORDER = ("ar-off-a", "mtp-auto-a", "mtp-off-a", "ar-auto-a")


def observations(text, name):
    """Only synchronous first-chunk calls may have reached the grouped launcher."""
    flag = name.split("-")[1]
    require(flag in ("off", "auto"), "unexpected selector setting")
    expected = 12 if flag == "auto" else 0
    lines = [line for line in text.splitlines() if line.startswith("G01_C8_AUTO")]
    require(lines == [f"G01_C8_AUTO [2048,{expected},{expected},{expected}]"]*8,
            name+" cold owner, per-user decisions or triple launches")
    return [expected]*8


def compare(trials):
    require(set(trials) == set(ORDER), "incomplete C8 controls")
    for name in ORDER:
        row = trials[name]
        mode = name.split("-")[0]
        require(row["outputs"] == trials["ar-off-a"]["outputs"], name+" token drift")
        require(row["counts"] == trials[mode+"-off-a"]["counts"], name+" decode drift")
    return trials


def source():
    """Package the versioned physical-input and storage checks for the masked reviewer."""
    body = parent.source()
    start, end = body.index("ORDER = "), body.index("SWITCH = ")
    body = body[:start]+f"ORDER = {ORDER!r}\n"+body[end:]
    for old, new in (
            (parent.LABEL, LABEL), (parent.BUILD, BUILD),
            ('env={**env, SWITCH: str(int(variant == "on"))}',
             'env=env.copy() if variant == "auto" else {**env, SWITCH: "0"}'),
            ('def extract(', getsource(observations)+"\n\n"+getsource(compare)+"\n\ndef extract("),
            ('    return dict(outputs=outputs,', '''    triples = observations((root/(name+".stderr")).read_text(), name)
    return dict(triples=triples, outputs=outputs,'''),
            ('    return trials\n\n\nif __name__', '    return compare(trials)\n\n\nif __name__')):
        require(body.count(old) == 1, "parent reviewer changed")
        body = body.replace(old, new)
    return body


def reviewer():
    module = ModuleType("c8_auto")
    exec(compile(source(), __file__, "exec"), module.__dict__)
    return module
