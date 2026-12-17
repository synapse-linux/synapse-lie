# SPDX-License-Identifier: MIT
"""Counterbalanced Q4 C8 runs through the multi-user core default."""
from inspect import getsource
from types import ModuleType

import c8_q4_backed as backed
from c8_q4_prompt import require

LABEL = "g01-q4-c8-exclusive-20261217-r1"
BUILD = "3b3ea9ea50e110ce58b10ff079e6271e36aa584b"
FIRST = backed.original.ORDER
SECOND = tuple(name[:-1]+{"a": "c", "b": "d"}[name[-1]] for name in backed.reverse.ORDER)
ORDER = FIRST + SECOND


def policy(identity, ready):
    require(identity.get("scheduler_policy") == "cold-exclusive" and
            len(ready) == 1 and ready[0].get("scheduler_policy") == identity["scheduler_policy"],
            "cold scheduler policy was not requested and loaded")


def source():
    """Package the pinned physical-input, cache and clock checks for offline use."""
    prior = backed.source()
    # Insert only into the copy shipped to this run. Historical replay must
    # continue to work without a scheduler field in the original receipts.
    start, end = prior.index("ORDER = "), prior.index("SWITCH = ")
    body = prior[:start]+f"ORDER = {ORDER!r}\n"+prior[end:]
    for old, new in ((backed.LABEL, LABEL), (backed.original.BUILD, BUILD),
                     ("def extract(", getsource(policy)+"\n\ndef extract("),
                     ('    identity, = events("identity")',
                      '    identity, = events("identity")\n    policy(identity, events("core_ready"))')):
        require(body.count(old) == 1, "parent reviewer changed")
        body = body.replace(old, new)
    return body


def reviewer():
    module = ModuleType("c8_exclusive")
    exec(compile(source(), __file__, "exec"), module.__dict__)
    return module
