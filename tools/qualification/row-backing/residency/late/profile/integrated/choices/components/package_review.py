# SPDX-License-Identifier: MIT
"""Bundle the CPU reviewer for a remote Python installation with only the standard library."""
from pathlib import Path
from choice_review import digest

ROOT = Path(__file__).resolve().parent


def reviewer():
    helper = ROOT.parent/"choice_review.py"
    if digest(helper) != "227eb5e261a7347d21de22eeb8bd4297f344897ea603d7349bba644829b93679":
        raise ValueError("review common input and token identity helpers")
    src = helper.read_text()
    constants = src[src.index("BUILD = "):src.index("ORDER = ")]
    funcs = src[src.index("def require("):src.index("def commands(")]
    body = (ROOT/"matched_review.py").read_text()
    line, = [v for v in body.splitlines() if v.startswith("from choice_review import ")]
    return body.replace(line, "import hashlib\nimport struct\n\n"+constants+"\n"+funcs.rstrip())
