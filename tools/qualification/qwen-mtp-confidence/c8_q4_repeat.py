# SPDX-License-Identifier: MIT
"""Counterbalance the first C8 crossover without changing its pinned reviewer."""
import importlib.util
from pathlib import Path

import c8_q4_prompt as original


LABEL = "g01-q4-c8-prompt-20261217-r2"
ORDER = ("mtp-off-a", "ar-on-a", "ar-off-a", "mtp-on-a",
         "mtp-on-b", "ar-off-b", "ar-on-b", "mtp-off-b")


def source():
    # The remote CPU review must also work as a single file with no imports from LIE.
    code = Path(original.__file__).read_text()
    start = code.index("ORDER = ")
    end = code.index("SWITCH = ", start)
    return (code[:start].replace(original.LABEL, LABEL)
            + f"ORDER = {ORDER!r}\n" + code[end:])


def reviewer():
    # Load a private instance from this checkout, never from a collected stage.
    spec = importlib.util.spec_from_file_location("repeat", original.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ORDER, module.LABEL = ORDER, LABEL
    return module
