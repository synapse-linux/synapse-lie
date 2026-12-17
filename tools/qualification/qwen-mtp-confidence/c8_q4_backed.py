# SPDX-License-Identifier: MIT
"""Use the existing Q4 row file in both arms of the native crossover."""
from pathlib import Path
from types import ModuleType

import c8_q4_prompt as original
import c8_q4_repeat as reverse

LABEL = "g01-q4-c8-backed-20261217-r1"
REPEAT = "g01-q4-c8-backed-20261217-r2"


def source(*, repeat=False):
    """Keep the original replay byte-stable. Only adapt its command and storage contract."""
    data = Path(original.__file__).read_text()
    if repeat:
        data = reverse.source().replace(reverse.LABEL, original.LABEL)
    before = 'require(all(fields[k] == "0"'
    after = 'name+" unexpected row backing")'
    original.require(data.count(before) == data.count(after) == 1, "storage contract")
    data = data[:data.index(before)] + '''require(fields == dict(status="0", selected="1", reused="1", bytes="102400491520",
                           copy_ns="0", verify_ns="0", scratch_bytes="0", reader_status="0",
                           close_status="0"), name+" expected reuse of the sealed row file")''' + data[data.index(after)+len(after):]
    key = 'work.append(dict(argv=args, env={**env, SWITCH:'
    original.require(data.count(key) == 1 and data.count(original.LABEL) == 1, "native commands")
    return data.replace(original.LABEL, REPEAT if repeat else LABEL).replace(key, '''require(Path(model).parts[-4:-1] == ("ds4-launcher", "models", "gguf"), "model layout")
        env["XDG_CACHE_HOME"] = str(Path(model).parents[3]/".cache")
        work.append(dict(argv=args, env={**env, SWITCH:''')


def reviewer(*, repeat=False):
    # Generate both reviews from local versioned sources only.
    module = ModuleType("c8_backed")
    exec(compile(source(repeat=repeat), __file__, "exec"), module.__dict__)
    return module
