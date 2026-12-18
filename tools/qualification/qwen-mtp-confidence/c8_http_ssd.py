# SPDX-License-Identifier: MIT
"""Freeze a two-lifetime SSD control from the released eight-slot HTTP fixture."""
from pathlib import Path
import inspect

import c8_http_turns as ram
import c8_http_turns_review as audit
import c8_http_turns_result as control


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"unrecognised control source at {old!r}")
    return text.replace(old, new)


def disk_args(argv, root):
    args = list(argv)
    i = args.index("--kv-cache-ram-mb")+1
    if args[i] != "auto" or "--kv-disk-dir" in args:
        raise ValueError("unexpected RAM baseline")
    args[i] = "0"
    return args + ["--kv-disk-dir", str(root.with_name(root.name+"-ssd")),
                   "--kv-disk-space-mb", "440", "--kv-disk-staging-mb", "1024"]


def driver():
    """Only the seed runs in the first lifetime. IDs then restart at one."""
    src = Path(ram.__file__).read_text()
    src = replace_once(src, 'for key in ("seed", "full"):', 'for key in ("full",):')
    src = replace_once(src, "job == key:", "job == key - 1:")
    src = replace_once(src, "def run(server,", inspect.getsource(disk_args)+"\n\ndef run(server,")
    src = replace_once(src, "    write(\".argv.json\", argv)",
                       '    argv = disk_args(argv, base.parent)\n    write(".argv.json", argv)')
    src = replace_once(src, '115, "server not ready"', '440, "server not ready"')
    start = src.index("            exercise(child,")
    end = src.index("        finally:", start)
    return src[:start]+'''            if base.name == "seed":
                results["seed"] = stream(api, "seed", bodies["seed"])
            elif base.name == "resume":
                exercise(child, api, management, log, bodies, results)
            else:
                raise ValueError("unexpected lifetime")

            def drained():
                current = snapshot(management)
                if current:
                    state, disk = current["scheduler"], current["cache"]["ssd"]
                    if not (state["active"] or state["queued"] or disk["pending"]):
                        if base.name != "seed" or disk["entries"] >= 2 or disk["errors"]:
                            return current
            write(".final.json", wait(child, drained, 20, "store or scheduler not drained"))
''' + src[end:]


def reviewer():
    """Share the RAM audit, preserving its original standalone source and receipts."""
    src = Path(audit.__file__).read_text().partition("def review(")[0]
    src = replace_once(src, "positions[key] == pos == size > 0",
                       "positions[key] == 0 and not starts[key] and pos == size > 0")
    src = replace_once(src, "cached[key] = size", "positions[key] = cached[key] = size")
    src = replace_once(src, 'timing["ssd_cached_tokens"] == 0',
                       'timing["ssd_cached_tokens"] == timing["cached_tokens"]')
    # A cold replacement can become eligible while the suffix is being read.
    src = replace_once(src, "released[9][0] < n < released[11][0]", "released[9][0] < n")
    calls = replace_once(inspect.getsource(control.calls), "visits == sorted(visits)",
                         "len(list(groupby(visits))) == len(set(visits))")
    extra = Path(__file__).with_name("c8_http_ssd_review.py.in").read_text()
    return src + calls + "\n\n" + extra
