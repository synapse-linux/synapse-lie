# SPDX-License-Identifier: MIT
"""Extend the pinned lifetime review without relaxing IDs, clock or growth checks."""
from hashlib import sha256
from pathlib import Path
import sys

PARENT = "200f66db24e271c4a04ee1d2c5dea97707a49a91e5f4569ccbb341640cfa2673"

WITNESS = '''
def dispatch(lines, arm):
    assert arm in ("base", "panel", "hc", "both")
    events = [line.split(" ", 1) for line in lines if line.startswith(
        ("G01_ACQUIRE ", "G01_LATE ", "G01_CLOSE "))]
    assert [tag for tag, _ in events] == ["G01_ACQUIRE", "G01_LATE", "G01_CLOSE"]*10
    calls = []
    for i, (_, text) in enumerate(events[1::3]):
        start, late, panel, hc = json.loads(text)
        assert all(type(v) is int for v in (start, late, panel, hc))
        assert start == i*2048 and late == int(i >= 4)
        assert 0 <= panel <= 48 and 0 <= hc <= 48
        if late:
            assert arm in ("panel", "both") or panel == 0
            assert arm in ("hc", "both") or hc == 0
        calls.append([panel, hc])
    return calls

'''


def compose(raw):
    if sha256(raw).hexdigest() != PARENT:
        raise ValueError("unrecognized growth reviewer")
    code = raw.decode()
    old, = [line for line in code.splitlines() if "arm in ('fixed','sized')" in line]
    code = code.replace(old, '''        assert mode == "mtp" and step["env"]["LIE_DIAG_Q4_CONTEXT_PAGES"] == "1"
        assert not {"LIE_DIAG_Q4_INITIAL_HINT", "LIE_DIAG_F32_LONG_QUAD"}.intersection(step["env"])
        assert step["env"]["G01_Q4_LATE_GDN"] == str(int(arm in ("panel", "both")))
        assert step["env"]["G01_Q4_LATE_HC"] == str(int(arm in ("hc", "both")))''')
    code = code.replace("def review(root,digest):", WITNESS + "def review(root,digest):")
    code = code.replace("owner = lifetimes(lines, mode, arm == 'sized')",
                        "owner = lifetimes(lines, mode, False)\n        calls = dispatch(lines, arm)")
    code = code.replace("r.update(owner=owner[i]", "r.update(calls=calls[i], owner=owner[i]")
    start = code.index("    for mode in ('ar', 'mtp'):")
    end = code.index("    return dict(plan_sha256", start)
    return code[:start] + '''    for i, points in enumerate(zip(*runs.values(), strict=True)):
        assert len({point['snapshot'] for point in points}) == 1
        if i < 4:
            assert len({tuple(point['calls']) for point in points}) == 1
''' + code[end:]


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    code = compose(src.read_bytes())
    compile(code, "<late review>", "exec")
    with dest.open("x") as f:
        f.write(code)
