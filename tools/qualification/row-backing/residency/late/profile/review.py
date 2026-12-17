#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the lifetime checks and classify archived output drift separately."""
from hashlib import sha256
from pathlib import Path
import sys

PARENT = "200f66db24e271c4a04ee1d2c5dea97707a49a91e5f4569ccbb341640cfa2673"

CHECKS = '''
def profiles(lines, mode, arm):
    assert mode in ("ar", "mtp") and arm in ("base", "trial")
    records = [s for s in lines if s.startswith(("G01_ACQUIRE ", "G01_PROFILE ", "G01_CLOSE "))]
    assert [s.split(" ", 1)[0] for s in records] == ["G01_ACQUIRE", "G01_PROFILE", "G01_CLOSE"] * 10
    calls = []
    for i, row in enumerate(records[1::3]):
        fields = json.loads(row.split(" ", 1)[1])
        assert all(type(v) is int for v in fields)
        start, mtp, shared, automatic, mask, panel, hc, down, last = fields
        assert start == i * 2048 and mtp == shared == int(mode == "mtp")
        assert automatic == int(i < 4 or arm == "trial") and mask == 31 * automatic
        assert 0 <= panel <= 36 and 0 <= hc <= 48 and 0 <= last <= 1 and 0 <= down <= 48
        assert down + last == 48 * automatic
        if not automatic or (i >= 4 and mtp):
            assert panel == hc == 0
        calls.append(fields)
    return calls


def compare_ids(got, expected, counts, reference):
    assert len(got) == len(expected) == 128 and all(type(i) is int and i >= 0 for i in got)
    assert len(counts) == 3 and all(type(i) is int and i >= 0 for i in counts)
    changed = [i for i in range(128) if got[i] != expected[i]]
    return dict(first_difference=changed[0] if changed else None,
                differences=len(changed), counts_equal=counts == reference,
                output_sha256=hashlib.sha256(json.dumps(got).encode()).hexdigest())

'''


def compose(raw):
    if sha256(raw).hexdigest() != PARENT:
        raise ValueError("unexpected lifetime reviewer")
    code = raw.decode()
    old, = [line for line in code.splitlines() if "arm in ('fixed','sized')" in line]
    code = code.replace(old, '''        assert step["env"]["LIE_DIAG_Q4_CONTEXT_PAGES"] == "1"
        assert not {"LIE_DIAG_Q4_INITIAL_HINT", "LIE_DIAG_F32_LONG_QUAD"}.intersection(step["env"])
        assert step["env"]["G01_Q4_PROFILE_20K"] == str(int(arm == "trial"))
        assert not any("LIE_QWEN_"+key in step["env"] for key in
            ("Q4_DEFER_RESIDUAL", "Q4_MXFP4_WIDE_DOWN", "Q4_WIDE_MIXED_TILES",
             "Q4_WIDE_PAIR", "GDN_PREFILL_FUSED"))''')
    code = code.replace("def review(root,digest):", CHECKS + "def review(root,digest):")
    code = code.replace("owner = lifetimes(lines, mode, arm == 'sized')",
                        "owner = lifetimes(lines, mode, False)\n        calls = profiles(lines, mode, arm)")
    start = code.index("            assert r.pop('ids')")
    end = code.index("            k=gaps", start)
    code = code[:start] + '''            r.update(calls=calls[i], **compare_ids(r.pop("ids"), p["archived_outputs"][i],
                     r["counts"], p["expected_counts"]["q4-"+mode][i]))
            if i < 4:
                assert not r["differences"] and r["counts_equal"]
''' + code[end:]
    return code.replace("    return dict(plan_sha256=digest,exact=True,runs=runs)",
                        '''    exact = all(not r["differences"] and r["counts_equal"]
                for run in runs.values() for r in run)
    return dict(plan_sha256=digest,exact=exact,runs=runs)''')


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    code = compose(src.read_bytes())
    compile(code, "<profile review>", "exec")
    with dest.open("x") as f:
        f.write(code)
