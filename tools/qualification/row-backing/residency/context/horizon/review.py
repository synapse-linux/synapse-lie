# SPDX-License-Identifier: MIT
"""Extend the pinned ten-frontier reviewer in one standalone script."""
from pathlib import Path


def lifetimes(lines, mode, sized):
    import json
    from re import fullmatch

    labels = [r for r in lines if r.startswith(("G01_ACQUIRE ", "G01_CLOSE ", "G01_CONTEXT ", "G01_GROW "))]
    assert len(labels) == (30 if sized else 35)
    old = sessions(lines, mode, True) if not sized else []
    last = offset = 0
    result = []
    for i in range(10):
        prompt = (i+1)*2048
        stride = 32768 if sized and prompt >= 12288 else 16384
        baseline = (13 if mode == "mtp" else 12)*2560*stride
        assert labels[offset].startswith("G01_ACQUIRE ")
        count, limit, rows, a, b, status = json.loads(labels[offset].split(" ", 1)[1])
        assert (count, limit, rows, status) == (prompt, 128, stride, 0)
        offset += 1
        if not sized and i >= 5:
            assert labels[offset].startswith("G01_GROW ")
            event = fullmatch(r".* start=(\d+) stop=(\d+)", labels[offset])
            assert event
            start, stop = map(int, event.groups())
            offset += 1
        match = fullmatch(r"G01_CONTEXT arrays=(\d+) logical=(\d+) first=(\d+) high=(\d+) segments=(\d+)", labels[offset])
        assert match
        arrays, logical, initial, high, segments = map(int, match.groups())
        layers = 13 if mode == "mtp" else 12
        assert (arrays, logical, initial) == (layers*3, layers*(2048*262273 + 512*524288), baseline)
        assert prompt+128 <= high <= prompt+(136 if mode == "mtp" else 128)
        assert segments == (1 if sized or i < 5 else 2)
        assert labels[offset+1].startswith("G01_CLOSE ")
        c, d, rc, retained = json.loads(labels[offset+1].split(" ", 1)[1])
        assert not rc and not retained and last < a < b < c < d
        if not sized and i >= 5:
            assert b < start < stop < c
        last, offset = d, offset+2
        row = dict(depth=prompt, high=high, mapped=segments*initial,
                   growth=None if sized else old[i]["growth"], stride=stride, acquire_ns=b-a, close_ns=d-c)
        result.append(row)
    assert len(labels) == offset
    return result


def compose():
    from inspect import getsource
    source = (Path(__file__).resolve().parents[1]/"segments_review.py").read_text()
    for before, after in (
        ("def review(root,digest):", getsource(lifetimes)+"\n\ndef review(root,digest):"),
        ("step['env'].get('LIE_DIAG_Q4_CONTEXT_PAGES')==('1' if arm=='pages' else None)",
         "step['env']['LIE_DIAG_Q4_CONTEXT_PAGES']=='1' and arm in ('fixed','sized') and "
         "step['env'].get('LIE_DIAG_Q4_INITIAL_HINT')==('1' if arm=='sized' else None)"),
        ("owner = sessions(lines, mode, arm == 'pages')", "owner = lifetimes(lines, mode, arm == 'sized')"),
    ):
        if source.count(before) != 1:
            raise ValueError(before)
        source = source.replace(before, after)
    return source


if __name__ == "__main__":
    print(compose(), end="")
