# SPDX-License-Identifier: MIT
"""Observe the existing owner timer. Keep all inference objects unchanged."""
from copy import deepcopy

from report import check


def observer(source):
    marker = '    fprintf(stderr, "G01_HTTP trace %'
    check(source.count(marker) == 1 and 'G01_COST' not in source, "probe layout")
    return source.replace(marker, '''    if (row.kind == LIE_TRACE_DECODE_END)
        fprintf(stderr, "G01_COST %" PRIu64 " %" PRIu64 "\\n", row.serial, row.duration_ns);
''' + marker)


def commands(base, path, label):
    def job(name, new):
        original, = [j for j in base["work"] if j["name"] == name]
        row = deepcopy(original)
        row["name"] = new
        row["argv"] = [s.replace(base["label"], label).replace(name+".jsonl", new+".jsonl")
                       for s in row["argv"]]
        check(row["argv"][0] == str(path), "executable location")
        return row
    return [job("preflight-probe", "preflight-probe")] + [
        job(f"q2-{m}-0-probe", f"q2-{m}-{k}-probe")
        for m, k in [("ar", 1), ("mtp", 1), ("mtp", 2), ("ar", 2)]]


def costs(lines, jobs, service):
    """Match every duration to its exact event, user clocks and shared executor sum."""
    parts = {"start": [], "full": [], "tail": []}
    by_user = [0]*8
    pending = None
    seen = set()
    for line in lines:
        if line.startswith("G01_COST "):
            label, serial, dt = line.split()
            check(pending is None and int(dt) > 0, "missing event or invalid interval")
            pending = int(serial), int(dt)
        if not line.startswith("G01_HTTP trace "):
            continue
        serial, kind, status, width, *fields = map(int, line.split()[2:])
        if kind != 4:
            check(pending is None, "cost on a non-decode event")
            continue
        check(pending and pending[0] == serial and serial not in seen and not status
              and 1 <= width <= 8 and len(fields) == 4*width, "unpaired batch duration")
        dt = pending[1]
        pending = None
        seen.add(serial)
        ids = fields[::4]
        check(len(set(ids)) == width and all(1 <= i <= 8 for i in ids), "batch members")
        for i in ids:
            by_user[i-1] += dt
        stage = "start" if len(seen) < 8 else "full" if width == 8 else "tail"
        parts[stage].append([width, sum(fields[2::4]), dt])
    check(pending is None and len(seen) == service["calls"] and
          sum(r[2] for v in parts.values() for r in v) == service["duration_ns"] and
          sum(r[1] for v in parts.values() for r in v) == service["tokens"], "shared clock")
    check([j["user"] for j in jobs] == list(range(8)) and
          [j["decode_ns"] for j in jobs] == by_user, "row clocks")
    return parts


def reviewer(original):
    """Reconstruct the original frozen reviewer, including its legacy parser error."""
    import inspect
    source = original.replace("probes[arm] = events", """jobs = [r for r in map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines()) if r["event"] == "job"]
            events["costs"] = costs(lines, jobs, row["decode_service"])
            probes[name] = events""")
    source = source.replace('set(probes) == {"ar", "arexplicit", "mtp", "mtpexplicit"}',
                            'list(probes) == ["q2-ar-1-probe", "q2-mtp-1-probe", "q2-mtp-2-probe", "q2-ar-2-probe"]')
    source = source.replace("len(trials) == 20", "len(trials) == 4").replace(
        'name = f"q2-{arm}-0-probe"', 'name = arm').replace('arm.startswith("mtp")', '"-mtp-" in arm')
    source = source.replace('probes[arm]["frontiers"] == probes[arm+"explicit"]["frontiers"]',
                            'probes[f"q2-{arm}-1-probe"]["frontiers"] == probes[f"q2-{arm}-2-probe"]["frontiers"]')
    source = source.replace('probes["ar"]["frontiers"]', 'probes["q2-ar-1-probe"]["frontiers"]')
    return source.replace("def review_modes(", inspect.getsource(costs)+"\n\ndef review_modes(")


def corrected_reviewer(frozen):
    """Let the cost validator consume its own records, retaining all other trace gates."""
    before = 'events = trace(lines, 128 if mode == "ar" else 135)'
    after = before.replace("trace(lines,", 'trace([s for s in lines if not s.startswith("G01_COST ")],')
    check(frozen.count(before) == 1 and 'costs(lines, jobs, row["decode_service"])' in frozen,
          "unrecognized width reviewer")
    return frozen.replace(before, after)
