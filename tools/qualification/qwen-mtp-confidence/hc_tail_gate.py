#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently verify fixed F16 operands, graph replays and observed GPU dispatches."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

IDENTITY = dict(operator="hc-cache-packed-v2", target="gfx1151",
                synthetic=True, model_inference=False)
WIDTHS = (1, 7, *range(8, 18), 31, 32, 33, 2047, 2048)
SHAPES = ((320, 10240), (10240, 320))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def cases():
    for pattern in range(4):
        for m, k in SHAPES:
            for rows in WIDTHS:
                count = 4 if pattern == 1 and rows in (8, 2047) else 1
                for alignment in range(count):
                    replay = pattern == 1 and not alignment and (8 <= rows <= 16 or rows >= 2047)
                    for index in range(3 if replay else 1):
                        yield dict(operation="hc-cache-packed", m=m, k=k, rows=rows,
                                   pattern=pattern, alignment=alignment, replay=index,
                                   different_bits=0, nonfinite=0, guards_intact=True)


def projections(case):
    """Control first, then candidate. Graph replays only launch the candidate."""
    m, k, width = case["m"], case["k"], case["rows"]
    for candidate in ([True] if case["replay"] else [False, True]):
        packed = candidate and width >= 8 and case["alignment"] == 0
        if packed:
            yield f"HcF16Batch8PackedKernel<{m}u, {k}u, true>", m*32, width//8
        generic = "SmallGemmKernel<(lie::qwen_hip::small::WeightType)1, "
        if width > 8 and not packed:
            yield generic+"8u, true>", m*32, width//8
        tail = width % 8 if width > 8 or packed else width
        if tail:
            yield generic+f"{tail}u, false>", m*32, 1


def verify(lines, trace):
    expected = list(cases())
    summary = dict(synthetic=True, model_inference=False, complete=True, cases=148,
                   reports=192, failures=0, detector_verified=True, retired=True,
                   performance_assessed=False)
    # Distinguish a missing/boolean counter from a genuine zero.
    check(json.dumps(lines, sort_keys=True) == json.dumps([*expected, summary], sort_keys=True),
          "numerical result, case or retirement mismatch")
    observed = sorted(trace, key=lambda row: int(row["Dispatch_Id"]))
    launches = []
    for i, row in enumerate(observed, 1):
        check(row["Kind"] == "KERNEL_DISPATCH" and int(row["Dispatch_Id"]) == i
              and int(row["End_Timestamp"]) > int(row["Start_Timestamp"]),
              "incomplete dispatch sequence")
        name = row["Kernel_Name"]
        if name.startswith("__amd_rocclr_"):
            continue
        check("lie::qwen_hip::small::" in name and int(row["Workgroup_Size_X"]) == 128
              and all(int(row[k]) == 1 for k in ("Workgroup_Size_Y", "Workgroup_Size_Z", "Grid_Size_Z")),
              "unexpected kernel or workgroup")
        launches.append((name, int(row["Grid_Size_X"]), int(row["Grid_Size_Y"])))
    want = [projection for c in expected for projection in projections(c)]
    check(len(want) == len(launches), "incomplete GPU work")
    for pos, ((symbol, x, y), (name, gx, gy)) in enumerate(zip(want, launches, strict=True)):
        check(name.startswith("void lie::qwen_hip::small::(anonymous namespace)::"+symbol+"(")
              and (gx, gy) == (x, y), f"wrong kernel or shape at {pos}")
    return dict(**lines[-1], projection_dispatches=len(want),
                packed_dispatches=sum(name.startswith("HcF16") for name, _, _ in want),
                trace_dispatches=len(observed), graph_replays=sum(bool(c["replay"]) for c in expected),
                widths=WIDTHS, shapes=SHAPES)


def review(root, digest):
    def read(name):
        return json.loads((root/name).read_bytes())
    check(sha256((root/"plan.json").read_bytes()).hexdigest() == digest, "plan mismatch")
    plan = read("plan.json")
    check(read("preflight-fixture.stdout") == plan["assets"]["fixture"]["identity"] == IDENTITY,
          "build identity mismatch")
    check([s["name"] for s in plan["work"]] == ["preflight-fixture", "compare-fixture"],
          "missing or extra phase")
    for step in plan["work"]:
        name = step["name"]
        cmd, result = read(name+"-command.json"), read(name+"-exit.json")
        check(cmd["argv"] == step["argv"] and cmd["env"] == dict(
            PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib", **step["env"]),
            "command mismatch")
        check(result["actual_exit_code"] == 0 and result["error"] is None
              and 0 < result["peak_cpu_mc"] <= plan["cpu_limit_mc"], "phase failed")
    rows = list(map(json.loads, (root/"compare-fixture.stdout").read_bytes().splitlines()))
    path = root/"hc_kernel_trace.csv"
    with path.open(newline="") as stream:
        result = verify(rows, csv.DictReader(stream))
    return dict(plan_sha256=digest, trace_sha256=sha256(path.read_bytes()).hexdigest(), gate=result)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
