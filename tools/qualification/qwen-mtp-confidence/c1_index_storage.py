# SPDX-License-Identifier: MIT
"""Original Qwen3.8 gfx1151 KVC row footprint. No model execution."""
from argparse import ArgumentParser
import json
from pathlib import Path

import c1_ple_capacity as observed
import c1_q4_quad_walk as baseline
from report import check

CONTEXT = 262273
TRUNK = 12
ROW = 128 * 4
ORIGINAL = {"ar": 9986313236, "mtp": 11077833492}


def footprint(n, draft=False):
    """Count only max_context-dependent fields in Executor::SessionBytes."""
    check(0 < n <= CONTEXT, "outside the release walk")
    layers = TRUNK + int(draft)
    mask_rows = 1 << (n-1).bit_length()
    kv = layers * n * 2 * 512 * 2
    pooled = layers * (n//4 + 1) * 128 * 2
    raw = layers * n * ROW
    padding = layers * (mask_rows-n) * ROW
    return dict(positions=n, layers=layers, modulus=mask_rows, kv=kv, pooled=pooled,
                raw=raw, padding=padding, prior=kv+pooled+raw+padding, compact=kv+pooled+raw)


def admitted(lines, mode, compact):
    """Read the HC panel reservation independently of observed HIP allocation bytes."""
    row, = [s for s in lines if s.startswith("LIE_HC_UP_PANEL_MODEL ")]
    model = json.loads(row.split(" ", 1)[1])
    check(model["state"] == "ready" and model["consumer"] == "panel"
          and model["slots"] == model["pack_calls"] == 96 and model["mirror_bytes"] == 629145600,
          "changed HC panel")
    saving = footprint(CONTEXT, mode == "mtp")["padding"] if compact else 0
    check(model["future_session_bytes"] == ORIGINAL[mode]-saving, "wrong session reservation")
    return model["future_session_bytes"]


def reference(evidence):
    source = observed.audit(evidence)
    observations = source["sessions"]
    long, short = footprint(CONTEXT), footprint(4096)
    delta = long["prior"] - short["prior"]
    fixed = set()
    for arm, n in zip("abcd", observed.CAPACITY, strict=True):
        sample = observations[arm]
        check(sample["capacity"] == n, "different capacity")
        fixed.add(sample["allocation_bytes"] - footprint(n)["prior"])
    check(len(fixed) == 1 and all(pair["delta_bytes"] == delta for pair in source["contrasts"]),
          "capacity-dependent bytes disagree with the observed HIP allocations")
    directory = evidence/baseline.RUN
    receipt = baseline.report(evidence)
    totals = {}
    for mode in ("ar", "mtp"):
        cases = []
        for label in "abcd":
            path = directory/"remote"/f"timing-q4-{mode}-current-{label}.stderr"
            cases.append(admitted(path.read_text().splitlines(), mode, False))
        plan = footprint(CONTEXT, mode == "mtp")
        totals[mode] = dict(layout=plan, original_reservations=cases,
                            expected_reservation=cases[0]-plan["padding"])
    return dict(observed_plan=observed.PLAN, prior=receipt["window"], full_minus_short=delta,
                constant_hip_bytes=fixed.pop(), modes=totals)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(reference(parser.parse_args().evidence), indent=2))
