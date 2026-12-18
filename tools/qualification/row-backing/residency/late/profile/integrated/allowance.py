# SPDX-License-Identifier: MIT
"""Fixed, non-transferable storage limits for the integrated Q4 10K window."""
from pathlib import Path

from halo_storage import G01_LIMIT_BYTES, budget, check_stage

LABEL = "g01-q4-integrated-10k-20261217-r1"
INVENTORY = 30064719705
ACTIVE = 72 << 20
RETAINED = 50 << 10
KEEP = ("admission.json", "plan.json", "strong-closure.json", "release.json")


def policy():
    return dict(campaign_limit_bytes=G01_LIMIT_BYTES, max_run_bytes=ACTIVE, min_free_bytes=300 << 30,
                profiler_scratch_bytes=0, ssd_max_bytes=0, stores=0, reconciled_bytes=INVENTORY,
                keep=list(KEEP), retained_bytes=RETAINED)


def admission(root, limits):
    if root.name != LABEL or limits != policy():
        raise ValueError("unexpected integrated stage")
    data = check_stage(root, dict(limits, max_run_bytes=RETAINED), before=True)
    if data["campaign_bytes"] != INVENTORY:
        raise ValueError("unexpected retained inventory")
    budget(limits, data["available_bytes"], 0, RETAINED)
    return dict(data, peak_logical_bytes=INVENTORY + ACTIVE, working_set_bytes=ACTIVE,
                temporary_bytes=ACTIVE - RETAINED)


def export_sizes(files):
    if set(KEEP) - files.keys() or any(Path(k).name != k or type(n) is not int or n < 0
                                       for k, n in files.items()):
        raise ValueError("incomplete or invalid inventory")
    used = sum(files.values())
    kept = sum(files[k] for k in KEEP)
    if used > ACTIVE or kept > RETAINED or INVENTORY + kept > G01_LIMIT_BYTES:
        raise ValueError("integrated stage exceeds its limits")
    return used, kept
