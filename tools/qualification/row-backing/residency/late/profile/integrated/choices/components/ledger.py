# SPDX-License-Identifier: MIT
"""Fixed receipt-only allowance after the December 17 inventory reconciliation."""
from pathlib import Path
from halo_storage import (G01_LEDGER_BYTES, G01_RECEIPTS, G01_SEALED_BYTES, budget, check_stage)

LABEL = "g01-q4-components-14k-20261217-r2"
PREVIOUS = {"g01-q4-components-14k-20261217-r1": {
    "admission.json": "94c1c108c4c17d5670c07b135c316eb7a9e5340eb94f8582b6b844c65617d2c1",
    "release.json": "ae8f3ceb802c1d4c4b47143c759193b213f8c2635b5a6608c79ed9aad6c59051",
    "strong-closure.json": "8754702cb6d92da84a5d700c43df2dfb9f5b2f0edf3db3df10dbdbdec7f843f8",
}}
INVENTORY = G01_SEALED_BYTES + 1441
CEILING = G01_SEALED_BYTES + G01_LEDGER_BYTES
ACTIVE = 64 << 20
RETAINED = 1600
KEEP = G01_RECEIPTS


def policy():
    return dict(campaign_limit_bytes=CEILING, max_run_bytes=ACTIVE, min_free_bytes=300 << 30,
                profiler_scratch_bytes=0, ssd_max_bytes=0, stores=0, reconciled_bytes=INVENTORY,
                keep=list(KEEP), retained_bytes=RETAINED, archived_receipts=PREVIOUS)


def admission(root, limits):
    if root.name != LABEL or limits != policy():
        raise ValueError("unexpected scoring stage")
    data = check_stage(root, dict(limits, max_run_bytes=RETAINED), before=True)
    budget(limits, data["available_bytes"], 0, RETAINED)
    return dict(data, peak_logical_bytes=INVENTORY + ACTIVE, working_set_bytes=ACTIVE,
                temporary_bytes=ACTIVE - RETAINED)


def export_sizes(files):
    if set(KEEP) - files.keys() or any(Path(k).name != k or type(n) is not int or n < 0
                                       for k, n in files.items()):
        raise ValueError("incomplete or invalid inventory")
    used = sum(files.values())
    kept = sum(files[k] for k in KEEP)
    if used > ACTIVE or kept > RETAINED or INVENTORY + kept > CEILING:
        raise ValueError("scoring stage exceeds its limits")
    return used, kept
