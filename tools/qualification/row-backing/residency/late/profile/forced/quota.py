# SPDX-License-Identifier: MIT
"""One controlled export for a fixed 10K AR replay. No exemption for other stages."""
from pathlib import Path

from halo_storage import G01_LIMIT_BYTES, budget, check_stage

LABEL = "g01-q4-forced-10k-20261217-r1"
INVENTORY = 30064694257
RETAINED = 40 << 10
ACTIVE = 56 << 20
KEEP = ("admission.json", "plan.json", "storage.json", "review.stdout",
        "strong-closure.json", "release.json")


def admission(root, policy):
    if (root.name != LABEL or policy.get("reconciled_bytes") != INVENTORY
            or policy.get("keep") != list(KEEP) or policy.get("max_run_bytes") != ACTIVE
            or policy.get("retained_bytes") != RETAINED or policy.get("profiler_scratch_bytes") != 0
            or policy.get("campaign_limit_bytes") != G01_LIMIT_BYTES):
        raise ValueError("unrecognized export scope")
    # Retention is charged before staging. Charge the complete transient working
    # set independently against the volume's free reserve and verify it on exit.
    snapshot = check_stage(root, dict(policy, max_run_bytes=RETAINED), before=True)
    if snapshot["campaign_bytes"] != INVENTORY:
        raise ValueError("inventory changed")
    budget(policy, snapshot["available_bytes"], 0, RETAINED)
    return dict(snapshot, peak_logical_bytes=INVENTORY + ACTIVE,
                working_set_bytes=ACTIVE, temporary_bytes=ACTIVE - RETAINED)


def export_sizes(files):
    if set(KEEP) - files.keys() or any(Path(name).name != name or type(size) is not int
                                       or size < 0 for name, size in files.items()):
        raise ValueError("invalid inventory")
    total = sum(files.values())
    kept = sum(files[name] for name in KEEP)
    if total > ACTIVE or kept > RETAINED or INVENTORY + kept > G01_LIMIT_BYTES:
        raise ValueError("working or retained budget exceeded")
    return total, kept
