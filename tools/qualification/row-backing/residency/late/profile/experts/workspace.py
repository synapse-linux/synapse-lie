# SPDX-License-Identifier: MIT
"""One reconciled G01 working set. Ordinary retention checks stay unchanged."""
from pathlib import Path

from halo_storage import G01_LIMIT_BYTES, budget, check_stage

LABEL = "g01-q4-expert-cuts-20261217-r1"
INVENTORY = 30064647457
RETAINED = 96 << 10
ACTIVE = 48 << 20
EXPORT = ("bench", "base.bin", "trial.bin", "base-a.jsonl", "trial-a.jsonl")


def admission(root, policy):
    """Charge the full private relink and all outputs until export is verified."""
    if (root.name != LABEL or policy.get("reconciled_bytes") != INVENTORY
            or policy.get("export") != list(EXPORT) or policy.get("max_run_bytes") != ACTIVE
            or policy.get("retained_bytes") != RETAINED or policy.get("profiler_scratch_bytes") != 0
            or policy.get("campaign_limit_bytes") != G01_LIMIT_BYTES):
        raise ValueError("unrecognized temporary export plan")
    snapshot = check_stage(root, dict(policy, max_run_bytes=RETAINED), before=True)
    if snapshot["campaign_bytes"] != INVENTORY:
        raise ValueError("reconcile changed inventory before staging")
    available = snapshot["available_bytes"]
    budget(policy, available, 0, RETAINED)
    return dict(snapshot, peak_logical_bytes=INVENTORY + ACTIVE,
                working_set_bytes=ACTIVE, temporary_bytes=ACTIVE - RETAINED)


def export_sizes(files):
    """Stop if the exact proposed export would leave excess metadata."""
    if (set(EXPORT) - files.keys() or any(Path(name).name != name or
            type(size) is not int or size < 0 for name, size in files.items())):
        raise ValueError("invalid inventory")
    total = sum(files.values())
    kept = total - sum(files[name] for name in EXPORT)
    if total > ACTIVE or kept > RETAINED or INVENTORY + kept > G01_LIMIT_BYTES:
        raise ValueError("working or retained budget exceeded")
    return total, kept
