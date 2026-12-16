#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only space gate for a single flat Halo run without an SSD store."""
import argparse
import json
import os
from pathlib import Path
import stat


def budget(policy, available, used=0, closeout=0):
    """Charge the full logical inventory even when Btrfs can share extents."""
    floor, limit = policy["min_free_bytes"], policy["max_run_bytes"]
    if policy["stores"] != 0 or policy["ssd_max_bytes"] != 0:
        raise ValueError("use the separate SSD inventory and disposal protocol")
    if any(type(n) is not int or n < 0 for n in (floor, limit, available, used, closeout)):
        raise ValueError("invalid byte count")
    if not floor or not limit or used + closeout > limit:
        raise ValueError("invalid reserve or insufficient space for closeout")
    remaining = limit - used
    if available < floor + remaining:
        raise ValueError("free space below reserve plus remaining inventory")
    return remaining


def inventory(root):
    """Count every entry, including hidden files. Reject implicit scratch trees."""
    directory = root.lstat()
    if not stat.S_ISDIR(directory.st_mode):
        raise ValueError("expected private stage directory")
    total = 0
    for entry in root.iterdir():
        info = entry.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_dev != directory.st_dev
                or info.st_nlink != 1 or entry.suffix == ".kv"):
            raise ValueError("unexpected cold stage entry " + entry.name)
        total += info.st_size
    return total


def check_stage(root, policy, *, before=False, closeout=0):
    """Check under the existing registry guard. This neither leases nor reserves space."""
    if before and os.path.lexists(root):
        raise ValueError("stage already exists")
    parent = root.parent.stat()
    used = 0 if before else inventory(root)
    if not before and root.lstat().st_dev != parent.st_dev:
        raise ValueError("stage is on another volume")
    fs = os.statvfs(root.parent)
    free = fs.f_bavail * fs.f_frsize
    remaining = budget(policy, free, used, closeout)
    return dict(available_bytes=free, logical_bytes=used, remaining_bytes=remaining,
                closeout_bytes=closeout, min_free_bytes=policy["min_free_bytes"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("--before", action="store_true", help="require a new stage")
    cli.add_argument("--reserve-gib", type=int, required=True)
    cli.add_argument("--budget-mib", type=int, required=True)
    cli.add_argument("--closeout-mib", type=int, default=0)
    args = cli.parse_args()
    policy = dict(min_free_bytes=args.reserve_gib << 30, max_run_bytes=args.budget_mib << 20,
                  stores=0, ssd_max_bytes=0)
    print(json.dumps(check_stage(args.stage, policy, before=args.before,
                                 closeout=args.closeout_mib << 20), sort_keys=True))
