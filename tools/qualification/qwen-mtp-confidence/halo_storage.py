#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Read-only space checks for cold Halo runs and the retained G01 campaign."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import stat


G01_LIMIT_BYTES = 28 << 30
G01_RESERVE_BYTES = 300 << 30
G01_STAGE_BYTES = 80 << 20
G01_PROFILER_BYTES = 8 << 20

# December 17 post-export inventory, including all earlier failures.
# Charge only verified sets of three small receipts separately from now on.
G01_SEALED_BYTES = 30064770849
G01_LEDGER_BYTES = 16 << 10
G01_RECEIPTS = ("admission.json", "strong-closure.json", "release.json")


def receipt_headroom(root, policy, retained):
    """Reserve only metadata after complete export to two verified local copies."""
    requested = policy["max_run_bytes"]
    if (policy.get("keep") != list(G01_RECEIPTS) or policy.get("retained_bytes") != requested
            or not 0 < requested <= 2048 or policy.get("profiler_scratch_bytes", 0)
            or policy.get("reconciled_bytes") != retained
            or policy.get("campaign_limit_bytes") != G01_SEALED_BYTES + G01_LEDGER_BYTES):
        raise ValueError("invalid receipt budget")
    total = 0
    for label, files in policy["archived_receipts"].items():
        stage = root.parent/label
        if (not label.startswith("g01-") or label != Path(label).name or stage.is_symlink()
                or set(files) != set(G01_RECEIPTS) or {p.name for p in stage.iterdir()} != set(files)):
            raise ValueError("unexpected receipt directory")
        used = 0
        for name, sha in files.items():
            path = stage/name
            used += _file_bytes(path, root.parent.stat().st_dev)
            if used > 2048 or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
                raise ValueError("receipt changed")
        total += used
    if retained != G01_SEALED_BYTES + total or total + requested > G01_LEDGER_BYTES:
        raise ValueError("unreconciled inventory or receipt limit")
    return G01_LEDGER_BYTES - total - requested


def campaign_inventory(parent):
    """Count all G01 artifacts, including interrupted runs and shared files."""
    device = parent.stat().st_dev
    pending = [p for p in parent.iterdir() if p.name.startswith("g01-")]
    total = 0
    while pending:
        path = pending.pop()
        info = path.lstat()
        if info.st_dev != device:
            raise ValueError("G01 inventory crosses volumes")
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode):
            total += info.st_size
        else:
            raise ValueError("unexpected G01 inventory entry " + path.name)
    return total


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


def _file_bytes(entry, device):
    info = entry.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_dev != device
            or info.st_nlink != 1 or entry.name.lower().endswith(".kv")):
        raise ValueError("unexpected cold stage entry " + entry.name)
    return info.st_size


def usage(root, profiler_limit=0, *, capturing=False):
    """Only an explicitly budgeted profiler can create one private scratch level."""
    if type(profiler_limit) is not int or profiler_limit < 0 or (capturing and not profiler_limit):
        raise ValueError("invalid profiler allowance")
    directory = root.lstat()
    if not stat.S_ISDIR(directory.st_mode):
        raise ValueError("expected private stage directory")
    total = scratch = 0
    for entry in root.iterdir():
        if not profiler_limit or entry.name != ".rocprofv3":
            total += _file_bytes(entry, directory.st_dev)
            continue
        info = entry.lstat()
        if (not stat.S_ISDIR(info.st_mode) or info.st_dev != directory.st_dev
                or info.st_uid != directory.st_uid):
            raise ValueError("unexpected profiler directory")
        for item in entry.iterdir():
            if not capturing:
                raise ValueError("unretired profiler scratch")
            try:
                scratch += _file_bytes(item, directory.st_dev)
            except FileNotFoundError:
                # The profiler removes scratch as it finishes writing the CSV.
                continue
            if scratch > profiler_limit:
                raise ValueError("profiler scratch exceeds budget")
    return total, scratch


def inventory(root):
    return usage(root)[0]


def profiler_prefix(snapshot):
    """Bound each new profiler file in the child, including writes between samples."""
    scratch = snapshot["profiler_limit_bytes"]
    output = snapshot["remaining_bytes"] - snapshot["closeout_bytes"]
    if snapshot["profiler_bytes"] or min(scratch, output) <= 0:
        raise ValueError("need a clean profiler stage and room for both scratch and output")
    # The same process can write scratch and the final CSV. Restrict both
    # to the smaller allowance. Keep sampling aggregate usage independently.
    limit = min(scratch, output)
    return ["/usr/bin/prlimit", "--core=0:0", f"--fsize={limit}:{limit}", "--"]


def check_stage(root, policy, *, before=False, closeout=0, capturing=False):
    """Check under the existing registry guard. This neither leases nor reserves space."""
    if before and os.path.lexists(root):
        raise ValueError("stage already exists")
    parent = root.parent.stat()
    limit = policy.get("profiler_scratch_bytes", 0)
    if type(limit) is not int or limit < 0 or (before and capturing):
        raise ValueError("invalid profiler allowance")
    campaign_stage = root.name.startswith("g01-")
    if campaign_stage:
        # A caller may tighten the cold-run policy. Never let a stale plan
        # spend the volume reserve or assign all campaign headroom to a trace.
        if policy["min_free_bytes"] < G01_RESERVE_BYTES:
            raise ValueError("G01 free space reserve too small")
        if policy["max_run_bytes"] > G01_STAGE_BYTES or limit > G01_PROFILER_BYTES:
            raise ValueError("G01 stage or profiler limit exceeded")
    used, scratch = (0, 0) if before else usage(root, limit, capturing=capturing)
    if not before and root.lstat().st_dev != parent.st_dev:
        raise ValueError("stage is on another volume")
    # The registry serializes stage creation. Scan siblings once at admission,
    # never on the watchdog or timing path. A failed gate creates no files.
    retained = campaign_inventory(root.parent) if before and campaign_stage else None
    fs = os.statvfs(root.parent)
    free = fs.f_bavail * fs.f_frsize
    remaining = budget(policy, free - (limit - scratch), used, closeout)
    campaign = {}
    if retained is not None:
        headroom = G01_LIMIT_BYTES - retained - remaining - limit
        ceiling = G01_LIMIT_BYTES
        if "archived_receipts" in policy:
            headroom = receipt_headroom(root, policy, retained)
            ceiling = G01_SEALED_BYTES + G01_LEDGER_BYTES
        if headroom < 0:
            raise ValueError("G01 campaign limit exceeded, reconcile retained artifacts")
        campaign = dict(campaign_bytes=retained, campaign_limit_bytes=ceiling,
                        campaign_headroom_bytes=headroom)
    return dict(available_bytes=free, logical_bytes=used, remaining_bytes=remaining,
                profiler_bytes=scratch, profiler_limit_bytes=limit,
                closeout_bytes=closeout, min_free_bytes=policy["min_free_bytes"], **campaign)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", type=Path)
    cli.add_argument("--before", action="store_true", help="require a new stage")
    cli.add_argument("--reserve-gib", type=int, required=True)
    cli.add_argument("--budget-mib", type=int, required=True)
    cli.add_argument("--closeout-mib", type=int, default=0)
    cli.add_argument("--profiler-mib", type=int, default=0)
    cli.add_argument("--capturing", action="store_true", help="count live profiler scratch")
    cli.add_argument("--profiler-prefix", action="store_true",
                     help="print the child file limit from an already staged, idle inventory")
    args = cli.parse_args()
    if args.profiler_prefix and (args.before or args.capturing or args.closeout_mib <= 0):
        cli.error("--profiler-prefix requires a staged inventory and positive closeout allowance")
    policy = dict(min_free_bytes=args.reserve_gib << 30, max_run_bytes=args.budget_mib << 20,
                  stores=0, ssd_max_bytes=0, profiler_scratch_bytes=args.profiler_mib << 20)
    snapshot = check_stage(args.stage, policy, before=args.before, capturing=args.capturing,
                           closeout=args.closeout_mib << 20)
    if args.profiler_prefix:
        snapshot["profiler_prefix"] = profiler_prefix(snapshot)
    print(json.dumps(snapshot, sort_keys=True))
