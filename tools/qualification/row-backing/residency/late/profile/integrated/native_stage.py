# SPDX-License-Identifier: MIT
"""Receipt retention and executable turnover for the native Q4 window."""
import gzip
import hashlib
import os
from pathlib import Path
import stat

from halo_storage import G01_LIMIT_BYTES, budget, check_stage

LABEL = "g01-q4-integrated-10k-20261217-r2"
INVENTORY = 30064749077
ACTIVE = 72 << 20
RETAINED = 21 << 10
KEEP = ("admission.json", "strong-closure.json", "release.json")


def policy():
    return dict(campaign_limit_bytes=G01_LIMIT_BYTES, max_run_bytes=ACTIVE, min_free_bytes=300 << 30,
                profiler_scratch_bytes=0, ssd_max_bytes=0, stores=0, reconciled_bytes=INVENTORY,
                keep=list(KEEP), retained_bytes=RETAINED)


def admission(root, limits):
    if root.name != LABEL or limits != policy():
        raise ValueError("unexpected native stage")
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
        raise ValueError("native stage exceeds its limits")
    return used, kept


def turn_over(root, plan, clients):
    """Call after owned probe retirement and before starting the timed client."""
    probe = root / "probe"
    bench = root / "bench"
    meta = probe.lstat()
    if (not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1 or meta.st_uid != os.getuid()
            or meta.st_dev != root.stat().st_dev or os.path.lexists(bench)):
        raise ValueError("unexpected executable ownership")
    for name in ("probe", "bench"):
        blob = clients[name]
        entry = plan["assets"][name]
        if len(blob) != entry["bytes"] or hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise ValueError("changed client")
    packed = gzip.compress(clients["probe"], compresslevel=1, mtime=0)
    snapshot = check_stage(root, plan["retention"], closeout=160 << 10)
    if len(packed) + max(0, len(clients["bench"]) - meta.st_size) > snapshot["remaining_bytes"] - (160 << 10):
        raise ValueError("insufficient working space")
    archive = root / "probe.gz"
    with archive.open("xb") as f:
        f.write(packed)
        f.flush()
        os.fsync(f.fileno())
    if (archive.read_bytes() != packed or gzip.decompress(packed) != clients["probe"]
            or probe.read_bytes() != clients["probe"] or not os.path.samestat(meta, probe.lstat())):
        raise ValueError("probe archive mismatch")
    probe.unlink()
    with bench.open("xb") as f:
        f.write(clients["bench"])
    if bench.read_bytes() != clients["bench"]:
        raise ValueError("timed client mismatch")
    bench.chmod(0o500)
    return hashlib.sha256(packed).hexdigest()
