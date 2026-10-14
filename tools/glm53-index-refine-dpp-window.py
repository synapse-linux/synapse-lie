#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One admitted .157 window for the frozen GLM exact-index DPP fixture."""

import base64
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time


ROOT = Path("/home/paperboy/workspace/projects/synapse-linux/synapse-lie")
PLAN = "config/glm53-index-refine-dpp-157-r3-plan.json"
PLAN_SHA = "44d1b025343afeb29ba01c577ded88aebc0cf278e18904178fd466def0b764bc"
BOOT = "be3e89fd-955b-47a4-a385-11c3ad98bb78"
PREDECESSOR_LABEL = "halo-original-core19-q2-full-20261010-r8"
LEASES = (
    (ROOT / "run/root-terminal-bench-r16/client.lock", 53, 4486194),
    (Path("/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock"), 53, 3232146),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock"), 53, 3206482),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock"), 53, 3228451),
    (ROOT / "run/gpu-coordination/epochs" / BOOT / "gpu.lock", 53, 5078770),
)
MODEL = Path("/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf")
MODEL_WITNESS = (53, 786094, 96505816384, 1787989371366313995, 1787989421761133727)
CASES = ("FINITE.bin", "FALLBACK.bin", "FLOOR.bin")
REVIEW_SOURCE = '''# SPDX-License-Identifier: MIT
import hashlib
import json
import math
from pathlib import Path
from statistics import median

stage = Path.cwd()
plan = json.loads((stage / "evidence/plan.json").read_text())
order = plan["run_order"]
assert order == ["OFF", "ON", "ON", "OFF", "ON", "OFF", "OFF", "ON"]
expected_shapes = [(131055, 17, False, False),
                   (131071, 1, True, False),
                   (131055, 17, False, True)]
names = ("FINITE.bin", "FALLBACK.bin", "FLOOR.bin")
seen = {}
runs = []
for index, arm in enumerate(order, 1):
    tag = f"{index:02d}-{arm.lower()}"
    fixture = stage / arm.lower() / "fixture"
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == plan["binaries"][arm]["sha256"]
    result = json.loads((stage / "evidence" / f"{tag}.result.json").read_text())
    assert result["exit_code"] == 0 and result["guard_error"] is None
    rows = [json.loads(line) for line in (stage / "evidence" / f"{tag}.stdout").read_text().splitlines()]
    assert len(rows) == 3
    assert [(r["position"], r["tokens"], r["fallback"], r["floor"]) for r in rows] == expected_shapes
    assert all(r["score_stride"] == plan["score_stride"] == 32800 for r in rows)
    assert all(r["equal_f32_bytes"] and not r["original_weights"] for r in rows)
    assert rows[1]["passing_rows"] == 32768 and rows[2]["passing_rows"] == 8704
    for row in rows:
        for cap in ("cap1024", "cap256"):
            samples = row[f"{cap}_ms_raw"]
            assert len(samples) == 3 and all(math.isfinite(v) and v > 0 for v in samples)
            printed = row[f"{cap}_ms_median"]
            assert math.isclose(median(samples), printed, rel_tol=1e-6, abs_tol=1e-7)
    dumps = {}
    for name in names:
        filename = f"{Path(name).stem}-{index:02d}.bin"
        data = (stage / arm.lower() / filename).read_bytes()
        assert len(data) == plan["expected_dump_bytes"][name]
        if name in seen:
            assert data == seen[name], (tag, name, "raw F32 mismatch")
        else:
            seen[name] = data
        dumps[name] = hashlib.sha256(data).hexdigest()
    runs.append({"index": index, "arm": arm, "cycle": (index - 1) // 4 + 1,
                 "position_in_cycle": (index - 1) % 4 + 1,
                 "rows": rows, "dump_sha256": dumps})
assert sum(len(run["rows"]) for run in runs) == plan["expected_json_rows"]
assert sum(len(row[f"{cap}_ms_raw"]) for run in runs for row in run["rows"]
           for cap in ("cap1024", "cap256")) == plan["expected_raw_timing_samples"]
paired = []
for cycle in (1, 2):
    block = [r for r in runs if r["cycle"] == cycle]
    for case_index, name in enumerate(names):
        for cap in ("cap1024_ms_median", "cap256_ms_median"):
            off = [float(r["rows"][case_index][cap]) for r in block if r["arm"] == "OFF"]
            on = [float(r["rows"][case_index][cap]) for r in block if r["arm"] == "ON"]
            assert len(off) == len(on) == 2 and min(off + on) > 0
            paired.append({"cycle": cycle, "case": name, "cap": cap,
                           "off_ms_median": median(off), "on_ms_median": median(on),
                           "on_over_off": median(on) / median(off)})
overall = []
for case_index, name in enumerate(names):
    for cap in ("cap1024_ms_median", "cap256_ms_median"):
        off = [float(run["rows"][case_index][cap]) for run in runs if run["arm"] == "OFF"]
        on = [float(run["rows"][case_index][cap]) for run in runs if run["arm"] == "ON"]
        assert len(off) == len(on) == 4
        overall.append({"case": name, "cap": cap, "off_ms_median": median(off),
                        "on_ms_median": median(on), "on_over_off": median(on) / median(off)})
report = {"pass": True, "raw_f32_equal_all_eight": True,
          "timing_samples_per_case_cap_per_run": 3,
          "case_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in seen.items()},
          "runs": runs, "paired_cycle_medians": paired, "overall_arm_medians": overall,
          "model_performance": False}
with (stage / "evidence/independent-review.json").open("x") as stream:
    json.dump(report, stream, indent=2, sort_keys=True)
    stream.write("\\n")
'''


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def model_witness():
    stat = MODEL.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def state(guard=True):
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT, "boot changed"
    kfd = sorted(int(x) for x in os.listdir("/sys/class/kfd/kfd/proc"))
    cpu = [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*")
           if (d / "name").read_text().strip() == "k10temp" for p in d.glob("temp*_input")]
    assert cpu, "CPU temperature unavailable"
    if guard:
        assert max(cpu) < 98, ("CPU thermal limit", cpu)
    available = next(int(x.split()[1]) * 1024 for x in Path("/proc/meminfo").read_text().splitlines()
                     if x.startswith("MemAvailable:"))
    if guard:
        assert available >= 16 * 1024**3, ("RAM", available)
    assert model_witness() == MODEL_WITNESS, "model metadata changed"
    return {"utc": utc(), "kfd": kfd, "cpu_c": cpu, "mem_available": available}


def pid_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return {"pid": pid, "state": fields[0], "pgrp": int(fields[2]), "start": int(fields[19])}


def own_group_members(pgrp):
    members = []
    for p in Path("/proc").iterdir():
        if p.name.isdecimal():
            try:
                row = pid_identity(int(p.name))
            except PermissionError:
                continue
            if row and row["pgrp"] == pgrp:
                members.append(row)
    return members


def drain_owned_kfd(pid, timeout_seconds=30):
    """Wait only for this finished child's GPU client to disappear."""
    deadline = time.monotonic() + timeout_seconds
    samples = []
    while True:
        sample = state(guard=False)
        samples.append(sample)
        clients = set(sample["kfd"])
        if not clients:
            return samples
        if clients != {pid}:
            raise RuntimeError(f"foreign KFD client after child exit: {sorted(clients)}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"owned KFD client {pid} did not retire")
        time.sleep(0.2)


def remote():
    fds = []
    admitted = False
    stage = None
    registry = ROOT / "run/gpu-coordination/epochs" / BOOT / "runs.jsonl"
    run_id = "glm53-index-refine-dpp-157-20261010-r3"
    result = {"run_id": run_id, "admitted": False, "passed": False, "error": None}
    try:
        # Acquire all original identities before reading binary payload or staging.
        for path, dev, ino in LEASES:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                st = os.fstat(fd)
                assert (st.st_dev, st.st_ino) == (dev, ino) == (path.stat().st_dev, path.stat().st_ino)
                fds.append(fd)
            except BaseException:
                os.close(fd)
                raise
        before = state()
        assert not before["kfd"], "KFD occupied"
        rows = [json.loads(x) for x in registry.read_text().splitlines()]
        tail = rows[-1]
        assert tail["event"] == "window_release" and tail["label"] == PREDECESSOR_LABEL
        assert sha(Path(tail["receipt"]).read_bytes()) == tail["receipt_sha256"]
        stage = ROOT / "run" / run_id
        stage.mkdir(exist_ok=False)
        evidence = stage / "evidence"
        evidence.mkdir()
        put(evidence / "preflight.json", {"state": before, "lease_identities": [[str(p), d, i] for p, d, i in LEASES],
                                         "registry_before_sha256": sha(registry.read_bytes()), "predecessor": tail})
        admission = {"event": "window_admit", "owner": "synapse-lie-glm", "label": run_id, "at": utc(),
                     "boot_id": BOOT, "plan_sha256": PLAN_SHA, "supervisor": pid_identity(os.getpid()),
                     "receipt": str(evidence / "admission.json")}
        put(evidence / "admission.json", admission)
        append(registry, admission | {"receipt_sha256": sha((evidence / "admission.json").read_bytes())})
        admitted = True
        result["admitted"] = True
        # The caller sends the two SHA-pinned binaries over stdin. No remote
        # binary is written until all five original leases and admission hold.
        bundle = json.loads(sys.stdin.buffer.read())
        plan_bytes = base64.b64decode(bundle["plan"])
        assert sha(plan_bytes) == PLAN_SHA
        plan = json.loads(plan_bytes)
        assert plan["run_id"] == run_id
        assert plan["predecessor_expected_label"] == PREDECESSOR_LABEL
        assert plan["run_order"] == ["OFF", "ON", "ON", "OFF", "ON", "OFF", "OFF", "ON"]
        assert (plan["context_capacity"], plan["score_stride"], plan["last_visible_pools"]) == (131200, 32800, 32768)
        (evidence / "plan.json").write_bytes(plan_bytes)
        put(evidence / "source-binding.json", {"runner_sha256": bundle["runner_sha256"],
                                                "plan_sha256": PLAN_SHA,
                                                "reviewer_sha256": sha(bundle["review_source"].encode())})
        for arm in ("OFF", "ON"):
            folder = stage / arm.lower()
            folder.mkdir()
            data = base64.b64decode(bundle[arm])
            assert sha(data) == plan["binaries"][arm]["sha256"]
            path = folder / "fixture"
            path.write_bytes(data)
            path.chmod(0o700)
        for index, arm in enumerate(plan["run_order"], 1):
            folder = stage / arm.lower()
            assert (folder / "fixture").is_file()
            run_arm_staged(stage, plan, arm, index)
        reviewer_code = "import sys; exec(sys.stdin.read())"
        review_payload = bundle["review_source"]
        review = subprocess.run([sys.executable, "-c", reviewer_code], input=review_payload,
                                text=True, cwd=stage, capture_output=True, timeout=30)
        put(evidence / "review-command.json", {"exit_code": review.returncode,
                                                "stdout": review.stdout, "stderr": review.stderr})
        assert review.returncode == 0, "independent reviewer failed"
        assert (evidence / "independent-review.json").is_file()
        result["passed"] = True
    except BaseException as error:
        result["error"] = repr(error)
        if stage and (stage / "evidence").is_dir():
            put(stage / "evidence" / "failure.json", {"at": utc(), "error": result["error"]})
    finally:
        try:
            if admitted:
                evidence = stage / "evidence"
                closure_errors = []
                for scan in (1, 2):
                    try:
                        owned = []
                        for path in evidence.glob("*.child.json"):
                            child = json.loads(path.read_text())
                            current = pid_identity(child["pid"])
                            if current and current["start"] == child["start"]:
                                owned.append(current)
                            owned += own_group_members(child["pid"])
                        final_state = state(guard=False)
                        if owned:
                            closure_errors.append("owned process survives closure")
                        if final_state["kfd"]:
                            closure_errors.append("KFD client survives closure")
                        put(evidence / f"retirement-scan-{scan}.json",
                            {"at": utc(), "owned": owned, "state": final_state})
                    except BaseException as error:
                        closure_errors.append(repr(error))
                        put(evidence / f"retirement-scan-{scan}.json",
                            {"at": utc(), "error": repr(error)})
                    time.sleep(0.2)
                if closure_errors:
                    result["error"] = "; ".join(closure_errors)
                    result["passed"] = False
                artifacts = {str(p.relative_to(stage)): sha(p.read_bytes())
                             for p in stage.rglob("*") if p.is_file()}
                put(evidence / "collection.json", {"at": utc(), "artifacts": artifacts,
                                                    "passed": result["passed"],
                                                    "closure_errors": closure_errors})
                event = "window_release" if not closure_errors else "window_abort"
                receipt = evidence / ("release.json" if event == "window_release" else "abort.json")
                release = {"event": event, "owner": "synapse-lie-glm", "label": run_id,
                           "at": utc(), "boot_id": BOOT, "receipt": str(receipt),
                           "collection_sha256": sha((evidence / "collection.json").read_bytes()),
                           "passed": result["passed"], "error": result["error"]}
                put(receipt, release)
                append(registry, release | {"receipt_sha256": sha(receipt.read_bytes())})
        finally:
            for fd in reversed(fds):
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["passed"] else 1


def run_arm_staged(stage, plan, arm, index):
    # The order is balanced across two four-position cycles.
    folder = stage / arm.lower()
    evidence = stage / "evidence"
    tag = f"{index:02d}-{arm.lower()}"
    dumps = [f"{Path(name).stem}-{index:02d}.bin" for name in CASES]
    args = [str(folder / "fixture"), "--refine-dpp-dump", *dumps]
    assert not state()["kfd"], "foreign KFD before command"
    with (evidence / f"{tag}.stdout").open("xb") as stdout, (evidence / f"{tag}.stderr").open("xb") as stderr:
        child = subprocess.Popen(args, cwd=folder, stdout=stdout, stderr=stderr,
                                 start_new_session=True, env=os.environ | {"LC_ALL": "C", "TZ": "UTC"})
        ident = pid_identity(child.pid)
        put(evidence / f"{tag}.child.json", ident)
        started = time.monotonic()
        observations = []
        reason = None
        try:
            while child.poll() is None:
                sample = state()
                observations.append(sample)
                assert set(sample["kfd"]).issubset({child.pid}), "foreign KFD during command"
                assert time.monotonic() - started < plan["command_timeout_seconds_each"], "command timeout"
                time.sleep(0.2)
        except BaseException as error:
            reason = repr(error)
            current = pid_identity(child.pid)
            if (child.poll() is None and current and ident
                    and current["start"] == ident["start"]
                    and current["pgrp"] == ident["pgrp"]):
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    current = pid_identity(child.pid)
                    if current and current["start"] == ident["start"]:
                        os.killpg(child.pid, signal.SIGKILL)
        code = child.wait(timeout=3)
    post_kfd = []
    try:
        post_kfd = drain_owned_kfd(child.pid)
    except BaseException as error:
        reason = (reason + "; " if reason else "") + repr(error)
    put(evidence / f"{tag}.result.json", {"command": args, "exit_code": code,
                                                   "guard_error": reason, "observations": observations,
                                                   "post_child_kfd": post_kfd})
    assert code == 0 and reason is None, (arm, code, reason)
    assert pid_identity(child.pid) is None and not own_group_members(child.pid)


def local():
    worktree = Path(__file__).resolve().parent.parent
    plan_bytes = (worktree / PLAN).read_bytes()
    assert sha(plan_bytes) == PLAN_SHA
    plan = json.loads(plan_bytes)
    fixture_bytes = (worktree / plan["fixture_contract"]).read_bytes()
    assert sha(fixture_bytes) == plan["fixture_contract_sha256"]
    bundle = {"plan": base64.b64encode(plan_bytes).decode(),
              "runner_sha256": sha(Path(__file__).read_bytes())}
    for arm in ("OFF", "ON"):
        data = (worktree / plan["binaries"][arm]["path"]).read_bytes()
        assert sha(data) == plan["binaries"][arm]["sha256"]
        bundle[arm] = base64.b64encode(data).decode()
    bundle["review_source"] = REVIEW_SOURCE
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
               "paperboy@192.168.5.157", "python3 -c " + shlex.quote(Path(__file__).read_text()) + " --remote"]
    result = subprocess.run(command, input=json.dumps(bundle).encode(), capture_output=True, timeout=3600)
    print(json.dumps({"ssh_exit_code": result.returncode, "stdout": result.stdout.decode(errors="replace"),
                      "stderr": result.stderr.decode(errors="replace")}, sort_keys=True))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(remote() if sys.argv[1:] == ["--remote"] else local())
