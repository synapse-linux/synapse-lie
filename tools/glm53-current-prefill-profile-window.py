#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Profile the selected 454-tok/s 16K original-GLM binary on .157."""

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
PLAN = None
PLAN_SHA = None
RUN_ID = None
REVIEWER = None
BOOT = "be3e89fd-955b-47a4-a385-11c3ad98bb78"
LEASES = (
    (ROOT / "run/root-terminal-bench-r16/client.lock", 53, 4486194),
    (Path("/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock"), 53, 3232146),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock"), 53, 3206482),
    (Path("/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock"), 53, 3228451),
    (ROOT / "run/gpu-coordination/epochs" / BOOT / "gpu.lock", 53, 5078770),
)
MODEL = Path("/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf")
MODEL_WITNESS = (53, 786094, 96505816384, 1787989371366313995, 1787989421761133727, 1787939182094821252)
MIN_AVAILABLE_BYTES = 17179869184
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
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_atime_ns)


def state(guard=True):
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == BOOT, "boot changed"
    kfd = sorted(int(x) for x in os.listdir("/sys/class/kfd/kfd/proc"))
    cpu = [int(p.read_text()) / 1000 for d in Path("/sys/class/hwmon").glob("hwmon*")
           if (d / "name").read_text().strip() == "k10temp" for p in d.glob("temp*_input")]
    assert cpu, "CPU temperature unavailable"
    if guard:
        assert max(cpu) <= 98, ("CPU thermal limit", cpu)
    available = next(int(x.split()[1]) * 1024 for x in Path("/proc/meminfo").read_text().splitlines()
                     if x.startswith("MemAvailable:"))
    if guard:
        assert available >= MIN_AVAILABLE_BYTES, ("RAM", available)
    assert model_witness() == MODEL_WITNESS, "model metadata changed"
    return {"utc": utc(), "kfd": kfd, "cpu_c": cpu, "mem_available": available, "model_stat": model_witness()}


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


def verify_prior_retirement(plan):
    predecessor = plan["predecessor"]
    identities = predecessor["retired_identities"]
    groups = predecessor["retired_groups"]
    present = []
    for expected in identities:
        current = pid_identity(expected["pid"])
        if current and current["start"] == expected["start_ticks"]:
            present.append(current)
    live_groups = {str(group): own_group_members(group) for group in groups}
    live_groups = {group: rows for group, rows in live_groups.items() if rows}
    assert not present, ("predecessor PID/start still present", present)
    assert not live_groups, ("predecessor groups still present", live_groups)
    return {"checked_identities": identities, "checked_groups": groups,
            "present_identities": present, "live_groups": live_groups}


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
        owned = {row["pid"] for row in own_group_members(pid)}
        if not clients.issubset(owned):
            raise RuntimeError(f"foreign KFD client after child exit: {sorted(clients - owned)}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"owned KFD client {pid} did not retire")
        time.sleep(0.2)



def collect(stage, name):
    artifacts = {str(p.relative_to(stage)): sha(p.read_bytes())
                 for p in stage.rglob("*") if p.is_file()}
    put(stage / "evidence" / name, {"at": utc(), "artifacts": artifacts})


def validate_coordination(plan, coordination, plan_sha):
    assert coordination["plan_sha256"] == plan_sha
    auth = coordination["user_authorization"]
    assert auth["explicit"] is True
    assert auth["run_id"] == plan["run_id"] == RUN_ID
    assert auth["plan_sha256"] == plan_sha
    assert auth["basis"] == plan["user_authorization_basis"]
    assert coordination["runtime_lease_barrier"] is True
    peers = coordination.get("peer_declarations", {})
    if "Q2/main" in peers:
        declaration = peers["Q2/main"]
        assert declaration["run_id"] == RUN_ID
        assert declaration["plan_sha256"] == plan_sha
        assert declaration["read_acknowledged"] is True
        assert declaration["exact_non_use"] is True
        message = declaration["message"].encode()
        assert sha(message) == declaration["message_sha256"]
        assert "EXACT NON USE .157" in declaration["message"]
        assert "no future grant" in declaration["message"].lower()
    else:
        # Direct user authorization plus a strongly closed predecessor is
        # accepted; runtime admission still requires all five nonblocking FDs.
        assert coordination["peer_declaration_gate_bypassed_by_user"] is True
        closed = coordination.get("closed_predecessor",
                                  coordination.get("q2_closed_predecessor"))
        assert closed is not None
        predecessor = plan["predecessor"]
        assert closed["label"] == predecessor["label"]
        assert closed["strong_closure_sha256"] == predecessor["strong_closure_sha256"]
        assert closed["release_sha256"] == predecessor["release_sha256"]
        assert closed["future_grant"] is False
        assert closed["no_active_job_or_lease"] is True


def fd_witness(fds):
    rows = []
    for fd, (path, dev, ino) in zip(fds, LEASES):
        st = os.fstat(fd)
        assert (st.st_dev, st.st_ino) == (dev, ino) == (path.stat().st_dev, path.stat().st_ino)
        info = Path(f"/proc/self/fdinfo/{fd}").read_text()
        assert "FLOCK" in info and "WRITE" in info, (str(path), "original FD lost lock")
        rows.append({"fd": fd, "path": str(path), "device": dev, "inode": ino, "fdinfo": info})
    assert len(rows) == 5
    return rows


def run_command(stage, command, args, timeout, masked=False):
    evidence = stage / "evidence"
    tag = command["tag"]
    assert not state()["kfd"], "KFD before command"
    env = os.environ | {"LC_ALL": "C", "TZ": "UTC", "PYTHONNOUSERSITE": "1"}
    if masked:
        env.update({k: "" for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")})
    started_at = utc()
    with (evidence / f"{tag}.stdout").open("xb") as stdout, (evidence / f"{tag}.stderr").open("xb") as stderr:
        child = subprocess.Popen(args, cwd=stage, stdout=stdout, stderr=stderr,
                                 start_new_session=True, env=env)
        ident = pid_identity(child.pid)
        assert ident, "child identity unavailable"
        put(evidence / f"{tag}.child.json", ident)
        started = time.monotonic()
        observations = []
        reason = None
        try:
            while child.poll() is None:
                sample = state()
                observations.append(sample)
                owned = {row["pid"] for row in own_group_members(child.pid)}
                assert set(sample["kfd"]).issubset(set() if masked else owned), "unexpected KFD during command"
                assert time.monotonic() - started < timeout, "command timeout"
                time.sleep(1)
        except BaseException as error:
            reason = repr(error)
            current = pid_identity(child.pid)
            if (child.poll() is None and current and current["start"] == ident["start"]
                    and current["pgrp"] == ident["pgrp"] == child.pid):
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    current = pid_identity(child.pid)
                    if current and current["start"] == ident["start"] and current["pgrp"] == child.pid:
                        os.killpg(child.pid, signal.SIGKILL)
        code = child.wait(timeout=10)
    post_kfd = []
    try:
        post_kfd = drain_owned_kfd(child.pid)
    except BaseException as error:
        reason = (reason + "; " if reason else "") + repr(error)
    put(evidence / f"{tag}.result.json", {"command": args, "exit_code": code,
        "started_at": started_at, "finished_at": utc(), "gpu_masked": masked,
        "guard_error": reason, "observations": observations, "post_child_kfd": post_kfd})
    assert code == 0 and reason is None, (tag, code, reason)
    assert pid_identity(child.pid) is None and not own_group_members(child.pid)
    print(json.dumps({"event": "command_complete", "tag": tag, "exit_code": code, "at": utc()}), flush=True)


def remote():
    fds = []
    admitted = False
    stage = None
    window_deadline = None
    registry = ROOT / "run/gpu-coordination/epochs" / BOOT / "runs.jsonl"
    result = {"run_id": RUN_ID, "plan_sha256": PLAN_SHA, "admitted": False, "passed": False, "error": None}
    try:
        # First: original-FD custody. No source/binary/input is staged beforehand.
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
        bundle = json.loads(sys.stdin.buffer.read())
        plan_bytes = base64.b64decode(bundle["plan"], validate=True)
        assert sha(plan_bytes) == PLAN_SHA
        plan = json.loads(plan_bytes)
        predecessor = plan["predecessor"]
        predecessor_label = predecessor["label"]
        predecessor_release_sha = predecessor["release_sha256"]
        predecessor_strong_sha = predecessor["strong_closure_sha256"]
        predecessor_strong_data = base64.b64decode(
            bundle["files"]["predecessor_strong"], validate=True)
        assert sha(predecessor_strong_data) == predecessor_strong_sha
        predecessor_strong_receipt = json.loads(predecessor_strong_data)
        assert predecessor_strong_receipt["passed"] is True
        assert len(predecessor_strong_receipt["original_fds"]) == 5
        before = state()
        assert not before["kfd"], "KFD occupied"
        tail = json.loads(registry.read_text().splitlines()[-1])
        assert tail["event"] == "window_release" and tail["label"] == predecessor_label
        assert tail["future_grant"] is False
        assert sha(Path(tail["receipt"]).read_bytes()) == tail["receipt_sha256"] == predecessor_release_sha
        assert plan["run_id"] == RUN_ID and plan["host"] == "192.168.5.157"
        assert plan["predecessor"]["strong_closure_sha256"] == predecessor_strong_sha
        assert len(plan["commands"]) == 2 and len(plan["input_preflights"]) == 2
        previous_registry_sha = sha(registry.read_bytes())
        if plan.get("previous_registry_sha256"):
            assert previous_registry_sha == plan["previous_registry_sha256"]
        assert plan["runner_sha256"] == sha(bundle["runner_source"].encode())
        assert plan["reviewer_sha256"] == sha(bundle["review_source"].encode())
        assert bundle["coordination"]["plan_sha256"] == PLAN_SHA
        validate_coordination(plan, bundle["coordination"], PLAN_SHA)
        prior_retirement = verify_prior_retirement(plan)
        staged_data = {}
        for key, spec in list(plan["binaries"].items()) + list(plan["inputs"].items()):
            data = base64.b64decode(bundle["files"][key], validate=True)
            assert sha(data) == spec["sha256"]
            staged_data[key] = data
        stage = ROOT / "run" / RUN_ID
        stage.mkdir(exist_ok=False)
        evidence = stage / "evidence"
        evidence.mkdir()
        put(evidence / "preflight.json", {"state": before, "original_fds": fd_witness(fds),
            "registry_before_sha256": previous_registry_sha, "predecessor": tail,
            "predecessor_strong_sha256": predecessor_strong_sha,
            "predecessor_retirement": prior_retirement})
        admission = {"event": "window_admit", "owner": "synapse-lie-glm", "label": RUN_ID, "at": utc(),
                     "boot_id": BOOT, "plan_sha256": PLAN_SHA, "supervisor": pid_identity(os.getpid()),
                     "receipt": str(evidence / "admission.json")}
        put(evidence / "admission.json", admission)
        append(registry, admission | {"receipt_sha256": sha((evidence / "admission.json").read_bytes())})
        admitted = True
        result["admitted"] = True
        window_deadline = time.monotonic() + plan["window_timeout_seconds"]
        print(json.dumps(admission), flush=True)
        (evidence / "plan.json").write_bytes(plan_bytes)
        (evidence / "runner.py").write_text(bundle["runner_source"])
        (evidence / "reviewer.py").write_text(bundle["review_source"])
        put(evidence / "coordination.json", bundle["coordination"])
        for key, spec in list(plan["binaries"].items()) + list(plan["inputs"].items()):
            data = staged_data[key]
            path = stage / spec["staged_path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
            if key in plan["binaries"]:
                path.chmod(0o700)
        for command in plan["input_preflights"]:
            args = [str(stage / x) if x.startswith(("parent/", "candidate/")) else x for x in command["argv"]]
            remaining = window_deadline - time.monotonic()
            assert remaining > 0, "total window deadline reached before input preflight"
            run_command(stage, command, args, min(30, remaining), masked=True)
        for command in plan["commands"]:
            fd_witness(fds)
            args = [str(stage / x) if x.startswith(("parent/", "candidate/")) else x for x in command["argv"]]
            remaining = window_deadline - time.monotonic()
            assert remaining > 0, "total window deadline reached before benchmark request"
            run_command(stage, command, args, min(plan["command_timeout_seconds_each"], remaining))
        collect(stage, "run-collection.json")
        remaining = window_deadline - time.monotonic()
        assert remaining > 0, "total window deadline reached before independent review"
        run_command(stage, {"tag": "review"}, [sys.executable, "-B", "evidence/reviewer.py"], min(60, remaining), masked=True)
        assert json.loads((evidence / "independent-review.json").read_text())["passed"]
        result["passed"] = True
    except BaseException as error:
        result["error"] = repr(error)
        if stage and (stage / "evidence").is_dir():
            put(stage / "evidence" / "failure.json", {"at": utc(), "error": result["error"]})
    finally:
        closure_errors = []
        try:
            if admitted:
                evidence = stage / "evidence"
                for scan in (1, 2):
                    try:
                        owned = []
                        for path in evidence.glob("*.child.json"):
                            child = json.loads(path.read_text())
                            current = pid_identity(child["pid"])
                            if current and current["start"] == child["start"]:
                                owned.append(current)
                            owned += own_group_members(child["pgrp"])
                        final_state = state(guard=False)
                        if owned:
                            closure_errors.append("owned workload process survives closure")
                        if final_state["kfd"]:
                            closure_errors.append("KFD client survives closure")
                        put(evidence / f"retirement-scan-{scan}.json",
                            {"at": utc(), "owned": owned, "state": final_state, "original_fds": fd_witness(fds)})
                    except BaseException as error:
                        closure_errors.append(repr(error))
                        put(evidence / f"retirement-scan-{scan}.json", {"at": utc(), "error": repr(error)})
                    time.sleep(0.2)
                put(evidence / "strong-closure.json", {"at": utc(), "passed": not closure_errors,
                    "errors": closure_errors, "scope": "All owned workload/reviewer groups, GPU and model; supervisor retains original five FDs until release.",
                    "original_fds": fd_witness(fds), "supervisor": pid_identity(os.getpid()),
                    "task_quality_assessed": False, "containers_created": False})
                if closure_errors:
                    result["passed"] = False
                    result["error"] = "; ".join(closure_errors)
                collect(stage, "collection.json")
        finally:
            released = []
            for fd in reversed(fds):
                st = os.fstat(fd)
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)
                released.append({"fd": fd, "device": st.st_dev, "inode": st.st_ino, "released_at": utc()})
            if admitted:
                event = "window_release" if not closure_errors else "window_abort"
                receipt = stage / "evidence" / ("release.json" if event == "window_release" else "abort.json")
                release = {"event": event, "owner": "synapse-lie-glm", "label": RUN_ID,
                           "at": utc(), "boot_id": BOOT, "receipt": str(receipt), "plan_sha256": PLAN_SHA,
                           "original_fds_released": released, "future_grant": False,
                           "collection_sha256": sha((stage / "evidence/collection.json").read_bytes()),
                           "strong_closure_sha256": sha((stage / "evidence/strong-closure.json").read_bytes()),
                           "passed": result["passed"], "error": result["error"]}
                put(receipt, release)
                append(registry, release | {"receipt_sha256": sha(receipt.read_bytes())})
    print(json.dumps(result, sort_keys=True), flush=True)
    return 0 if result["passed"] else 1


def local(plan_name):
    global PLAN, RUN_ID, REVIEWER
    worktree = Path(__file__).resolve().parent.parent
    assert plan_name.startswith("config/glm53-") and plan_name.endswith("-plan.json")
    PLAN = plan_name
    plan_bytes = (worktree / PLAN).read_bytes()
    plan_sha = sha(plan_bytes)
    plan = json.loads(plan_bytes)
    RUN_ID = plan["run_id"]
    REVIEWER = plan["reviewer"]
    assert RUN_ID.startswith("glm53-") and all(c.islower() or c.isdigit() or c in "-_" for c in RUN_ID)
    assert sha(Path(__file__).read_bytes()) == plan["runner_sha256"]
    reviewer = (worktree / REVIEWER).read_text()
    assert sha(reviewer.encode()) == plan["reviewer_sha256"]
    release_checker_path = worktree / plan["release_checker"]
    release_checker = release_checker_path.read_text()
    assert sha(release_checker.encode()) == plan["release_checker_sha256"]
    coordination = json.loads((worktree / plan["coordination_file"]).read_text())
    validate_coordination(plan, coordination, plan_sha)
    for declaration in coordination.get("peer_declarations", {}).values():
        assert sha(declaration["message"].encode()) == declaration["message_sha256"]
        assert declaration["plan_sha256"] == plan_sha
    for name, expected in plan["source_pins"].items():
        assert sha((worktree / name).read_bytes()) == expected, name
    bundle = {"plan": base64.b64encode(plan_bytes).decode(), "runner_source": Path(__file__).read_text(),
              "review_source": reviewer, "coordination": coordination, "files": {}}
    for key, spec in list(plan["binaries"].items()) + list(plan["inputs"].items()):
        data = (worktree / spec["path"]).read_bytes()
        assert sha(data) == spec["sha256"], key
        bundle["files"][key] = base64.b64encode(data).decode()
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
               "paperboy@192.168.5.157", "python3 -c " + shlex.quote(Path(__file__).read_text()) + " --remote " + plan_sha + " " + RUN_ID]
    evidence = worktree / "evidence" / RUN_ID
    evidence.mkdir(exist_ok=True)
    put(evidence / "local-invocation.json", {"at": utc(), "plan_sha256": plan_sha,
        "runner_sha256": plan["runner_sha256"], "scope": plan["scope"], "remote_stage": str(ROOT / "run" / RUN_ID)})
    with (evidence / "ssh.stdout").open("xb") as out, (evidence / "ssh.stderr").open("xb") as err:
        # Remote per-command watchdog remains in charge; a local observer timeout
        # must not drop the keeper's lease while an owned model child is alive.
        result = subprocess.run(command, input=json.dumps(bundle).encode(), stdout=out, stderr=err)
    put(evidence / "ssh-result.json", {"at": utc(), "exit_code": result.returncode})
    if result.returncode == 0:
        verify_command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                          "paperboy@192.168.5.157",
                          "python3 -c " + shlex.quote(release_checker) + " " + RUN_ID + " " + plan_sha]
        with (evidence / "external-release-check.stdout").open("xb") as out, \
                (evidence / "external-release-check.stderr").open("xb") as err:
            verify = subprocess.run(verify_command, stdout=out, stderr=err)
        put(evidence / "external-release-check.result.json", {
            "at": utc(), "exit_code": verify.returncode,
            "release_checker_sha256": sha(release_checker.encode())})
        result_code = verify.returncode
    else:
        result_code = result.returncode
    print(json.dumps({"ssh_exit_code": result.returncode,
                      "external_release_check_exit_code": result_code if result.returncode == 0 else None,
                      "evidence": str(evidence)}), flush=True)
    return result_code


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--remote":
        PLAN_SHA = sys.argv[2]
        RUN_ID = sys.argv[3]
        assert len(PLAN_SHA) == 64 and all(c in "0123456789abcdef" for c in PLAN_SHA)
        assert RUN_ID.startswith("glm53-") and all(c.islower() or c.isdigit() or c in "-_" for c in RUN_ID)
        raise SystemExit(remote())
    assert len(sys.argv) == 3 and sys.argv[1] == "--plan"
    raise SystemExit(local(sys.argv[2]))
