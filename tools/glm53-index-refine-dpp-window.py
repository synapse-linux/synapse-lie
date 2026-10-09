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
PLAN = "config/glm53-index-refine-dpp-157-r1-plan.json"
PLAN_SHA = "2c3ddcff94c1d9e384722a9e507e19e67cbd8af36015331132936b4f52ab3ff5"
BOOT = "be3e89fd-955b-47a4-a385-11c3ad98bb78"
PREDECESSOR_RELEASE = "e0817c6bd8adabfda7242d26ebcdf11025e0094f1dad42d36f5093e37cc6a31c"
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
    run_id = "glm53-index-refine-dpp-157-20261010-r1"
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
        assert tail["event"] == "window_release" and tail["label"] == "halo-original-core19-q2-full-20261009-r7"
        assert tail["receipt_sha256"] == PREDECESSOR_RELEASE
        assert sha(Path(tail["receipt"]).read_bytes()) == PREDECESSOR_RELEASE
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
        (evidence / "plan.json").write_bytes(plan_bytes)
        put(evidence / "source-binding.json", {"runner_sha256": bundle["runner_sha256"],
                                                "plan_sha256": PLAN_SHA})
        for arm in ("OFF", "ON"):
            folder = stage / arm.lower()
            folder.mkdir()
            data = base64.b64decode(bundle[arm])
            assert sha(data) == plan["binaries"][arm]["sha256"]
            path = folder / "fixture"
            path.write_bytes(data)
            path.chmod(0o700)
        for arm in ("OFF", "ON"):
            folder = stage / arm.lower()
            assert (folder / "fixture").is_file()
            run_arm_staged(stage, plan, arm)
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
                        for arm in ("OFF", "ON"):
                            path = evidence / f"{arm.lower()}.child.json"
                            if path.exists():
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


def run_arm_staged(stage, plan, arm):
    # Reuse the monitored runner while keeping the stage-after-admission fixture.
    folder = stage / arm.lower()
    evidence = stage / "evidence"
    args = [str(folder / "fixture"), "--refine-dpp-dump", *CASES]
    assert not state()["kfd"], "foreign KFD before command"
    with (evidence / f"{arm.lower()}.stdout").open("xb") as stdout, (evidence / f"{arm.lower()}.stderr").open("xb") as stderr:
        child = subprocess.Popen(args, cwd=folder, stdout=stdout, stderr=stderr,
                                 start_new_session=True, env=os.environ | {"LC_ALL": "C", "TZ": "UTC"})
        ident = pid_identity(child.pid)
        put(evidence / f"{arm.lower()}.child.json", ident)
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
            if child.poll() is None and pid_identity(child.pid) == ident:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
        code = child.wait()
    post_kfd = []
    try:
        post_kfd = drain_owned_kfd(child.pid)
    except BaseException as error:
        reason = (reason + "; " if reason else "") + repr(error)
    put(evidence / f"{arm.lower()}.result.json", {"command": args, "exit_code": code,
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
    review_source = ("from pathlib import Path\n"
                     "import json,hashlib\n"
                     "p=json.loads(Path('evidence/plan.json').read_text())\n"
                     "for arm in ('OFF','ON'):\n"
                     " assert hashlib.sha256(Path(arm.lower()+'/fixture').read_bytes()).hexdigest()==p['binaries'][arm]['sha256']\n"
                     " rows=[json.loads(x) for x in Path('evidence/'+arm.lower()+'.stdout').read_text().splitlines()]\n"
                     " assert len(rows)==3 and all(x['equal_f32_bytes'] and not x['original_weights'] for x in rows)\n"
                     " assert [(x['position'],x['tokens'],x['fallback'],x['floor']) for x in rows]==[(131055,17,False,False),(131071,1,True,False),(131055,17,False,True)]\n"
                     " assert rows[1]['passing_rows']==32768 and rows[2]['passing_rows']==8704\n"
                     "for name,size in p['expected_dump_bytes'].items():\n"
                     " a=Path('off')/name; b=Path('on')/name\n"
                     " assert a.stat().st_size==b.stat().st_size==size and a.read_bytes()==b.read_bytes(),name\n"
                     "Path('evidence/independent-review.json').write_text(json.dumps({'pass':True,'cases':{n:hashlib.sha256((Path('off')/n).read_bytes()).hexdigest() for n in p['expected_dump_bytes']}})+'\\n')\n")
    bundle["review_source"] = review_source
    command = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
               "paperboy@192.168.5.157", "python3 -c " + shlex.quote(Path(__file__).read_text()) + " --remote"]
    result = subprocess.run(command, input=json.dumps(bundle).encode(), capture_output=True, timeout=900)
    print(json.dumps({"ssh_exit_code": result.returncode, "stdout": result.stdout.decode(errors="replace"),
                      "stderr": result.stderr.decode(errors="replace")}, sort_keys=True))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(remote() if sys.argv[1:] == ["--remote"] else local())
