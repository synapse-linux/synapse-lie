#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run a frozen GLM comparison on .157 under the existing five GPU leases."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sparse_fp64_only(summary):
    return (isinstance(summary, dict) and
            summary.get("sparse_prefill") is True and
            summary.get("cases") == 4 and
            summary.get("original_model") is False and
            type(summary.get("FP64_outside")) is int and
            summary["FP64_outside"] > 0 and
            summary.get("pass") is False)


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def identity(pid):
    try:
        parts = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except FileNotFoundError:
        return None
    return dict(pid=pid, state=parts[0], group=int(parts[2]), start=int(parts[19]))


MODEL_FIELDS = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns", "st_atime_ns")
STAGE_NAMES = ("numeric", "control", "candidate", "numeric-control",
               "numeric-candidate", "quality-control", "quality-candidate",
               "saved-index-control", "lossless-imports", "all-imports",
               "lossless-head64", "numeric-head64", "quality-lossless-head64",
               "quality-lossless-imports", "quality-all-imports",
               "core-saved-index-control", "core-lossless-imports",
               "core-all-imports", "core-lossless-head64",
               "q8-placement", "q8-report")


def model_stat(path):
    status = path.stat()
    return {key: getattr(status, key) for key in MODEL_FIELDS}


def probe(plan, guard=True):
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    assert boot == plan["boot"], "Boot changed"
    kfd = sorted(int(name) for name in os.listdir("/sys/class/kfd/kfd/proc"))
    cpu = [int(value.read_text()) / 1000
           for directory in Path("/sys/class/hwmon").glob("hwmon*")
           if (directory / "name").read_text().strip() == "k10temp"
           for value in directory.glob("temp*_input")]
    assert cpu, "No CPU temperature sensor"
    if guard:
        assert max(cpu) <= plan["cpu_limit_celsius"], ("CPU thermal limit", cpu)
    memory = next(int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines()
                  if line.startswith("MemAvailable:"))
    if guard:
        assert memory >= plan["minimum_available_memory_bytes"], ("Insufficient RAM", memory)
    return dict(at=now(), boot=boot, kfd_clients=kfd, cpu_celsius=cpu,
                available_memory_bytes=memory)


def append(registry, event):
    with registry.open("a") as stream:
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def run_child(plan, stage, out, item):
    executable = stage / item["executable"]
    args = [str(executable), *item["args"]]
    name = item["name"]
    assert name in STAGE_NAMES
    assert item["executable"] in STAGE_NAMES
    before = probe(plan)
    assert not before["kfd_clients"], "GPU became occupied"
    reason = None
    observations = []
    with (out / f"{name}.stdout").open("xb") as stdout, (out / f"{name}.stderr").open("xb") as stderr:
        child = subprocess.Popen(args, cwd=stage, stdout=stdout, stderr=stderr,
                                 start_new_session=True, env=os.environ | {"LC_ALL": "C", "TZ": "UTC"})
        original = identity(child.pid)
        save(out / f"{name}.child.json", original)
        start = time.monotonic()
        try:
            while child.poll() is None:
                observation = probe(plan)
                observations.append(observation)
                assert all(pid == child.pid for pid in observation["kfd_clients"]), "Foreign GPU client"
                if time.monotonic() - start > item["timeout_seconds"]:
                    raise TimeoutError(f"{name} timed out")
                time.sleep(0.5)
        except BaseException as error:
            reason = repr(error)
            if child.poll() is None:
                current = identity(child.pid)
                assert current and current["start"] == original["start"]
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
        code = child.wait()
    save(out / f"{name}.result.json", dict(command=args, exit_code=code,
         guard_reason=reason, started=before["at"], finished=now(),
         cpu_peak=max((max(row["cpu_celsius"]) for row in observations), default=max(before["cpu_celsius"]))))
    assert identity(child.pid) is None, "Owned child remains"
    groups = [entry for entry in Path("/proc").iterdir() if entry.name.isdecimal()
              if (state := identity(int(entry.name))) and state["group"] == child.pid]
    assert not groups, "Owned process group remains"
    for attempt in range(30):
        after = probe(plan, guard=False)
        if not after["kfd_clients"]:
            break
        assert after["kfd_clients"] == [child.pid], "Foreign GPU client after run"
        time.sleep(0.1)
    save(out / f"{name}.postflight.json", after)
    assert not after["kfd_clients"], "GPU client did not retire"
    assert model_stat(Path(plan["model_path"])) == plan["model_stat"], "Model metadata changed"
    passed = code == 0 and reason is None
    diagnostic = False
    if not passed and code == 1 and reason is None and item.get("continue_on_fp64_outside"):
        try:
            summary = json.loads((out / f"{name}.stdout").read_text().splitlines()[-1])
            diagnostic = (summary.get("dense_q8") is True and
                          summary.get("wide_only") is True and
                          summary.get("group_single_full_bytes_equal") is True and
                          summary.get("independent_preparation_differences") == 0 and
                          summary.get("FP64_outside", 0) > 0 and
                          summary.get("pass") is False)
        except (IndexError, ValueError):
            diagnostic = False
    if not passed and code == 1 and reason is None and item.get("continue_on_sparse_fp64_outside"):
        try:
            summary = json.loads((out / f"{name}.stdout").read_text().splitlines()[-1])
            diagnostic = sparse_fp64_only(summary)
        except (IndexError, ValueError):
            diagnostic = False
    return dict(exit_code=code, passed=passed, continue_after=passed or diagnostic,
                fp64_diagnostic=diagnostic)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    args = parser.parse_args()
    plan_path = Path(args.plan).resolve()
    plan = json.loads(plan_path.read_text())
    assert plan["schema"] == "synapse-lie.glm53-gpu157-window.v1"
    stage = Path(plan["stage"]).resolve()
    assert stage.is_dir() and plan_path.parent == stage
    assert stage.is_relative_to(Path("/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run"))
    out = stage / "evidence"
    out.mkdir(exist_ok=False)
    acquired = []
    admitted = False
    reason = None
    results = {}
    try:
        save(out / "preflight.json", probe(plan))
        assert not json.loads((out / "preflight.json").read_text())["kfd_clients"]
        assert model_stat(Path(plan["model_path"])) == plan["model_stat"]
        for name, expected in plan["files"].items():
            assert name in STAGE_NAMES + ("physical-ids.json", "runner.py")
            assert digest(stage / name) == expected, f"Staged file changed: {name}"
        registry = Path(plan["epoch"]) / "runs.jsonl"
        for entry in plan["leases"]:
            path = Path(entry["path"])
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                status = os.fstat(fd)
                assert [status.st_dev, status.st_ino] == entry["identity"], f"Lease changed: {path}"
                assert path.stat().st_ino == status.st_ino
                acquired.append(fd)
            except BaseException:
                os.close(fd)
                raise
        assert digest(registry) == plan["previous_registry_sha256"], "Registry advanced"
        rows = [json.loads(line) for line in registry.read_text().splitlines()]
        assert rows[-1]["event"] == "window_release", "GPU window is owned"
        current = probe(plan)
        assert not current["kfd_clients"], "GPU occupied before admission"
        admission = dict(event="window_admit", owner="synapse-lie-glm",
                         label=plan["run_id"], at=now(), boot_id=plan["boot"],
                         receipt=str(out / "admission.json"), plan_sha256=digest(plan_path),
                         supervisor=identity(os.getpid()))
        save(out / "admission.json", admission)
        admission["receipt_sha256"] = digest(out / "admission.json")
        append(registry, admission)
        admitted = True
        for item in plan["commands"]:
            results[item["name"]] = run_child(plan, stage, out, item)
            if not results[item["name"]]["continue_after"]:
                break
    except BaseException as error:
        reason = repr(error)
        save(out / "failure.json", dict(at=now(), reason=reason))
    finally:
        if admitted:
            closure_error = None
            try:
                final = probe(plan, guard=False)
                assert not final["kfd_clients"], "GPU client remains"
                assert model_stat(Path(plan["model_path"])) == plan["model_stat"], "Model metadata changed"
            except BaseException as error:
                closure_error = repr(error)
            artifacts = {str(path.relative_to(out)): digest(path) for path in out.iterdir() if path.is_file()}
            save(out / "collection.json", dict(at=now(), artifacts=artifacts,
                 closure_error=closure_error,
                 all_commands_passed=all(item["passed"] for item in results.values()) and
                                     len(results) == len(plan["commands"])))
            event_name = "window_release" if closure_error is None else "window_abort"
            receipt = out / ("release.json" if closure_error is None else "abort.json")
            release = dict(event=event_name, owner="synapse-lie-glm",
                           label=plan["run_id"], at=now(), boot_id=plan["boot"],
                           receipt=str(receipt), collection_sha256=digest(out / "collection.json"),
                           command_results=results, failure=reason, closure_error=closure_error)
            save(receipt, release)
            release["receipt_sha256"] = digest(receipt)
            append(registry, release)
        for fd in reversed(acquired):
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    print(json.dumps(dict(admitted=admitted, results=results, failure=reason)))
    return 0 if admitted and reason is None and closure_error is None and len(results) == len(plan["commands"]) and all(item["passed"] for item in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
