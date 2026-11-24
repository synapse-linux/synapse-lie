#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bounded CPU-only tracepoint fixture over two newly created private files."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
import traceback
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def temperatures():
    readings = {}
    for device in Path("/sys/class/hwmon").glob("hwmon*"):
        if (device / "name").read_text().strip() not in ("k10temp", "amdgpu"):
            continue
        for node in device.glob("temp*_input"):
            readings[str(node)] = int(node.read_text()) / 1000
    if not readings or max(readings.values()) >= 98:
        raise RuntimeError("thermal guard failed")
    return readings


def identity(pid):
    try:
        text = Path(f"/proc/{pid}/stat").read_text()
        fields = text[text.rfind(")") + 2:].split()
        return dict(pid=pid, start=int(fields[19]), group=int(fields[2]), state=fields[0])
    except FileNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    plan = json.loads((directory / "plan.json").read_text())
    helper = directory / "tracepoint-capture"
    assert os.getuid() == plan["uid"] != 0 and os.getgid() == plan["gid"]
    assert digest(helper) == plan["helper_sha256"]
    assert digest(Path(__file__)) == plan["fixture_sha256"]
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot_id"]
    assert plan["model_access"] is False and plan["GPU_used"] is False
    cpus = sorted(os.sched_getaffinity(0))
    assert 1 <= len(cpus) <= 32
    os.nice(10)
    before = temperatures()
    paths = [directory / "target.bin", directory / "decoy.bin"]
    payload = bytes(range(256)) * 1024
    fds = []
    process, owned, lifecycle = None, [], []
    record = dict(GPU_used=False, model_access=False, global_cache_changed=False,
                  plan_sha256=digest(directory / "plan.json"), temperatures_before=before,
                  private_file_bytes=len(payload), reads=[])
    try:
        for path in paths:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
            fds.append(fd)
            assert os.write(fd, payload) == len(payload)
            os.fsync(fd)
            os.posix_fadvise(fd, 0, len(payload), os.POSIX_FADV_DONTNEED)
        stats = [os.fstat(fd) for fd in fds]
        assert stats[0].st_ino != stats[1].st_ino
        kernel_dev = os.major(stats[0].st_dev) << 20 | os.minor(stats[0].st_dev)
        record["files"] = [dict(path=str(path), inode=st.st_ino, user_dev=st.st_dev,
                                stat_dev_encoded=os.major(st.st_dev) << 20 | os.minor(st.st_dev))
                           for path, st in zip(paths, stats)]
        events, command = [], ["sudo", "-n", "--", str(helper), "--seconds", "30",
                                "--max-bytes", "1048576", "--cpu-list", ",".join(map(str, cpus)),
                                "--uid", str(os.getuid()), "--gid", str(os.getgid())]
        for frozen in plan["events"]:
            probe = subprocess.run(["sudo", "-n", "--", "cat",
                "/sys/kernel/tracing/events/" + frozen["name"] + "/format"],
                capture_output=True, text=True, timeout=5)
            assert probe.returncode == 0 and hashlib.sha256(probe.stdout.encode()).hexdigest() == frozen["format_sha256"]
            if frozen["name"].startswith("syscalls/"):
                expected = dict(common_pid=os.getpid(), fd=fds[0])
                filter_text = f"common_pid == {os.getpid()} && fd == {fds[0]}"
            else:
                expected = dict(i_ino=stats[0].st_ino)
                filter_text = f"i_ino == {stats[0].st_ino}"
                if "filemap_device" in plan:
                    # This identity is a measured same-boot filemap s_dev,
                    # not st_dev translated from stat(2): Btrfs subvolumes
                    # can expose a different anonymous device there.
                    expected.update(s_dev=plan["filemap_device"], common_pid=os.getpid())
                    filter_text += f" && s_dev == {plan['filemap_device']} && common_pid == {os.getpid()}"
            event = dict(frozen, format=probe.stdout, expect=expected, minimum_samples=1)
            events.append(event)
            command += ["--event", str(frozen["id"]), filter_text]
        manifest = dict(clock="CLOCK_MONOTONIC", cpus=cpus, events=events,
                        uid=os.getuid(), gid=os.getgid())
        save(directory / "capture-manifest.json", manifest)
        record["argv"] = command
        with (directory / "capture.bin").open("xb") as output, (directory / "capture.log").open("x") as errors:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                       stderr=errors, start_new_session=True)
            owned.append(identity(process.pid))
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                temperatures()
                lines = (directory / "capture.log").read_text().splitlines()
                if lines and lines[0].startswith("{"):
                    ready = json.loads(lines[0])
                    if ready.get("ready"):
                        break
                if process.poll() is not None:
                    raise RuntimeError("collector stopped before readiness")
                time.sleep(0.05)
            else:
                raise RuntimeError("collector readiness timeout")
            assert ready["uid"] == os.getuid() and ready["gid"] == os.getgid()
            helper_pid = ready["pid"]
            helper_identity = identity(helper_pid)
            record["helper_identity_at_readiness"] = helper_identity
            owned.append(helper_identity)
            # Dropping root makes the collector non-dumpable. Do not relax that
            # protection to inspect /proc/PID/exe: use a read-only root readlink
            # for this exact child, then recheck its PID/start identity.
            executable = subprocess.run(["sudo", "-n", "--", "readlink",
                f"/proc/{helper_pid}/exe"], capture_output=True, text=True, timeout=5)
            record["helper_exe_at_readiness"] = dict(exit_code=executable.returncode,
                stdout=executable.stdout, stderr=executable.stderr)
            assert helper_identity and executable.returncode == 0 and Path(executable.stdout.strip()) == helper, "helper executable identity mismatch"
            assert identity(helper_pid)["start"] == helper_identity["start"], "helper identity changed"
            status = Path(f"/proc/{helper_pid}/status").read_text().splitlines()
            assert next(line for line in status if line.startswith("Uid:")).split()[1:] == [str(os.getuid())] * 4
            # Interleave an unselected file, cold target and warm target. The
            # native inode/dev filter must exclude every decoy event.
            for label, index in [("decoy", 1), ("target-cold", 0), ("target-warm", 0)]:
                temperatures()
                start = time.monotonic_ns()
                actual = os.pread(fds[index], len(payload), 0)
                end = time.monotonic_ns()
                assert actual == payload
                record["reads"].append(dict(label=label, pid=os.getpid(), tid=os.getpid(),
                                           start_ns=start, end_ns=end, bytes=len(actual)))
            assert identity(helper_pid) == helper_identity or (
                identity(helper_pid) and identity(helper_pid)["start"] == helper_identity["start"])
            os.kill(helper_pid, signal.SIGUSR1)
            record["collector_exit_code"] = process.wait(timeout=35)
        lifecycle = [json.loads(line) for line in (directory / "capture.log").read_text().splitlines()]
        assert record["collector_exit_code"] == 0 and lifecycle[-1]["samples"] > 0
        record["captured_successfully"] = True
    except Exception as error:
        record["captured_successfully"] = False
        record["error"] = repr(error)
        record["traceback"] = traceback.format_exc()
    finally:
        if process is not None and process.poll() is None:
            # The collector has its own 30-second deadline plus a five-second
            # alarm; do not signal an unverified root sudo monitor or a peer.
            try:
                record["collector_exit_code"] = process.wait(timeout=40)
            except subprocess.TimeoutExpired:
                record["unretired_collector"] = True
        for fd in fds:
            os.close(fd)
        record["owned_identities"] = owned
        scans = []
        for _ in range(2):
            scans.append([identity(item["pid"]) for item in owned if item])
            time.sleep(0.1)
        record["retirement_scans"] = scans
        record["retired"] = all(not item or all(item["start"] != old["start"] or item["pid"] != old["pid"]
            for old in owned if old) for scan in scans for item in scan)
        record["temperatures_after"] = temperatures()
        record["complete"] = record.get("captured_successfully", False) and record["retired"]
        record["lifecycle"] = lifecycle
        save(directory / "fixture-result.json", record)
    print(json.dumps(record, sort_keys=True))
    raise SystemExit(0 if record["complete"] else 1)


if __name__ == "__main__":
    main()
