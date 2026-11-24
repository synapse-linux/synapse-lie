# SPDX-License-Identifier: MIT
"""Bounded CPU-only calibration on two new private compressed files.

Only these files receive DONTNEED. No model access, global cache/settings
change, GPU operation, installation or foreign process signal is performed.
"""
import argparse
import fcntl
import hashlib
import json
import os
import signal
import struct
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


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        return dict(pid=pid, start=int(fields[19]), group=int(fields[2]), state=fields[0])
    except (FileNotFoundError, ProcessLookupError):
        return None


def temperatures(check=True):
    values = {}
    for device in Path("/sys/class/hwmon").glob("hwmon*"):
        if (device / "name").read_text().strip() in ("k10temp", "amdgpu"):
            for node in device.glob("temp*_input"):
                values[str(node)] = int(node.read_text()) / 1000
    if check and (not values or max(values.values()) >= 100):
        raise RuntimeError("100 C thermal guard failed")
    return values


def extents(fd, length):
    count = 256
    memory = bytearray(32 + count * 56)
    struct.pack_into("<QQIIII", memory, 0, 0, length, 1, 0, count, 0)
    fcntl.ioctl(fd, 0xC020660B, memory, True)
    _, _, flags, mapped, capacity, reserved = struct.unpack_from("<QQIIII", memory)
    assert 0 < mapped <= capacity == count and not reserved
    result = []
    for i in range(mapped):
        logical, physical, size, _, _, extent_flags, _, _, _ = struct.unpack_from("<5Q4I", memory, 32 + i * 56)
        result.append(dict(logical=logical, physical=physical, length=size, flags=extent_flags))
    assert all(e["flags"] & 8 for e in result), "private files are not encoded; do not change filesystem policy"
    assert sum(e["length"] for e in result) >= length
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    directory = args.directory.resolve()
    plan_path = directory / "plan.json"
    plan = json.loads(plan_path.read_text())
    assert os.getuid() == plan["uid"] != 0 and os.getgid() == plan["gid"]
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot_id"]
    assert plan["GPU_used"] is False and plan["model_access"] is False
    for name, value in plan["staged_sha256"].items():
        assert digest(directory / name) == value, "staged identity differs: " + name
    os.nice(10)
    record = dict(plan_sha256=digest(plan_path), GPU_used=False, model_access=False,
                  settings_changed=False, global_cache_changed=False,
                  temperatures_before=temperatures(), captures=[], owned=[])
    fds = []
    try:
        payload = bytes(range(256)) * (plan["bytes_per_file"] // 256)
        assert len(payload) == plan["bytes_per_file"] <= 1048576
        record["files"] = []
        for name in ("target.bin", "decoy.bin"):
            fd = os.open(directory / name, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o600)
            fds.append(fd)
            assert os.write(fd, payload) == len(payload)
            os.fsync(fd)
            st = os.fstat(fd)
            record["files"].append(dict(name=name, inode=st.st_ino, stat_device=st.st_dev,
                                        sha256=hashlib.sha256(payload).hexdigest(),
                                        encoded_extents=extents(fd, len(payload))))
        assert record["files"][0]["inode"] != record["files"][1]["inode"]
        for label, device, root_id, expected_exit in (("target", plan["filemap_device"], plan["root_id"], 0),
                    ("wrong-device", plan["filemap_device"] + 1, plan["root_id"], 1),
                    ("wrong-root", plan["filemap_device"], plan["root_id"] + 1, 1)):
            config = dict(inode=record["files"][0]["inode"], device=device, begin=0,
                          end=len(payload), cookie=plan["cookie"], root_id=root_id)
            save(directory / f"{label}-config.json", config)
            command = ["sudo", "-n", "--", str(directory / "decompression-capture"),
                       "--object", str(directory / "decompression-probe.bpf.o"),
                       "--seconds", str(plan["collector_seconds"]), "--max-events", "10000",
                       "--uid", str(os.getuid()), "--gid", str(os.getgid())]
            for key, value in config.items():
                command += ["--" + key.replace("_", "-"), str(value)]
            capture = dict(label=label, argv=command, reads=[], expected_exit_code=expected_exit)
            record["captures"].append(capture)
            helper = None
            with (directory / f"{label}.capture").open("xb") as output, (directory / f"{label}.log").open("x") as log:
                process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=output,
                                           stderr=log, start_new_session=True)
                record["owned"].append(identity(process.pid))
                try:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        temperatures()
                        lines = (directory / f"{label}.log").read_text().splitlines()
                        ready = [json.loads(line) for line in lines if line.startswith('{"ready":true')]
                        if ready:
                            helper = identity(ready[0]["pid"])
                            record["owned"].append(helper)
                            assert helper and ready[0]["uid"] == os.getuid() and ready[0]["gid"] == os.getgid()
                            capture["ready"] = ready[0]
                            readlink = subprocess.run(["sudo", "-n", "--", "readlink",
                                f"/proc/{helper['pid']}/exe"], text=True, capture_output=True, timeout=5)
                            assert readlink.returncode == 0 and Path(readlink.stdout.strip()) == directory / "decompression-capture"
                            break
                        if process.poll() is not None:
                            raise RuntimeError("collector failed before readiness")
                        time.sleep(0.025)
                    else:
                        raise RuntimeError("collector readiness timeout")
                    for read_label, index, cold in (("decoy-cold", 1, True), ("target-cold", 0, True),
                                                    ("target-warm", 0, False), ("target-cold-repeat", 0, True)):
                        capture.setdefault("temperatures", []).append(temperatures())
                        if cold:
                            # Each fd belongs to a new O_EXCL private fixture file.
                            os.posix_fadvise(fds[index], 0, len(payload), os.POSIX_FADV_DONTNEED)
                        start = time.monotonic_ns()
                        actual = os.pread(fds[index], len(payload), 0)
                        end = time.monotonic_ns()
                        assert actual == payload, "complete private payload mismatch"
                        capture["reads"].append(dict(label=read_label, start_ns=start, end_ns=end,
                                                     inode=record["files"][index]["inode"], bytes=len(actual)))
                    live = identity(helper["pid"])
                    assert live and live["start"] == helper["start"]
                    os.kill(helper["pid"], signal.SIGUSR1)
                finally:
                    # Owned collector's own bounded alarm applies even before readiness.
                    capture["actual_exit_code"] = process.wait(timeout=plan["collector_seconds"] + 20)
                assert capture["actual_exit_code"] == expected_exit, "unexpected capture exit"
            lines = (directory / f"{label}.log").read_text().splitlines()
            lifecycle = [json.loads(line) for line in lines if line.startswith("{")]
            save(directory / f"{label}-lifecycle.json", lifecycle)
        record["fixture_checks_passed"] = True
    except Exception as error:
        record["fixture_checks_passed"] = False
        record["error"] = repr(error)
        record["traceback"] = traceback.format_exc()
    finally:
        for fd in fds:
            os.close(fd)
        scans = []
        for _ in range(2):
            scans.append([identity(item["pid"]) for item in record["owned"] if item])
            time.sleep(0.1)
        record["retirement_scans"] = scans
        record["retired"] = all(not item or all(item["pid"] != old["pid"] or item["start"] != old["start"]
            for old in record["owned"] if old) for scan in scans for item in scan)
        record["temperatures_after"] = temperatures(check=False)
        record["complete"] = record.get("fixture_checks_passed", False) and record["retired"]
        save(directory / "fixture-result.json", record)
    print(json.dumps(record, sort_keys=True))
    raise SystemExit(0 if record["complete"] else 1)


if __name__ == "__main__":
    main()
