# SPDX-License-Identifier: MIT
"""Calibrate read identity and wait accounting on two new private CPU files."""
import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

_getcpu=ctypes.CDLL(None,use_errno=True).sched_getcpu
_getcpu.argtypes=[]
_getcpu.restype=ctypes.c_int


def cpu():
    result=_getcpu()
    if result<0:raise OSError(ctypes.get_errno(),'sched_getcpu')
    return result


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True, type=Path)
    args = parser.parse_args()
    directory = args.directory.resolve()
    plan = json.loads((directory / "plan.json").read_text())
    common = load("private_common", directory / "private-common.py")
    decoder = load("read_wait", directory / "read-wait-decode.py")
    for name, digest in plan["staged_sha256"].items():
        assert common.digest(directory / name) == digest, name
    assert plan["GPU_used"] is False and plan["model_access"] is False
    assert os.getuid() == plan["uid"] != 0 and os.getgid() == plan["gid"]
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip() == plan["boot_id"]
    assert common.digest(Path("/sys/kernel/btf/vmlinux")) == plan["BTF_sha256"]
    registry = Path(plan["registry_path"])
    assert common.digest(registry) == plan["registry_sha256"]
    assert not list(Path("/sys/class/kfd/kfd/proc").iterdir())
    os.nice(10)
    record = dict(plan_sha256=common.digest(directory / "plan.json"), GPU_used=False, model_access=False,
                  temperatures_before=common.temperatures(), owned=[], captures=[], files=[])
    fds = []
    try:
        length = plan["bytes_per_file"]
        assert length == 1048576
        payload = bytes(range(256)) * (length // 256)
        for name in ("target.bin", "decoy.bin"):
            fd = os.open(directory / name, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600)
            fds.append(fd)
            assert os.write(fd, payload) == length
            os.fsync(fd)
            stat = os.fstat(fd)
            record["files"].append(dict(name=name, inode=stat.st_ino, stat_device=stat.st_dev,
                sha256=hashlib.sha256(payload).hexdigest(), encoded_extents=common.extents(fd, length)))
        assert record["files"][0]["inode"] != record["files"][1]["inode"]
        for label in ("target", "parallel", "wrong-device", "wrong-root", "wrong-tgid"):
            config = dict(inode=record["files"][0]["inode"], device=plan["filemap_device"],
                root_id=plan["root_id"], begin=262144, end=786432, cookie=plan["cookie"], tgid=os.getpid())
            if label == "wrong-device": config["device"] += 1
            if label == "wrong-root": config["root_id"] += 1
            if label == "wrong-tgid": config["tgid"] = 2147483647
            common.save(directory / (label + "-config.json"), config)
            command = ["sudo", "-n", "--", str(directory / "read-wait-capture"),
                "--object", str(directory / "read-wait-probe.bpf.o"), "--seconds", "15",
                "--max-events", "200000", "--uid", str(os.getuid()), "--gid", str(os.getgid())]
            for key, value in config.items(): command += ["--" + key.replace("_", "-"), str(value)]
            capture = dict(label=label, argv=command, reads=[])
            record["captures"].append(capture)
            helper = None
            with (directory / (label + ".capture")).open("xb") as out, (directory / (label + ".log")).open("x") as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=out, stderr=log, start_new_session=True)
                record["owned"].append(common.identity(child.pid))
                try:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        common.temperatures()
                        ready = [json.loads(x) for x in (directory / (label + ".log")).read_text().splitlines()
                                 if x.startswith('{"ready":true')]
                        if ready:
                            r = ready[0]
                            helper = common.identity(r["pid"])
                            record["owned"].append(helper)
                            assert helper and r["uid"] == os.getuid() and r["gid"] == os.getgid()
                            capture["ready"] = r
                            checked = subprocess.run(["sudo", "-n", "--", "readlink", f"/proc/{helper['pid']}/exe"],
                                                     capture_output=True, text=True, timeout=5)
                            assert checked.returncode == 0 and checked.stdout.strip() == str(directory / "read-wait-capture")
                            break
                        assert child.poll() is None, "collector stopped before readiness"
                        time.sleep(.025)
                    else: raise TimeoutError("collector readiness")
                    # The exact target range contains three reads. Decoy and
                    # out-of-range reads must produce no target records.
                    cases = [("decoy",1,262144,True),("before-range",0,0,True),
                             ("target-cold",0,262144,True),("target-warm",0,262144,False),
                             ("target-boundary",0,524288,True),("after-range",0,786432,True)]
                    for name, index, offset, cold in cases:
                        common.temperatures()
                        if cold: os.posix_fadvise(fds[index], 0, length, os.POSIX_FADV_DONTNEED)
                        enter_cpu=cpu()
                        start = time.monotonic_ns()
                        actual = os.pread(fds[index], 262144, offset)
                        end = time.monotonic_ns()
                        exit_cpu=cpu()
                        assert actual == payload[offset:offset+262144]
                        capture["reads"].append(dict(label=name, start_ns=start, end_ns=end,
                            inode=record["files"][index]["inode"], offset=offset, bytes=len(actual),
                            tid=threading.get_native_id(), fd=fds[index],enter_cpu=enter_cpu,exit_cpu=exit_cpu))
                    if label == "parallel":
                        # Exercise migration/wakeup races with the model's reader
                        # count, using only this private file and exact payloads.
                        stop = threading.Event()
                        def worker(index):
                            brackets=[]
                            for i in range(512):
                                if stop.is_set():
                                    raise RuntimeError("private reader stopped")
                                offset=262144+((i*811+index*1301) % (524288-320))
                                if i % 8 == 0:
                                    os.posix_fadvise(fds[0],262144,524288,os.POSIX_FADV_DONTNEED)
                                enter_cpu=cpu()
                                start=time.monotonic_ns()
                                actual=os.pread(fds[0],320,offset)
                                end=time.monotonic_ns()
                                exit_cpu=cpu()
                                assert actual==payload[offset:offset+320]
                                brackets.append(dict(label='target-parallel',start_ns=start,end_ns=end,
                                    offset=offset,bytes=320,tid=threading.get_native_id(),fd=fds[0],
                                    enter_cpu=enter_cpu,exit_cpu=exit_cpu))
                            return brackets
                        with ThreadPoolExecutor(max_workers=32) as pool:
                            futures = [pool.submit(worker, index) for index in range(32)]
                            pending = set(futures)
                            deadline = time.monotonic() + 10
                            try:
                                while pending:
                                    common.temperatures()
                                    assert child.poll() is None, "collector stopped during private reads"
                                    if time.monotonic() >= deadline:
                                        raise TimeoutError("private parallel reads")
                                    done, pending = wait(pending, timeout=.1)
                                    for future in done:
                                        future.result()
                                parallel=[r for f in futures for r in f.result()]
                                capture['parallel_reads'] = len(parallel)
                                capture['reads'].extend(parallel)
                            finally:
                                stop.set()
                finally:
                    if helper and child.poll() is None:
                        live = common.identity(helper["pid"])
                        if live and live["start"] == helper["start"]: os.kill(helper["pid"], signal.SIGUSR1)
                    capture["actual_exit_code"] = child.wait(timeout=35)
            lifecycle = [json.loads(line) for line in (directory / (label + ".log")).read_text().splitlines()
                         if line.startswith("{")]
            common.save(directory / (label + "-lifecycle.json"), lifecycle)
            final = lifecycle[-1]
            assert final["links_closed"] and final["frames_drained"]
            assert all(final[k] == 0 for k in decoder.ERRORS)
            decoder.v4_accounting(lifecycle[0],final)
            if label in ("target", "parallel"):
                assert capture["actual_exit_code"] == 0
                result = decoder.decode((directory / (label + ".capture")).read_bytes(), config, lifecycle, keep_records=True)
                assert result["reads"] == 3+capture.get('parallel_reads',0) and result["wait_events"] > 0 and result["failed_or_short_reads"] == 0
                expected = [r for r in capture["reads"] if r["label"].startswith("target-")]
                # All parallel reads carry independent user brackets, not merely
                # an expected total that could hide compensating omissions.
                wrappers=[dict(kind=0,tid=r['tid'],fd=r['fd'],offset=r['offset'],requested=r['bytes'],
                    returned=r['bytes'],saved_errno=0,begin=r['start_ns'],end=r['end_ns'],
                    enter_cpu=r['enter_cpu'],exit_cpu=r['exit_cpu']) for r in expected]
                association=decoder.associate_reads(result,wrappers)
                common.save(directory/(label+'-association.json'),association)
                assert association['complete'] and association['matched']==len(expected)
                assert final['rejected_inode']>=1 and final['rejected_range']>=2
                common.save(directory / (label+"-review.json"), result)
            else:
                assert capture["actual_exit_code"] == 1 and final["selected"] == final["completed"] == final["samples"] == 0
                assert (directory / (label + ".capture")).read_bytes() == b"LIERDW04"
                if label=='wrong-device':assert final['rejected_device']>=5
                elif label=='wrong-root':assert final['rejected_root']>=5
                else:assert final['entries']==0
        record["checks_passed"] = True
    except BaseException as error:
        record.update(checks_passed=False, error=repr(error), traceback=traceback.format_exc())
    finally:
        for fd in fds: os.close(fd)
        scans = []
        for _ in range(2):
            scans.append([common.identity(old["pid"]) for old in record["owned"] if old])
            time.sleep(.1)
        record["retirement_scans"] = scans
        record["retired"] = all(not live or all(live["pid"] != old["pid"] or live["start"] != old["start"]
            for old in record["owned"] if old) for scan in scans for live in scan)
        record["registry_unchanged"] = common.digest(registry) == plan["registry_sha256"]
        record["KFD_empty"] = not list(Path("/sys/class/kfd/kfd/proc").iterdir())
        record["temperatures_after"] = common.temperatures(check=False)
        record["complete"] = record.get("checks_passed", False) and record["retired"] and record["registry_unchanged"] and record["KFD_empty"]
        common.save(directory / "fixture-result.json", record)
    print(json.dumps(dict(complete=record["complete"], captures=len(record["captures"]), error=record.get("error"))))
    return 0 if record["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
