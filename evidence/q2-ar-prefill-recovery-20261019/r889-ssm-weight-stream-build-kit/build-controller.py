HELPER_SOURCE = '# SPDX-License-Identifier: MIT\n# Exact lifecycle function bodies retained from the qualified R707 keeper.\nimport datetime,fcntl,struct,shutil,hashlib,json,os,signal,resource,subprocess,sys,tarfile,time\nfrom pathlib import Path\ndef now():\n    return datetime.datetime.now(datetime.timezone.utc).isoformat()\n\n\ndef digest(data):\n    return hashlib.sha256(data).hexdigest()\n\n\ndef sha_file(path):\n    with open(path, "rb") as stream:\n        return hashlib.file_digest(stream, "sha256").hexdigest()\n\n\ndef save(path, value):\n    with open(path, "x") as stream:\n        json.dump(value, stream, sort_keys=True, indent=2)\n        stream.write("\\n")\n\n\ndef receive_plan():\n    size = int.from_bytes(sys.stdin.buffer.read(8), "big")\n    if not 0 < size <= 1048576:\n        raise RuntimeError("invalid frozen plan length")\n    data = sys.stdin.buffer.read(size)\n    if len(data) != size or digest(data) != sys.argv[1]:\n        raise RuntimeError("frozen plan SHA mismatch")\n    return data, json.loads(data)\n\n\ndef abort_signal(number, _frame):\n    raise RuntimeError(f"keeper received signal {number}")\n\n\ndef stat(path):\n    s = Path(path).stat()\n    return {"device": s.st_dev, "inode": s.st_ino, "bytes": s.st_size,\n            "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}\n\n\ndef kfd():\n    root = Path("/sys/class/kfd/kfd/proc")\n    if not root.is_dir():\n        raise RuntimeError("KFD process directory missing")\n    return sorted(int(p.name) for p in root.iterdir())\n\n\ndef proc_group(pid):\n    try:\n        raw = Path(f"/proc/{pid}/stat").read_text()\n        return int(raw.rsplit(") ", 1)[1].split()[2])\n    except FileNotFoundError:\n        return None\n\n\ndef proc_start(pid):\n    try:\n        raw = Path(f"/proc/{pid}/stat").read_text()\n    except FileNotFoundError:\n        return None  # The owned CPU child already retired.\n    return int(raw.rsplit(") ", 1)[1].split()[19])\n\n\ndef group_members(group):\n    found = []\n    for proc in Path("/proc").iterdir():\n        if not proc.name.isdecimal():\n            continue\n        try:\n            fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()\n        except (FileNotFoundError, PermissionError, ProcessLookupError):\n            continue\n        if fields[0] != "Z" and int(fields[2]) == group:\n            found.append(int(proc.name))\n    return sorted(found)\n\n\ndef retire_group(group):\n    """Retire only a process group created by this keeper."""\n    if not group_members(group):\n        return\n    for sig, duration in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):\n        try:\n            os.killpg(group, sig)\n        except ProcessLookupError:\n            return\n        until = time.monotonic() + duration\n        while group_members(group) and time.monotonic() < until:\n            time.sleep(0.1)\n        if not group_members(group):\n            return\n    raise RuntimeError(f"owned group {group} remains after retirement")\n\n\ndef thermal(limit):\n    rows = []\n    for device in Path("/sys/class/hwmon").glob("hwmon*"):\n        try:\n            name = (device / "name").read_text().strip()\n        except FileNotFoundError:\n            continue\n        if name not in ("k10temp", "amdgpu"):\n            continue\n        for path in device.glob("temp*_input"):\n            value = int(path.read_text())\n            bound = limit if name == "k10temp" else None\n            strict = False\n            for suffix in ("crit", "max"):\n                exposed = path.with_name(path.name.removesuffix("input") + suffix)\n                if exposed.exists():\n                    candidate = int(exposed.read_text())\n                    if candidate > 0 and (bound is None or candidate <= bound):\n                        bound, strict = candidate, True\n            if not -20000 <= value <= 150000 or (bound is not None and\n                    (value >= bound if strict else value > bound)):\n                raise RuntimeError(f"thermal bound at {path}: {value}/{bound}")\n            rows.append({"device": name, "path": str(path), "value_mc": value,\n                         "limit_mc": bound})\n    if not {"k10temp", "amdgpu"}.issubset({row["device"] for row in rows}):\n        raise RuntimeError("required CPU/GPU thermal sensors absent")\n    return rows\n\n\ndef precheck(p, registry_bytes=None):\n    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != p["boot_id"]:\n        raise RuntimeError("boot identity changed")\n    raw = Path(p["registry_path"]).read_bytes()\n    if registry_bytes is None:\n        if digest(raw) != p[\'previous_registry_sha256\']:\n            raise RuntimeError(\'registry changed before admission\')\n        tail = json.loads(raw.splitlines()[-1])\n        if (tail != p[\'previous_registry_event\'] or tail.get(\'event\') != \'window_release\' or\n                tail.get(\'boot_id\') != p[\'boot_id\'] or\n                sha_file(tail[\'receipt\']) != tail[\'receipt_sha256\'] or\n                sha_file(Path(tail[\'receipt\']).parent/\'strong-closure.json\') != tail[\'strong_closure_sha256\']):\n            raise RuntimeError(\'predecessor release/strong receipt differs\')\n    elif raw != registry_bytes:\n        raise RuntimeError("registry changed during admission")\n    if kfd():\n        raise RuntimeError("KFD occupied")\n    if any(stat(row["path"]) != row["stat"] for row in p["model_assets"].values()):\n        raise RuntimeError("model metadata changed")\n    if "ryzen ai max+ 395" not in Path("/proc/cpuinfo").read_text().lower():\n        raise RuntimeError("unexpected target CPU")\n    available = next(int(line.split()[1]) for line in Path(\'/proc/meminfo\').read_text().splitlines() if line.startswith(\'MemAvailable:\'))\n    if available < p[\'min_memory_available_kib\']:\n        raise RuntimeError(\'available memory below frozen admission floor\')\n    thermal(p["cpu_limit_mc"])\n    return raw\n\n\ndef event(p, kind, receipt, fields=None):\n    row = {"event": kind, "owner": "synapse-lie-root", "label": p["label"],\n           "at": now(), "boot_id": p["boot_id"], "receipt": str(receipt),\n           "receipt_sha256": sha_file(receipt), "future_grant": False}\n    row.update(fields or {})\n    data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\\n").encode()\n    fd = os.open(p["registry_path"], os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC)\n    try:\n        if os.write(fd, data) != len(data):\n            raise RuntimeError("short registry write")\n        os.fsync(fd)\n    finally:\n        os.close(fd)\n    return row\n\n\ndef observe():\n    sample = {\'at\': now(), \'monotonic\': time.monotonic(), \'sensors\': {}}\n    for hw in Path(\'/sys/class/hwmon\').glob(\'hwmon*\'):\n        try: name = (hw/\'name\').read_text().strip()\n        except OSError: continue\n        if name not in (\'amdgpu\',\'k10temp\'): continue\n        for pattern in (\'temp*_input\',\'freq*_input\',\'power*_average\'):\n            for path in hw.glob(pattern):\n                try: sample[\'sensors\'][name+\'/\'+path.name] = int(path.read_text())\n                except (OSError,ValueError): pass\n    for card in Path(\'/sys/class/drm\').glob(\'card[0-9]*/device\'):\n        for name in (\'gpu_busy_percent\',\'mem_busy_percent\',\'pp_dpm_sclk\',\'pp_dpm_mclk\'):\n            try: sample[\'sensors\'][str(card)+\'/\'+name] = (card/name).read_text().strip()\n            except OSError: pass\n    return sample\n\n\ndef owned_kfd_snapshot(group, known, expired):\n    rows=[]\n    for pid in kfd():\n        proc=Path(f"/proc/{pid}")\n        try:\n            fields=(proc/\'stat\').read_text().rsplit(") ",1)[1].split()\n            current={"pid":pid,"start_ticks":int(fields[19]),"group":int(fields[2])}\n            if current[\'group\'] != group or (pid in known and known[pid] != current[\'start_ticks\']):\n                raise RuntimeError("foreign or reused live KFD identity: "+json.dumps(current))\n            known[pid]=current[\'start_ticks\'];expired.pop(pid,None)\n            current[\'ownership\']=\'live-current-group\';rows.append(current)\n        except FileNotFoundError:\n            # Only an identity already witnessed in THIS command\'s group may\n            # receive the existing bounded retirement wait. Never admit an\n            # unknown/foreign PID, reuse, or a subsequent command with KFD live.\n            if proc.exists() or pid not in known:\n                raise RuntimeError(f"unidentified KFD identity: {pid}")\n            until=expired.setdefault(pid,time.monotonic()+5.0)\n            if time.monotonic()>until:raise RuntimeError(f"owned KFD retirement overdue: {pid}")\n            rows.append({\'pid\':pid,\'start_ticks\':known[pid],\'group\':group,\n                         \'ownership\':\'witnessed-own-process-now-absent\'})\n    return rows\n\n\ndef run_command(argv, log_path, seconds, p, owned, gpu_masked=False):\n    started = time.monotonic()\n    observations = []\n    known_gpu = {}\n    retiring_gpu = {}\n    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)\n    env = os.environ.copy()\n    env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")\n    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):\n        if gpu_masked:\n            env[key] = "-1"\n        else:\n            env.pop(key, None)\n    with open(log_path, "xb") as log, open(str(log_path)+".stderr", "xb") as errors:\n        child = subprocess.Popen(argv, stdout=log, stderr=errors,\n                                 env=env, start_new_session=True)\n        owned.append({"pid": child.pid, "start_ticks": proc_start(child.pid),\n                      "process_group": child.pid})\n        try:\n            while child.poll() is None:\n                if time.monotonic() - started > seconds:\n                    raise TimeoutError("bounded benchmark command timed out")\n                thermal(p["cpu_limit_mc"])\n                observation=observe()\n                available=next(int(line.split()[1]) for line in Path(\'/proc/meminfo\').read_text().splitlines() if line.startswith(\'MemAvailable:\'))\n                observation[\'memory_available_kib\']=available\n                observations.append(observation)\n                if available < p[\'runtime_min_memory_available_kib\']:\n                    raise RuntimeError(\'available memory below frozen runtime floor\')\n                observation[\'kfd_identities\']=owned_kfd_snapshot(child.pid,known_gpu,retiring_gpu)\n                time.sleep(0.5)\n            retirement_deadline = time.monotonic() + 5.0\n            while group_members(child.pid) or kfd():\n                owned_kfd_snapshot(child.pid,known_gpu,retiring_gpu)\n                if time.monotonic() >= retirement_deadline:\n                    raise RuntimeError("command child or GPU client remains")\n                time.sleep(0.1)\n        except BaseException as exc:\n            save(log_path.with_suffix(".kfd-failure.json"), {\'error\':repr(exc),\n                \'current_kfd\':kfd(),\'known_gpu\':known_gpu,\'observations\':observations})\n            retire_group(child.pid)\n            child.wait(timeout=5)\n            raise\n    save(log_path.with_suffix(".observations.json"), observations)\n    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)\n    save(log_path.with_suffix(".usage.json"), {\n        "actual_exit_code": child.returncode,\n        "wall_seconds": time.monotonic() - started,\n        "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,\n        "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,\n        "scope": "Whole synthetic fixture process including output checks; not model throughput"})\n    return child.returncode\n\n'
# SPDX-License-Identifier: MIT
"""Bounded CPU-only build keeper; no model/GPU forward or future reservation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tarfile
import time
import types

LABEL = 'lie-ssm-weight-stream-build-20261108-r889'
STAGED = {'workspace.tar.gz', 'workspace-inputs.json', 'build-case.py', 'build-review.py',
          'build-controller.py', 'owned-build-helpers.py'}
INSTALLED = ['/opt/rocm/lib/libamdhip64.so', '/opt/rocm/lib/libhipblas.so', '/opt/rocm/lib/libhipblaslt.so', '/opt/rocm/lib/libhsa-runtime64.so', '/opt/rocm/lib/librocblas.so', '/opt/rocm/llvm/bin/clang', '/opt/rocm/llvm/bin/clang++', '/opt/rocm/llvm/bin/llvm-dis', '/opt/rocm/llvm/bin/llvm-objdump', '/opt/rocm/llvm/bin/llvm-readelf', '/usr/bin/ar', '/usr/bin/c++', '/usr/bin/cc', '/usr/bin/clang++', '/usr/bin/cmake', '/usr/bin/ctest', '/usr/bin/ninja', '/usr/bin/nm', '/usr/bin/objcopy', '/usr/lib/libcrypto.so', '/usr/lib/libcurl.so', '/usr/lib/libicui18n.so', '/usr/lib/libicuuc.so', '/usr/lib/libjpeg.so', '/usr/lib/libjson-c.so', '/usr/lib/libllhttp.so', '/usr/lib/libpng.so', '/usr/lib/libz.so', '/usr/lib/libzstd.so', '/usr/lib/python3.14/site-packages/numpy/__init__.py', '/usr/lib/python3.14/site-packages/numpy/_core/_multiarray_umath.cpython-314-x86_64-linux-gnu.so']


def helpers():
    module = types.ModuleType('qualified_owned_build_helpers')
    exec(compile(HELPER_SOURCE, 'qualified-owned-build-helpers.py', 'exec'), module.__dict__)
    return module


def validate(plan):
    fixed = dict(schema='synapse-lie.ssm-weight-stream-build.v1', label=LABEL,
        lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
        model_inference=False, model_payload_access=False, remote_installation=False,
        normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
        build_seconds=2700, review_seconds=600, whole_seconds=3600,
        min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
        min_disk_free_bytes=8 * 1024**3)
    for key, value in fixed.items():
        assert type(plan.get(key)) is type(value) and plan[key] == value, key
    for field in ('local_inputs', 'staged_sha256', 'staged_sizes'):
        assert set(plan[field]) == STAGED, field
    for name in STAGED:
        digest = plan['staged_sha256'][name]
        assert isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
        assert type(plan['staged_sizes'][name]) is int and 0 < plan['staged_sizes'][name] <= 1024**3
    assert plan['staged_sha256']['owned-build-helpers.py'] == hashlib.sha256(HELPER_SOURCE.encode()).hexdigest()
    assert plan['boot_id'] == 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597'
    assert plan['registry_path'] == '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/' + plan['boot_id'] + '/runs.jsonl'
    installed = plan['installed_files']
    assert isinstance(installed, list) and len(installed) == len(INSTALLED)
    assert {row['path'] for row in installed} == set(INSTALLED)
    for row in installed:
        assert set(row) == {'path', 'bytes', 'sha256'} and type(row['bytes']) is int and 0 < row['bytes'] < 1024**3
        assert isinstance(row['sha256'], str) and len(row['sha256']) == 64 and all(c in '0123456789abcdef' for c in row['sha256'])
    assert plan['model_assets'] and plan['previous_registry_event']['event'] == 'window_release'
    assert plan['previous_registry_event']['future_grant'] is False


def stage(root, plan, stream):
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            assert member.name in STAGED and member.name not in seen and member.isfile()
            assert member.size == plan['staged_sizes'][member.name]
            source = archive.extractfile(member)
            assert source is not None
            target = root / member.name
            digest = hashlib.sha256()
            with source, target.open('xb') as output:
                remaining = member.size
                while remaining:
                    raw = source.read(min(remaining, 1024**2))
                    assert raw
                    output.write(raw)
                    digest.update(raw)
                    remaining -= len(raw)
            assert digest.hexdigest() == plan['staged_sha256'][member.name]
            target.chmod(0o400)
            seen.add(member.name)
    assert seen == STAGED


def main():
    method = helpers()
    raw, plan = method.receive_plan()
    validate(plan)
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / LABEL
    assert not root.exists(), 'Scope already exists; no restart'
    before = method.precheck(plan)
    assert shutil.disk_usage(root.parent).free >= plan['min_disk_free_bytes']
    for item in plan['installed_files']:
        assert method.sha_file(item['path']) == item['sha256'], item['path']
    for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(number, method.abort_signal)
    for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'CC', 'CXX', 'HIPCXX', 'CFLAGS', 'CXXFLAGS',
                'CPPFLAGS', 'HIPFLAGS', 'LDFLAGS', 'CMAKE_TOOLCHAIN_FILE', 'PYTHONPATH'):
        os.environ.pop(key, None)
    os.environ.update(ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1',
                      LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    def no_gpu(group, known, expired):
        assert not method.kfd(), 'GPU client appeared during masked build'
        return []
    method.owned_kfd_snapshot = no_gpu
    owned, admitted = [], False
    result = dict(passed=False, label=LABEL, plan_sha256=sys.argv[1], GPU_masked=True,
                  model_inference=False, commands=[], future_grant=False)
    try:
        method.precheck(plan, before)
        root.mkdir(mode=0o700)
        (root / 'plan.json').write_bytes(raw)
        method.save(root / 'admission.json', dict(plan_sha256=sys.argv[1], at=method.now(),
            supervisor_pid=os.getpid(), supervisor_start_ticks=method.proc_start(os.getpid()),
            lease_policy=plan['lease_policy'], GPU_masked=True, model_inference=False))
        method.event(plan, 'window_admit', root / 'admission.json')
        admitted = True
        signal.alarm(plan['whole_seconds'])
        print(json.dumps(dict(event='admitted', label=LABEL, GPU_masked=True)), flush=True)
        deadline = time.monotonic() + plan['whole_seconds']
        stage(root, plan, sys.stdin.buffer)
        for role, script, seconds in [('build', 'build-case.py', plan['build_seconds']),
                                      ('review', 'build-review.py', plan['review_seconds'])]:
            assert not method.kfd()
            tail = json.loads(Path(plan['registry_path']).read_bytes().splitlines()[-1])
            assert tail['label'] == LABEL and tail['event'] == 'window_admit'
            remaining = min(seconds, int(deadline - time.monotonic()))
            assert remaining > 0
            argv = [sys.executable, '-B', str(root / script), str(root)]
            code = method.run_command(argv, root / (role + '.log'), remaining, plan, owned, gpu_masked=True)
            result['commands'].append(dict(role=role, actual_exit_code=code))
            print(json.dumps(dict(event=role + '_complete', actual_exit_code=code)), flush=True)
            assert code == 0, role + ' failed'
        review = json.loads((root / 'independent-review.json').read_bytes())
        assert review['passed'] and review['plan_sha256'] == sys.argv[1]
        result['passed'] = True
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        signal.alarm(0)
        if root.exists():
            result['owned_identities'] = owned
            for item in owned:
                try:
                    method.retire_group(item['process_group'])
                except BaseException as error:
                    result['passed'] = False
                    result.setdefault('retirement_errors', []).append(repr(error))
            result['scans'] = []
            for _ in range(2):
                row = dict(groups={str(item['process_group']): method.group_members(item['process_group']) for item in owned}, kfd=method.kfd())
                result['scans'].append(row)
                if any(row['groups'].values()) or row['kfd']: result['passed'] = False
                time.sleep(0.2)
            if any(method.stat(item['path']) != item['stat'] for item in plan['model_assets'].values()): result['passed'] = False
            method.thermal(plan['cpu_limit_mc'])
            result['strong_at'] = method.now()
            result['artifact_hashes'] = {str(path.relative_to(root)): method.sha_file(path)
                for path in sorted(root.rglob('*')) if path.is_file() and not path.is_symlink()}
            method.save(root / 'strong-closure.json', result)
            if admitted:
                method.save(root / 'release.json', dict(passed=result['passed'], plan_sha256=sys.argv[1],
                    strong_closure_sha256=method.sha_file(root / 'strong-closure.json'),
                    released_at=method.now(), future_grant=False, lease_policy=plan['lease_policy']))
                method.event(plan, 'window_release', root / 'release.json',
                             {'strong_closure_sha256': method.sha_file(root / 'strong-closure.json')})
                print(json.dumps(dict(event='released', passed=result['passed'], future_grant=False)), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
