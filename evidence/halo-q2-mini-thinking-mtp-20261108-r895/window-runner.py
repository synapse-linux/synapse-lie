# SPDX-License-Identifier: MIT
"""Bounded original Mini/Harbor quality window; no optimization or model mutation."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import resource
import subprocess
import sys
import tarfile
import time


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with open(path, "x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")


def receive_plan():
    size = int.from_bytes(sys.stdin.buffer.read(8), "big")
    if not 0 < size <= 1048576:
        raise RuntimeError("invalid frozen plan length")
    data = sys.stdin.buffer.read(size)
    if len(data) != size or digest(data) != sys.argv[1]:
        raise RuntimeError("frozen plan SHA mismatch")
    return data, json.loads(data)


def stage_bundle(root, plan):
    """The caller invokes this only after the fresh owner-waived live admission check."""
    expected = plan["staged_sha256"]
    if not expected or any(Path(n).name != n or n in ("plan.json", "manifest.json") for n in expected):
        raise RuntimeError("unexpected stage inventory")
    seen = set()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            name = member.name
            if name not in expected or name in seen or not member.isfile() or not 0 < member.size <= 512*1024**2:
                raise RuntimeError("unexpected stage member")
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError("stage member unreadable")
            destination = root / name
            fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                with os.fdopen(fd, "wb") as output:
                    remaining = member.size
                    while remaining:
                        chunk = source.read(min(1048576, remaining))
                        if not chunk:
                            raise RuntimeError("short stage member")
                        output.write(chunk)
                        remaining -= len(chunk)
                    output.flush()
                    os.fsync(output.fileno())
            finally:
                source.close()
            if sha_file(destination) != expected[name]:
                raise RuntimeError("stage member SHA mismatch")
            destination.chmod(0o500 if name.endswith('.py') or name == 'synapse-lie-server' else 0o400)
            seen.add(name)
    if seen != set(expected):
        raise RuntimeError("stage inventory incomplete")


def abort_signal(number, _frame):
    raise RuntimeError(f"keeper received signal {number}")


def stat(path):
    s = Path(path).stat()
    return {"device": s.st_dev, "inode": s.st_ino, "bytes": s.st_size,
            "mtime_ns": s.st_mtime_ns, "ctime_ns": s.st_ctime_ns}


def kfd():
    root = Path("/sys/class/kfd/kfd/proc")
    if not root.is_dir():
        raise RuntimeError("KFD process directory missing")
    return sorted(int(p.name) for p in root.iterdir())


def proc_group(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        return int(raw.rsplit(") ", 1)[1].split()[2])
    except FileNotFoundError:
        return None


def proc_start(pid):
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return None  # The owned CPU child already retired.
    return int(raw.rsplit(") ", 1)[1].split()[19])


def group_members(group):
    found = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdecimal():
            continue
        try:
            fields = (proc / "stat").read_text().rsplit(") ", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if fields[0] != "Z" and int(fields[2]) == group:
            found.append(int(proc.name))
    return sorted(found)


def retire_group(group):
    """Retire only a process group created by this keeper."""
    if not group_members(group):
        return
    for sig, duration in ((signal.SIGTERM, 60), (signal.SIGKILL, 10)):
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            return
        until = time.monotonic() + duration
        while group_members(group) and time.monotonic() < until:
            time.sleep(0.1)
        if not group_members(group):
            return
    raise RuntimeError(f"owned group {group} remains after retirement")


def thermal(limit):
    rows = []
    for device in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            name = (device / "name").read_text().strip()
        except FileNotFoundError:
            continue
        if name not in ("k10temp", "amdgpu"):
            continue
        for path in device.glob("temp*_input"):
            value = int(path.read_text())
            bound = limit if name == "k10temp" else None
            strict = False
            for suffix in ("crit", "max"):
                exposed = path.with_name(path.name.removesuffix("input") + suffix)
                if exposed.exists():
                    candidate = int(exposed.read_text())
                    if candidate > 0 and (bound is None or candidate <= bound):
                        bound, strict = candidate, True
            if not -20000 <= value <= 150000 or (bound is not None and
                    (value >= bound if strict else value > bound)):
                raise RuntimeError(f"thermal bound at {path}: {value}/{bound}")
            rows.append({"device": name, "path": str(path), "value_mc": value,
                         "limit_mc": bound})
    if not {"k10temp", "amdgpu"}.issubset({row["device"] for row in rows}):
        raise RuntimeError("required CPU/GPU thermal sensors absent")
    return rows


def precheck(p, registry_bytes=None):
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != p["boot_id"]:
        raise RuntimeError("boot identity changed")
    raw = Path(p["registry_path"]).read_bytes()
    if registry_bytes is None:
        if digest(raw) != p["previous_registry_sha256"]:
            raise RuntimeError("registry changed before admission")
        if json.loads(raw.splitlines()[-1]) != p["previous_registry_event"]:
            raise RuntimeError("predecessor event changed")
        tail = p["previous_registry_event"]
        if (tail.get("event") != "window_release" or
                sha_file(tail["receipt"]) != tail["receipt_sha256"]):
            raise RuntimeError("predecessor release receipt differs")
        if sha_file(p['previous_strong_path']) != p['previous_strong_sha256']:
            raise RuntimeError('Predecessor strong receipt differs')
    elif raw != registry_bytes:
        raise RuntimeError("registry changed during admission")
    if kfd():
        raise RuntimeError("KFD occupied")
    if any(stat(row["path"]) != row["stat"] for row in p["model_assets"].values()):
        raise RuntimeError("model metadata changed")
    if "ryzen ai max+ 395" not in Path("/proc/cpuinfo").read_text().lower():
        raise RuntimeError("unexpected target CPU")
    available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    if available < p['min_memory_available_kib']:
        raise RuntimeError('available memory below frozen admission floor')
    thermal(p["cpu_limit_mc"])
    return raw


def event(p, kind, receipt, fields=None):
    row = {"event": kind, "owner": "synapse-lie-root", "label": p["label"],
           "at": now(), "boot_id": p["boot_id"], "receipt": str(receipt),
           "receipt_sha256": sha_file(receipt), "future_grant": False}
    row.update(fields or {})
    data = (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(p["registry_path"], os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC)
    try:
        if os.write(fd, data) != len(data):
            raise RuntimeError("short registry write")
        os.fsync(fd)
    finally:
        os.close(fd)
    return row


def run_command(argv, log_path, seconds, p, owned, gpu_masked=False):
    started = time.monotonic()
    usage_before = resource.getrusage(resource.RUSAGE_CHILDREN)
    env = os.environ.copy()
    env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if gpu_masked:
            env[key] = "-1"
        else:
            env.pop(key, None)
    with open(log_path, "xb") as log, open(str(log_path)+".stderr", "xb") as errors:
        child = subprocess.Popen(argv, stdout=log, stderr=errors,
                                 env=env, start_new_session=True)
        owned.append({"pid": child.pid, "start_ticks": proc_start(child.pid),
                      "process_group": child.pid})
        try:
            while child.poll() is None:
                if time.monotonic() - started > seconds:
                    raise TimeoutError("bounded benchmark command timed out")
                thermal(p["cpu_limit_mc"])
                if any(proc_group(pid) != child.pid for pid in kfd()):
                    raise RuntimeError("foreign KFD client appeared")
                tail = json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
                if tail.get('label') != p['label'] or tail.get('event') != 'window_admit':
                    raise RuntimeError('Registry ownership changed during quality run')
                disk = os.statvfs(log_path.parent)
                if disk.f_bavail*disk.f_frsize < p['collection_limits']['remote_disk_floor_bytes']:
                    raise RuntimeError('Evidence disk floor reached')
                time.sleep(1.0)
            retirement_deadline = time.monotonic() + 5.0
            while group_members(child.pid) or kfd():
                foreign = [pid for pid in kfd()
                           if pid != child.pid and proc_group(pid) != child.pid]
                if foreign or time.monotonic() >= retirement_deadline:
                    raise RuntimeError("command child or GPU client remains")
                time.sleep(0.1)
        except BaseException:
            retire_group(child.pid)
            child.wait(timeout=5)
            raise
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(log_path.with_suffix(".usage.json"), {
        "actual_exit_code": child.returncode,
        "wall_seconds": time.monotonic() - started,
        "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
        "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
        "scope": "Whole child process including model loading; not isolated core CPU cost"})
    return child.returncode


def validate(p):
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label']
    if (p['schema'] != 'synapse-lie.mini-thinking-mtp.v1' or
            not p['label'].startswith('halo-q2-mini-thinking-mtp-') or
            Path(p['label']).name != p['label'] or p['leases'] or
            p['lease_policy'] != 'owner-waived-five-fds' or p['future_grant'] is not False or
            p['whole_seconds'] != 218700 or p['cpu_limit_mc'] != 100000):
        raise ValueError('Invalid frozen quality window')
    e = p['evaluation']
    if (e['concurrency'], e['attempts'], e['agent_timeout_seconds'], e['stop_at_first_failure']) != (1, 1, 10800, False):
        raise ValueError('Quality trial bounds differ')
    jobs = e['jobs']
    if len(jobs) != 19 or [j['task'] for j in jobs] != e['selected_tasks'] or len(set(e['selected_tasks'])) != 19:
        raise ValueError('Original Core-19 coverage differs')
    for j in jobs:
        if Path(j['job_name']).name != j['job_name'] or not j['job_name'].startswith('lie-q2-mini-thinking-mtp-r895-'):
            raise ValueError('Unowned job identity')
    args=p['server_arguments']
    for flag,value in {'--thinking':'on','--prefill-chunk':'2048','--context':'262144',
                       '--max-active':'1','--kv-cache-ram-mb':'auto','--kv-live-session-cache':'on'}.items():
        if args.count(flag)!=1 or args[args.index(flag)+1]!=value:
            raise ValueError('Thinking comparison geometry differs: '+flag)
    if args.count('--mtp')!=1 or '--model-mtp'in args:
        raise ValueError('Embedded MTP differs')
    probe=p['admission_request']
    if probe['chat_template_kwargs']['enable_thinking']is not True or probe['max_tokens']!=512:
        raise ValueError('Actual thinking admission probe differs')
    return root


def copy_original_mini(p, root):
    """Copy only hash-pinned original files into this run's private directory."""
    source = Path(p['benchmark_source'])
    destination = root/'q2/benchmark'
    destination.mkdir(parents=True, mode=0o700)
    for name, expected in p['benchmark_source_manifest']['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe original source member')
        original = source/relative
        if original.is_symlink() or not original.is_file() or original.stat().st_size > 32*1024**2:
            raise ValueError('Unsafe original source file')
        data = original.read_bytes()
        if digest(data) != expected:
            raise ValueError('Original source hash differs: '+name)
        out = destination/relative
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open('xb') as f:
            f.write(data)
        out.chmod(original.stat().st_mode & 0o777)
    save(root/'mini-source-verification.json', {'passed': True, 'files': len(p['benchmark_source_manifest']['files']),
          'revision': p['benchmark_source_manifest']['revision'], 'original_tasks_unchanged': True})


def worker(plan_sha):
    root = Path(__file__).resolve().parent
    raw = (root/'plan.json').read_bytes()
    if digest(raw) != plan_sha:
        raise ValueError('Worker plan hash mismatch')
    p = json.loads(raw)
    if validate(p) != root:
        raise ValueError('Worker directory mismatch')
    owned = []
    admitted = False
    result = {'label': p['label'], 'plan_sha256': plan_sha, 'passed': False,
              'future_grant': False, 'lease_policy': p['lease_policy'], 'commands': []}
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, abort_signal)
    try:
        before = precheck(p)
        for name, expected in p['staged_sha256'].items():
            if sha_file(root/name) != expected:
                raise ValueError('Staged input changed: '+name)
        if sha_file(root/'window-runner.py') != p['runner_source_sha256']:
            raise ValueError('Worker source differs')
        import socket
        for port in p['ports']:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        masked = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
        for flag in ('--build-info', '--help'):
            checked = subprocess.run([str(root/'synapse-lie-server'), flag], capture_output=True, env=masked, timeout=30)
            (root/('masked'+flag+'.log')).write_bytes(checked.stdout+checked.stderr)
            if checked.returncode or kfd():
                raise RuntimeError('Masked saved server check failed')
        precheck(p, before)
        save(root/'admission.json', {'plan_sha256': plan_sha, 'at': now(),
             'supervisor_pid': os.getpid(), 'supervisor_start_ticks': proc_start(os.getpid()),
             'lease_policy': p['lease_policy'], 'masked_preflights_exit': [0, 0]})
        event(p, 'window_admit', root/'admission.json')
        admitted = True
        print(json.dumps({'admitted': True, 'label': p['label'], 'at': now()}), flush=True)
        code = run_command([sys.executable, '-B', str(root/'session.py'), 'q2'],
                           root/'session-console.log', p['whole_seconds']-1800, p, owned)
        result['commands'].append({'name': 'original-mini-core19', 'actual_exit_code': code})
        review_code = run_command([sys.executable, '-B', str(root/'review.py'), str(root), plan_sha],
                                 root/'review-console.log', 300, p, owned, gpu_masked=True)
        result['independent_review_exit_code'] = review_code
        result['passed'] = code == 0 and review_code == 0
        if not result['passed']:
            result['error'] = 'Original task or independent review failed; evidence preserved, no retry'
    except BaseException as exc:
        result['error'] = repr(exc)
    finally:
        # Only groups created by this keeper and containers of its exact jobs.
        for row in list(owned):
            try:
                retire_group(row['process_group'])
            except BaseException as exc:
                result['passed'] = False
                result.setdefault('retirement_errors', []).append(repr(exc))
        try:
            if admitted and not (root/'independent-review.json').exists():
                result['independent_review_exit_code'] = run_command([sys.executable, '-B', str(root/'review.py'), str(root), plan_sha], root/'retirement-review.log', 300, p, owned, gpu_masked=True)
        except BaseException as exc:
            result['review_error'] = repr(exc)
        try:
            if admitted:
                code = run_command([sys.executable, '-B', str(root/'session.py'), 'q2', '--cleanup-only'],
                                   root/'cleanup-console.log', 180, p, owned, gpu_masked=True)
                closure = json.loads((root/'q2/container-cleanup.json').read_text()).get('container_closure', {})
                # Cleanup-only writes its own receipt, preserving task results.
                result['container_closure'] = closure
                if code or closure.get('owned_containers_remaining') != []:
                    raise RuntimeError('Owned container retirement failed')
        except BaseException as exc:
            result['passed'] = False
            result['container_closure_error'] = repr(exc)
        result['owned_identities'] = owned
        result['scans'] = []
        for _ in range(2):
            scan = {'groups': {str(r['process_group']): group_members(r['process_group']) for r in owned}, 'kfd': kfd()}
            result['scans'].append(scan)
            if any(scan['groups'].values()) or scan['kfd']:
                result['passed'] = False
                result['closure_error'] = scan
            time.sleep(.2)
        if any(stat(x['path']) != x['stat'] for x in p['model_assets'].values()):
            result['passed'] = False
            result['model_error'] = 'Model metadata changed'
        try:
            hashes = {}
            total = 0
            for path in sorted(root.rglob('*')):
                if not path.is_file() or path.is_symlink() or path.name == 'supervisor.log':
                    continue
                size = path.stat().st_size
                total += size
                if size > p['collection_limits']['per_file_bytes'] or total > p['collection_limits']['uncompressed_bytes']:
                    raise RuntimeError('Collection bound exceeded; raw artifacts retained')
                hashes[str(path.relative_to(root))] = sha_file(path)
            result['artifact_hashes'] = hashes
            result['collection_bytes'] = total
        except BaseException as exc:
            result['passed'] = False
            result['collection_error'] = repr(exc)
        result['strong_at'] = now()
        save(root/'strong-closure.json', result)
        if admitted:
            release = {'passed': result['passed'], 'plan_sha256': plan_sha, 'label': p['label'],
                       'strong_closure_sha256': sha_file(root/'strong-closure.json'),
                       'released_at': now(), 'future_grant': False, 'lease_policy': p['lease_policy']}
            save(root/'release.json', release)
            event(p, 'window_release', root/'release.json', {'strong_closure_sha256': release['strong_closure_sha256']})
            checked = subprocess.run([sys.executable, '-B', str(root/'external-check.py')], capture_output=True, timeout=60)
            (root/'external-check.json').write_bytes(checked.stdout)
            (root/'external-check.stderr').write_bytes(checked.stderr)
            save(root/'external-check-exit.json', {'actual_exit_code': checked.returncode})
        print(json.dumps({'passed': result['passed'], 'admitted': admitted, 'label': p['label'], 'error': result.get('error')}), flush=True)
    return 0 if result['passed'] else 1


def stage_and_launch():
    raw, p = receive_plan()
    root = validate(p)
    if root.exists():
        raise ValueError('Run already exists; no overwrite or retry')
    before = precheck(p)
    root.mkdir(mode=0o700)
    (root/'plan.json').write_bytes(raw)
    (root/'manifest.json').write_bytes(raw)
    stage_bundle(root, p)
    copy_original_mini(p, root)
    precheck(p, before)
    with (root/'supervisor.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, '-B', str(root/'window-runner.py'), '--worker', sys.argv[1]],
                                   cwd=root, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    receipt = {'state': 'DETACHED_STARTED_NOT_ADMITTED_OR_COMPLETE', 'plan_sha256': sys.argv[1],
               'pid': process.pid, 'start_ticks': proc_start(process.pid), 'label': p['label'], 'future_grant': False}
    save(root/'launch.json', receipt)
    print(json.dumps(receipt), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(worker(sys.argv[2]) if sys.argv[1:2] == ['--worker'] else stage_and_launch())
