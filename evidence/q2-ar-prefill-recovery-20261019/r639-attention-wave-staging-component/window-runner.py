# SPDX-License-Identifier: MIT
"""Two bounded HC token-width qualifications; native and matched controls, no model inference."""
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
    if set(expected) != {'mask-262144.bin', 'core-case.py', 'review-attention-mask-union-run.py', 'review-attention-query-group-run.py', 'expected-parent.hsaco', 'mask-8192.bin', 'lie-attention-wave-staging-qualify', 'expected-candidate.hsaco', 'mask-32768.bin', 'mask-131072.bin', 'review-attention-query-group.py'}:
        raise RuntimeError("unexpected stage inventory")
    seen = set()
    with tarfile.open(fileobj=sys.stdin.buffer, mode="r|") as archive:
        for member in archive:
            name = member.name
            if (name not in expected or name in seen or not member.isfile() or member.size < 1 or
                    member.size != plan["staged_sizes"].get(name)):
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
            destination.chmod(0o500 if name.endswith('.py') or name == 'lie-attention-wave-staging-qualify' else 0o400)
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
    for sig, duration in ((signal.SIGTERM, 5), (signal.SIGKILL, 5)):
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
        if digest(raw) != p['previous_registry_sha256']:
            raise RuntimeError('registry changed before admission')
        tail = json.loads(raw.splitlines()[-1])
        if (tail != p['previous_registry_event'] or tail.get('event') != 'window_release' or
                tail.get('boot_id') != p['boot_id'] or
                sha_file(tail['receipt']) != tail['receipt_sha256'] or
                sha_file(Path(tail['receipt']).parent/'strong-closure.json') != tail['strong_closure_sha256']):
            raise RuntimeError('predecessor release/strong receipt differs')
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


def observe():
    sample = {'at': now(), 'monotonic': time.monotonic(), 'sensors': {}}
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        try: name = (hw/'name').read_text().strip()
        except OSError: continue
        if name not in ('amdgpu','k10temp'): continue
        for pattern in ('temp*_input','freq*_input','power*_average'):
            for path in hw.glob(pattern):
                try: sample['sensors'][name+'/'+path.name] = int(path.read_text())
                except (OSError,ValueError): pass
    for card in Path('/sys/class/drm').glob('card[0-9]*/device'):
        for name in ('gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk'):
            try: sample['sensors'][str(card)+'/'+name] = (card/name).read_text().strip()
            except OSError: pass
    return sample


def owned_kfd_snapshot(group, known, expired):
    rows=[]
    for pid in kfd():
        proc=Path(f"/proc/{pid}")
        try:
            fields=(proc/'stat').read_text().rsplit(") ",1)[1].split()
            current={"pid":pid,"start_ticks":int(fields[19]),"group":int(fields[2])}
            if current['group'] != group or (pid in known and known[pid] != current['start_ticks']):
                raise RuntimeError("foreign or reused live KFD identity: "+json.dumps(current))
            known[pid]=current['start_ticks'];expired.pop(pid,None)
            current['ownership']='live-current-group';rows.append(current)
        except FileNotFoundError:
            # Only an identity already witnessed in THIS command's group may
            # receive the existing bounded retirement wait. Never admit an
            # unknown/foreign PID, reuse, or a subsequent command with KFD live.
            if proc.exists() or pid not in known:
                raise RuntimeError(f"unidentified KFD identity: {pid}")
            until=expired.setdefault(pid,time.monotonic()+5.0)
            if time.monotonic()>until:raise RuntimeError(f"owned KFD retirement overdue: {pid}")
            rows.append({'pid':pid,'start_ticks':known[pid],'group':group,
                         'ownership':'witnessed-own-process-now-absent'})
    return rows


def run_command(argv, log_path, seconds, p, owned, gpu_masked=False):
    started = time.monotonic()
    observations = []
    known_gpu = {}
    retiring_gpu = {}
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
                observation=observe()
                available=next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
                observation['memory_available_kib']=available
                observations.append(observation)
                if available < p['runtime_min_memory_available_kib']:
                    raise RuntimeError('available memory below frozen runtime floor')
                observation['kfd_identities']=owned_kfd_snapshot(child.pid,known_gpu,retiring_gpu)
                time.sleep(0.5)
            retirement_deadline = time.monotonic() + 5.0
            while group_members(child.pid) or kfd():
                owned_kfd_snapshot(child.pid,known_gpu,retiring_gpu)
                if time.monotonic() >= retirement_deadline:
                    raise RuntimeError("command child or GPU client remains")
                time.sleep(0.1)
        except BaseException as exc:
            save(log_path.with_suffix(".kfd-failure.json"), {'error':repr(exc),
                'current_kfd':kfd(),'known_gpu':known_gpu,'observations':observations})
            retire_group(child.pid)
            child.wait(timeout=5)
            raise
    save(log_path.with_suffix(".observations.json"), observations)
    usage_after = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(log_path.with_suffix(".usage.json"), {
        "actual_exit_code": child.returncode,
        "wall_seconds": time.monotonic() - started,
        "user_cpu_seconds": usage_after.ru_utime - usage_before.ru_utime,
        "system_cpu_seconds": usage_after.ru_stime - usage_before.ru_stime,
        "scope": "Whole synthetic fixture process including output checks; not model throughput"})
    return child.returncode


# SPDX-License-Identifier: MIT
def validate_preflight(info):
    if info != {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'attention-wave-owned-k', 'records': 23, 'graph_replays': 3, 'timed_cases': 8, 'timing_samples_per_case': 12, 'exactness_class': 'exact-to-parent', 'parent_queries_per_CTA': 4, 'candidate_queries_per_CTA': 4, 'pair_abs': 0, 'pair_rel': 0, 'FP64_abs': 0.001, 'FP64_rel': 0.001, 'model_performance_assessed': False}:
        raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    if p['schema'] != 'synapse-lie.attention-wave-staging-qualification.v1':
        raise RuntimeError('unsupported frozen scope')
    if p['label'] != 'lie-q2-attention-wave-staging-20261031-r639' or p['whole_seconds'] != 1800 or p['per_command_seconds'] != 900 or (p['cpu_limit_mc'] != 100000) or (p['future_grant'] is not False) or (p['leases'] != []) or (p['lease_policy'] != 'owner-waived-five-fds') or root.exists():
        raise RuntimeError('scope/ownership bounds differ')
    if p['cases'] != ['fixture'] or p['case_seconds'] != {'fixture': 900}:
        raise RuntimeError('fixture inventory/bound differs')
    if p['fixture_argv'] != ['./lie-attention-wave-staging-qualify', '--qualify', '.']:
        raise RuntimeError('fixture argv differs')
    if p['operation_contract'] != {'ABBA_blocks_per_case': 2, 'KV_heads': 2, 'changed_input_graph_replays': 3, 'complete_inputs_immutable': True, 'complete_outputs': True, 'head_dim': 256, 'mask_pitch_words': 2050, 'model_performance_assessed': False, 'native_control_exact': True, 'original_weights_read': False, 'query_group_choices': [4, 4], 'query_heads': 24, 'records': 23, 'selection_ratio': 4, 'timed_cases': 8, 'timing_samples_per_case': 12, 'warmups_per_case': 4, 'variant_axis': 'wave-owned-K-staging-and-wave-scope-ordering', 'arithmetic_changed': False, 'precision_changed': False, 'logical_KV_request_ratio': 1.0} or p['numeric_cases'] != [{'index': 0, 'n': 1, 'start': 0, 'pattern': 0, 'selected': 0, 'seed': 2654435769, 'gate': False, 'graph': False, 'timed': False}, {'index': 1, 'n': 4, 'start': 0, 'pattern': 0, 'selected': 0, 'seed': 2654435768, 'gate': True, 'graph': False, 'timed': False}, {'index': 2, 'n': 7, 'start': 125, 'pattern': 2, 'selected': 13, 'seed': 2654435771, 'gate': True, 'graph': False, 'timed': False}, {'index': 3, 'n': 5, 'start': 65529, 'pattern': 2, 'selected': 512, 'seed': 2654435770, 'gate': True, 'graph': False, 'timed': False}, {'index': 4, 'n': 3, 'start': 65536, 'pattern': 2, 'selected': 512, 'seed': 2654435773, 'gate': True, 'graph': False, 'timed': False}, {'index': 5, 'n': 5, 'start': 131067, 'pattern': 2, 'selected': 512, 'seed': 2654435772, 'gate': True, 'graph': False, 'timed': False}, {'index': 6, 'n': 1, 'start': 262143, 'pattern': 2, 'selected': 513, 'seed': 2654435775, 'gate': True, 'graph': False, 'timed': False}, {'index': 7, 'n': 1, 'start': 262143, 'pattern': 2, 'selected': 514, 'seed': 2654435774, 'gate': True, 'graph': False, 'timed': False}, {'index': 8, 'n': 3, 'start': 16384, 'pattern': 1, 'selected': 0, 'seed': 2654435761, 'gate': True, 'graph': False, 'timed': False}, {'index': 9, 'n': 3, 'start': 32768, 'pattern': 3, 'selected': 17, 'seed': 2654435760, 'gate': True, 'graph': False, 'timed': False}, {'index': 10, 'n': 17, 'start': 508, 'pattern': 2, 'selected': 13, 'seed': 2654435763, 'gate': True, 'graph': False, 'timed': False}, {'index': 11, 'n': 3, 'start': 0, 'pattern': 1, 'selected': 0, 'seed': 2654435762, 'gate': False, 'graph': False, 'timed': False}, {'index': 12, 'n': 7, 'start': 131065, 'pattern': 2, 'selected': 512, 'seed': 2654435765, 'gate': True, 'graph': True, 'timed': False}, {'index': 13, 'n': 7, 'start': 131065, 'pattern': 2, 'selected': 512, 'seed': 2654435764, 'gate': True, 'graph': True, 'timed': False}, {'index': 14, 'n': 7, 'start': 131065, 'pattern': 2, 'selected': 512, 'seed': 2654435767, 'gate': True, 'graph': True, 'timed': False}, {'index': 15, 'n': 2048, 'start': 6144, 'pattern': 4, 'selected': 512, 'seed': 2654435766, 'gate': True, 'graph': False, 'timed': True}, {'index': 16, 'n': 2048, 'start': 6144, 'pattern': 5, 'selected': 512, 'seed': 2654435753, 'gate': True, 'graph': False, 'timed': True}, {'index': 17, 'n': 2048, 'start': 30720, 'pattern': 4, 'selected': 512, 'seed': 2654435752, 'gate': True, 'graph': False, 'timed': True}, {'index': 18, 'n': 2048, 'start': 30720, 'pattern': 5, 'selected': 512, 'seed': 2654435755, 'gate': True, 'graph': False, 'timed': True}, {'index': 19, 'n': 2048, 'start': 129024, 'pattern': 4, 'selected': 512, 'seed': 2654435754, 'gate': True, 'graph': False, 'timed': True}, {'index': 20, 'n': 2048, 'start': 129024, 'pattern': 5, 'selected': 512, 'seed': 2654435757, 'gate': True, 'graph': False, 'timed': True}, {'index': 21, 'n': 2048, 'start': 260096, 'pattern': 4, 'selected': 512, 'seed': 2654435756, 'gate': True, 'graph': False, 'timed': True}, {'index': 22, 'n': 2048, 'start': 260096, 'pattern': 5, 'selected': 512, 'seed': 2654435759, 'gate': True, 'graph': False, 'timed': True}] or p['numerical_contract'] != {'FP64_abs': 0.001, 'FP64_all_nontimed_rows': True, 'FP64_rel': 0.001, 'FP64_timed_rows': 'first-middle-last', 'exactness_class': 'exact-to-parent', 'no_model_quality_claim': True, 'pair_abs': 0, 'pair_rel': 0} or (p['array_archive_bytes'] != 1086929404):
        raise RuntimeError('complete numerical/timing contract differs')
    if set(p['local_inputs']) != {'mask-262144.bin', 'core-case.py', 'review-attention-mask-union-run.py', 'review-attention-query-group-run.py', 'expected-parent.hsaco', 'mask-8192.bin', 'lie-attention-wave-staging-qualify', 'expected-candidate.hsaco', 'mask-32768.bin', 'mask-131072.bin', 'review-attention-query-group.py'} or set(p['staged_sha256']) != {'mask-262144.bin', 'core-case.py', 'review-attention-mask-union-run.py', 'review-attention-query-group-run.py', 'expected-parent.hsaco', 'mask-8192.bin', 'lie-attention-wave-staging-qualify', 'expected-candidate.hsaco', 'mask-32768.bin', 'mask-131072.bin', 'review-attention-query-group.py'} or set(p['staged_sizes']) != {'mask-262144.bin', 'core-case.py', 'review-attention-mask-union-run.py', 'review-attention-query-group-run.py', 'expected-parent.hsaco', 'mask-8192.bin', 'lie-attention-wave-staging-qualify', 'expected-candidate.hsaco', 'mask-32768.bin', 'mask-131072.bin', 'review-attention-query-group.py'} or (p['loaded_images'] != {'parent': {'sha256': 'ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528', 'bytes': 604904}, 'candidate': {'sha256': '189d2d0b0da924d898e20fbd2f5eb8e817f94748c6c6ab965795b9befe2f4f51', 'bytes': 228144}}):
        raise RuntimeError('exact stage/image inventory differs')
    for role, pin in p['loaded_images'].items():
        name = 'expected-' + role + '.hsaco'
        if pin['sha256'] != p['staged_sha256'][name] or pin['bytes'] != p['staged_sizes'][name]:
            raise RuntimeError('stage/loaded-image binding differs')
    if p['installed_files'] or p['fixed_environment'] or p['ports'] or (p['model_inference'] is not False) or (p['performance_assessed'] is not False) or (p['quality_assessed'] is not False) or (p['production_default_changed'] is not False) or (p['min_disk_free_bytes'] != 16 * 1024 ** 3) or (p['min_memory_available_kib'] != 16 * 1024 ** 2) or (p['runtime_min_memory_available_kib'] != 16 * 1024 ** 2):
        raise RuntimeError('environment/resource scope differs')
    if not method_only and (p.get('predecessor_pending') or p.get('method_only_draft') is not False):
        raise RuntimeError('draft cannot admit')


def main():
    plan_bytes, p = receive_plan()
    signal.signal(signal.SIGHUP, abort_signal)
    signal.signal(signal.SIGTERM, abort_signal)
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label']
    validate_scope(p, root)
    import shutil
    if shutil.disk_usage(root.parent).free < p['min_disk_free_bytes']:
        raise RuntimeError('free storage below frozen admission floor')
    before = precheck(p)
    for port in p['ports']:
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    owned = []
    admitted = False
    result = {'plan_sha256': sys.argv[1], 'label': p['label'], 'commands': [],
              'future_grant': False, 'passed': False}
    try:
        precheck(p, before)
        root.mkdir(mode=0o700)
        (root / 'plan.json').write_bytes(plan_bytes)
        stage_bundle(root, p)
        masked = os.environ.copy()
        masked.update(HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
        masked.update(p['fixed_environment'])
        for key in list(masked):
            if key.startswith('LIE_DIAG_'):masked.pop(key)
        preflights = {}
        for name in ('lie-attention-wave-staging-qualify',):
            check = subprocess.run([str(root / name), '--build-info'], env=masked,
                                   capture_output=True, timeout=20)
            (root / (name + '-preflight.log')).write_bytes(check.stdout + check.stderr)
            preflights[name] = check.returncode
            if check.returncode or kfd():
                raise RuntimeError('masked preflight failed: ' + name)
        info = json.loads((root/'lie-attention-wave-staging-qualify-preflight.log').read_text())
        validate_preflight(info)
        precheck(p, before)
        save(root / 'admission.json', {'plan_sha256': sys.argv[1], 'at': now(),
             'supervisor_pid': os.getpid(), 'supervisor_start_ticks': proc_start(os.getpid()),
             'lease_policy': p['lease_policy'], 'preflight_exits': preflights})
        event(p, 'window_admit', root / 'admission.json')
        admitted = True
        print(json.dumps({'admitted': True, 'label': p['label'], 'plan_sha256': sys.argv[1]}), flush=True)
        deadline = time.monotonic() + p['whole_seconds']
        for index, case in enumerate(p['cases']):
            tail = json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
            if kfd() or tail['label'] != p['label'] or tail['event'] != 'window_admit':
                raise RuntimeError('window ownership changed')
            remaining = min(p['case_seconds'][case], int(deadline-time.monotonic()))
            if remaining < 1:
                raise TimeoutError('whole window deadline')
            argv = [sys.executable, '-B', str(root / 'core-case.py'), str(root), str(index)]
            code = run_command(argv, root / (f'case-{index}-{case}.log'), remaining, p, owned)
            result['commands'].append({'case': case, 'index': index, 'actual_exit_code': code})
            print(json.dumps({'case': case, 'index': index, 'actual_exit_code': code}), flush=True)
            if code != 0:
                raise RuntimeError(f'case {index}/{case} exited {code}')
        review_code = run_command([sys.executable, '-B', str(root / 'review-attention-query-group-run.py'), str(root), sys.argv[1], '--wave-staging'],
                    root / 'independent-review.log', min(600, int(deadline-time.monotonic())),
                    p, owned, gpu_masked=True)
        result['independent_review_exit_code'] = review_code
        if review_code != 0:
            raise RuntimeError(f'independent reviewer exited {review_code}')
        review = json.loads((root / 'independent-review.json').read_text())
        if review.get('passed') is not True or review.get('plan_sha256') != sys.argv[1]:
            raise RuntimeError('independent review failed')
        result['independent_review_sha256'] = sha_file(root / 'independent-review.json')
        result['passed'] = True
    except BaseException as exc:
        result['error'] = repr(exc)
    finally:
        if root.exists():
            result['owned_identities'] = owned
            for row in owned:
                try:
                    retire_group(row['process_group'])
                except BaseException as exc:
                    result['passed'] = False
                    result.setdefault('retirement_errors', []).append(repr(exc))
            result['scans'] = []
            for _ in range(2):
                scan = {'groups': {str(row['process_group']): group_members(row['process_group'])
                                   for row in owned}, 'kfd': kfd()}
                result['scans'].append(scan)
                if any(scan['groups'].values()) or scan['kfd']:
                    result['passed'] = False
                    result['closure_error'] = scan
                time.sleep(.2)
            if any(stat(row['path']) != row['stat'] for row in p['model_assets'].values()):
                result['passed'] = False
                result['model_error'] = 'model metadata changed'
            result['artifact_hashes'] = {str(path.relative_to(root)): sha_file(path)
                for path in sorted(root.rglob('*')) if path.is_file() and not path.is_symlink()}
            result['strong_at'] = now()
            save(root / 'strong-closure.json', result)
            if admitted:
                release = {'passed': result['passed'], 'plan_sha256': sys.argv[1],
                           'strong_closure_sha256': sha_file(root / 'strong-closure.json'),
                           'released_at': now(), 'future_grant': False, 'lease_policy': p['lease_policy']}
                save(root / 'release.json', release)
                event(p, 'window_release', root / 'release.json',
                      {'strong_closure_sha256': release['strong_closure_sha256']})
        print(json.dumps({'passed': result['passed'], 'admitted': admitted,
                          'run': str(root), 'error': result.get('error')}), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
