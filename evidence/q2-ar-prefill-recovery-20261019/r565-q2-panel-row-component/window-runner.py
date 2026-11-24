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
    if set(expected) != {'review-q2-panel-native.py', 'review-q2-code-reuse.py', 'expected-parent.hsaco', 'expected-carry.hsaco', 'review-q2-weight-panel.py', 'q2-array-oracle.py', 'review-attention-mask-union-run.py', 'fixture', 'core-case.py', 'expected-candidate.hsaco'}:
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
            destination.chmod(0o500 if name.endswith('.py') or name == 'fixture' else 0o400)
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
    if info != {'operator': 'q2-native-panel', 'target': 'gfx1151', 'synthetic': True, 'model_inference': False, 'banks': 48, 'stored_k': 768, 'logical_k': 640}:
        raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'schema': 'synapse-lie.q2-panel-native.v1', 'label': 'lie-q2-panel-row-20261029-r565', 'whole_seconds': 2400, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'cases': ['fixture'], 'case_seconds': {'fixture': 900}, 'fixture_argv': ['./fixture', '--qualify', 'arrays.bin.gz'], 'operation_contract': {'full_array_pairs': 729, 'timed_full_array_pairs': 672, 'encoded_FP64_witnesses': 4560, 'full_pack_pairs': 1, 'changed_graph_replays': 3, 'graphs': 3, 'kernel_nodes': 99, 'edges': 96, 'captured_raw_arguments': 1374, 'source_patches': 3, 'raw_array_uncompressed_bytes': 810856004, 'timing_graph_calls': 48, 'repeats': 4, 'conditioning_graphs': 2, 'warmup_pairs': 2, 'measured_pairs': 12, 'source_bytes': 330301440, 'normal_cases': 6, 'refused_launches': 4}, 'numerical_contract': {'actual_arguments': {'candidate': 14, 'pack': 2, 'parent': 14}, 'fixture_binary_sha256': '37d2322bd54cd33e38f1628af7f88b9ced55ffbb5f4abb68d25ffb0359d7e1c3', 'graph_grid': [640, 1, 2], 'images': {'parent': {'sha256': 'a0026915f171150c6add705fd11272b5ab31a56326bf7c209c2632ce3808621c', 'bytes': 76656}, 'candidate': {'sha256': 'a7ec8dc3c7adfb68e50c8a500caa4f00e871c50c72378c454f654ff7f0235324', 'bytes': 79632}, 'carry': {'sha256': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44', 'bytes': 111168}}, 'logical_k': 640, 'm': 2560, 'operator': 'q2-native-panel', 'physical_k': 768, 'target': 'gfx1151'}, 'comparison_contract': {'calls_per_sample': 192, 'conditioning_graphs': 2, 'discard_slow_samples': False, 'measured_pairs': 12, 'minimum_gain_threshold': None, 'mirror_bytes': 330301440, 'model_throughput_assessed': False, 'pack_and_upload_in_consumer_timing': False, 'repeats': 4, 'route': 'two complete48-bank captured consumer chains', 'warmup_pairs': 2}, 'array_archive_uncompressed_bytes': 810856004, 'local_inputs': {'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r565-q2-panel-row-component/core-case.py', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r564-q2-panel-row-coordinates/qualifier/candidate-images/co00.hsaco', 'expected-carry.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r564-q2-panel-row-coordinates/qualifier/pack-images/co00.hsaco', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r564-q2-panel-row-coordinates/qualifier/control-images/co00.hsaco', 'fixture': 'build/q2-panel-row-qualifier-r564/linked/lie-q2-panel-native-qualify', 'q2-array-oracle.py': 'tools/qualification/q2-array-oracle.py', 'review-attention-mask-union-run.py': 'tools/qualification/review-attention-mask-union-run.py', 'review-q2-code-reuse.py': 'tools/qualification/review-q2-code-reuse.py', 'review-q2-panel-native.py': 'tools/qualification/review-q2-panel-native.py', 'review-q2-weight-panel.py': 'tools/qualification/review-q2-weight-panel.py'}, 'staged_sha256': {'core-case.py': '3be8d25e3ab79b81d1dee29d5fb87d7a8bbb8cc7809d11de772f31cdfa8e1704', 'expected-candidate.hsaco': 'a7ec8dc3c7adfb68e50c8a500caa4f00e871c50c72378c454f654ff7f0235324', 'expected-carry.hsaco': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44', 'expected-parent.hsaco': 'a0026915f171150c6add705fd11272b5ab31a56326bf7c209c2632ce3808621c', 'fixture': '37d2322bd54cd33e38f1628af7f88b9ced55ffbb5f4abb68d25ffb0359d7e1c3', 'q2-array-oracle.py': '465a904112a86c11e628420311c0544da2a85776f8e34184a107d5a3686b07e1', 'review-attention-mask-union-run.py': 'feedc83adb9076c55ded2ecf506b768381e1436da1ca423571a80f458e094dd3', 'review-q2-code-reuse.py': '5a2717e9400f846ff4084677d62989126612185bfbdf24a9324535a9cb15321c', 'review-q2-panel-native.py': '0cc3dedcffc98377308587d0a7253800f5dfad0fd83de4966117a71b0bc53af3', 'review-q2-weight-panel.py': '36a9167a18ac8213387ff52d33033c7dd0341aa2ea647a5aa63221c0d2215853'}, 'staged_sizes': {'core-case.py': 1288, 'expected-candidate.hsaco': 79632, 'expected-carry.hsaco': 111168, 'expected-parent.hsaco': 76656, 'fixture': 1460104, 'q2-array-oracle.py': 2036, 'review-attention-mask-union-run.py': 8144, 'review-q2-code-reuse.py': 13858, 'review-q2-panel-native.py': 13287, 'review-q2-weight-panel.py': 11180}, 'loaded_images': {'parent': {'sha256': 'a0026915f171150c6add705fd11272b5ab31a56326bf7c209c2632ce3808621c', 'bytes': 76656}, 'candidate': {'sha256': 'a7ec8dc3c7adfb68e50c8a500caa4f00e871c50c72378c454f654ff7f0235324', 'bytes': 79632}, 'carry': {'sha256': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44', 'bytes': 111168}}, 'image_role_purpose': {'parent': 'original row-major scalar control', 'candidate': 'panel scalar row-coordinate consumer', 'carry': 'unchanged integer pack'}, 'graph_symbols': {'parent': '_ZN3lie8qwen_hip10moe_vectorL29Q2PanelRowmajorDownRowsKernelILNS1_9QuantTypeE10ELi4ELb0EEEvPKvS5_PKiPfjjjjjjjjjS5_', 'candidate': '_ZN3lie8qwen_hip10moe_vectorL35Q2PanelRowCoordinatesDownRowsKernelILNS1_9QuantTypeE10ELi4ELb0EEEvPKvS5_PKiPfjjjjjjjjjS5_', 'pack': '_ZN12_GLOBAL__N_123Q2WeightPanelPackKernelEPKjPj'}, 'expected_image_sha256': {'parent': 'a0026915f171150c6add705fd11272b5ab31a56326bf7c209c2632ce3808621c', 'candidate': 'a7ec8dc3c7adfb68e50c8a500caa4f00e871c50c72378c454f654ff7f0235324', 'carry': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44'}, 'installed_files': [], 'fixed_environment': {}, 'CPU_review_requires': ['numpy'], 'model_inference': False, 'quality_assessed': False, 'performance_assessed': False, 'operator_performance_planned': True, 'production_default_changed': False, 'MTP_optimization_paused': True, 'min_disk_free_bytes': 8589934592, 'min_memory_available_kib': 8388608, 'runtime_min_memory_available_kib': 4194304}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):
        raise RuntimeError('frozen complete-Q2 scope differs')
    if not method_only and(p.get('predecessor_pending')or p.get('method_only_draft')is not False):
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
        for name in ('fixture',):
            check = subprocess.run([str(root / name), '--build-info'], env=masked,
                                   capture_output=True, timeout=20)
            (root / (name + '-preflight.log')).write_bytes(check.stdout + check.stderr)
            preflights[name] = check.returncode
            if check.returncode or kfd():
                raise RuntimeError('masked preflight failed: ' + name)
        info = json.loads((root/'fixture-preflight.log').read_text())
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
        review_code = run_command([sys.executable, '-B', str(root / 'review-q2-panel-native.py'), str(root), sys.argv[1]],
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
