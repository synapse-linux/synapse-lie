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
    if set(expected) != {'fixture', 'review-hc-mix-parallel.py', 'expected-candidate.hsaco', 'expected-parent.hsaco', 'expected-carry.hsaco', 'review-hc-up-panel.py', 'component.json', 'review-hc-up-panel-window.py', 'core-case.py'}:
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
            destination.chmod(0o500 if name.endswith('.py') or name in ('fixture','fixture2','fixture3') else 0o400)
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
def validate_preflight(info,name="fixture"):
    expected={'fixture': {'synthetic': True, 'target': 'gfx1151', 'exactness_class': 'exact-to-parent', 'model_inference': False, 'raw_pack_alignments': 8, 'numerical_records': 35, 'timing_cells': 6, 'measured_pairs_per_cell': 6, 'calls_per_sample': 32, 'prefill_rows': 2048, 'normal_selected': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p,root,*,method_only=False):
    expected={'schema': 'synapse-lie.hc-up-panel-window.v1', 'label': 'lie-hc-up-panel-20261031-r644', 'whole_seconds': 2400, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'cases': ['panel-up'], 'case_seconds': {'panel-up': 930}, 'fixture_argv': ['./fixture', '--qualify', 'arrays.bin.gz'], 'component_specs': [{'case': 'panel-up', 'directory': 'panel-up', 'comparison_id': 1, 'binary': 'fixture', 'plan_file': 'component.json', 'plan_sha256': 'aeadbc220f0b975f4e8d84706dc7d685184aca37b7b2b5f41be07b3b6057f18c', 'copies': {'fixture': 'fixture', 'review-hc-up-panel.py': 'review-hc-up-panel.py', 'review-hc-mix-parallel.py': 'review-hc-mix-parallel.py', 'loaded-images/expected-parent.hsaco': 'expected-parent.hsaco', 'loaded-images/expected-candidate.hsaco': 'expected-candidate.hsaco', 'loaded-images/expected-carry.hsaco': 'expected-carry.hsaco'}, 'function_symbols': {'pack': '_ZN3lie8qwen_hip8hc_panel19HcUpPanelPackKernelEPKtPt', 'deferred_native': '_ZN3lie8qwen_hip2hc23HcMixDeferredNormKernelEPKvPK6__halfPfmmmPKfPS4_PvS9_S9_', 'deferred_panel': '_ZN3lie8qwen_hip2hc24HcMixDeferredPanelKernelEPKvPK6__halfPfmmmPKfPS4_PvS9_S9_', 'view_native': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_115HcQ8NormViewMixILi256ELi128ELi1ELi4ELi2ELi8ELb1ELb0ELb0ELb1ELb1ELb0ELb0ELb0EEEvPKvPK6__halfPfmPKfPS6_PvSB_SB_', 'view_panel': '_ZN3lie8qwen_hip14f16_projection20HcQ8NormViewPanelMixILi256ELi128ELi1ELi4ELi2ELi8ELb1ELb0ELb0ELb1ELb1ELb0ELb0ELb0EEEvPKvPK6__halfPfmPKfPS5_PvSA_SA_', 'inject': '_ZN3lie8qwen_hip2hc26HcInjectDeferredNormKernelIfLb0EEEvPKT_PKfS7_PfS8_jS7_S7_'}}], 'operation_contract': {'comparisons': 1, 'raw_pack_alignments': 8, 'raw_pack_original_elements': 26214400, 'numerical_records': 35, 'complete_array_pairs': 121, 'FP64_witnesses': 560, 'original_panel_permutations': 43, 'changed_input_graph_replays': 6, 'actual_graphs': 38, 'graph_kernel_nodes': 65, 'graph_dependency_edges': 27, 'private_rows': 2048, 'numerical_rows': [96, 127, 128, 129, 2047, 2048, 2049], 'M': 10240, 'K': 320, 'consumer_threads': 512, 'pack_threads': 256, 'consumer_routes': 2, 'optional_deferred_injection': True, 'timing_cells': 6, 'timing_pairs_per_cell': 8, 'warmup_pairs_per_cell': 2, 'measured_pairs_per_cell': 6, 'calls_per_event': 32, 'distinct_timing_banks': 3, 'prewarm_graph_replays_per_arm': 8, 'timing_scopes': ['resident-consumer', 'prepare-plus-consumer'], 'original_and_mirror_resident_in_both_arms': True, 'numerical_reduction_or_precision_changed': False}, 'loaded_images': {'parent': {'sha256': 'fe9d701bfff837488e03a04f7a286fe1e508adcc502915ca5ef4e16b01207e59', 'bytes': 1143272}, 'candidate': {'sha256': 'a4683554e772e661f6168e544f76ae65642e67d9aaecf7da210099001dfdb799', 'bytes': 2173840}, 'carry': {'sha256': '4228a9d7b86300f3107178f0ad307cc950cd632c4b720a79c857733be772eec6', 'bytes': 41136}}, 'local_inputs': {'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r644-hc-up-panel-component/core-case.py', 'review-hc-up-panel-window.py': 'tools/qualification/review-hc-up-panel-window.py', 'review-hc-up-panel.py': 'tools/qualification/review-hc-up-panel.py', 'review-hc-mix-parallel.py': 'tools/qualification/review-hc-mix-parallel.py', 'fixture': 'evidence/q2-ar-prefill-recovery-20261019/r643-hc-up-panel-implementation/lie-hc-up-panel-qualify.frozen', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r644-hc-up-panel-component/expected-parent.hsaco', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r644-hc-up-panel-component/expected-candidate.hsaco', 'expected-carry.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r644-hc-up-panel-component/expected-carry.hsaco', 'component.json': 'evidence/q2-ar-prefill-recovery-20261019/r644-hc-up-panel-component/component.json'}, 'staged_sha256': {'core-case.py': '46fc18910ccabce1f9eda32bc55db28302f6063e51f091d9af4fe6a09f96397a', 'review-hc-up-panel-window.py': '147a11330be452ba0a0e509b8271170495ddae8e20bd4922e86f74f49c6f47e3', 'review-hc-up-panel.py': 'ec55fcf3082efccb8d25959b63de78be78cb8096c63837f9e16f19a3a1d1dc13', 'review-hc-mix-parallel.py': 'b2efeb3750887aac7536876dcf40505ba6620f02d0d9f190c79897dd34b46123', 'fixture': '0a38b5cae12b851fdd809c5e63f76bbf6b61ace3819912eea7e5bd8369fd941e', 'expected-parent.hsaco': 'fe9d701bfff837488e03a04f7a286fe1e508adcc502915ca5ef4e16b01207e59', 'expected-candidate.hsaco': 'a4683554e772e661f6168e544f76ae65642e67d9aaecf7da210099001dfdb799', 'expected-carry.hsaco': '4228a9d7b86300f3107178f0ad307cc950cd632c4b720a79c857733be772eec6', 'component.json': 'aeadbc220f0b975f4e8d84706dc7d685184aca37b7b2b5f41be07b3b6057f18c'}, 'staged_sizes': {'core-case.py': 1790, 'review-hc-up-panel-window.py': 3751, 'review-hc-up-panel.py': 8417, 'review-hc-mix-parallel.py': 7121, 'fixture': 4510504, 'expected-parent.hsaco': 1143272, 'expected-candidate.hsaco': 2173840, 'expected-carry.hsaco': 41136, 'component.json': 3532}, 'installed_files': [], 'fixed_environment': {}, 'ports': [], 'model_inference': False, 'performance_assessed': False, 'quality_assessed': False, 'production_default_changed': False, 'min_disk_free_bytes': 12884901888, 'min_memory_available_kib': 16777216, 'runtime_min_memory_available_kib': 16777216}
    if root.exists():raise RuntimeError("scope already exists")
    for key,value in expected.items():
        if json.dumps(p[key],sort_keys=True,separators=(",",":"))!=json.dumps(value,sort_keys=True,separators=(",",":")):
            raise RuntimeError("frozen scope field differs: "+key)
    if not method_only and (p.get("predecessor_pending") or p.get("method_only_draft") is not False):
        raise RuntimeError("draft cannot admit")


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
        for name in ('fixture',):
            validate_preflight(json.loads((root/(name+'-preflight.log')).read_text()),name)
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
        review_code = run_command([sys.executable, '-B', str(root / 'review-hc-up-panel-window.py'), str(root), sys.argv[1]],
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
