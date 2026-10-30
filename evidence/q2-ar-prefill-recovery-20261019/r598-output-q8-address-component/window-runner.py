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
    if set(expected) != {'fixture-numerical', 'expected-numerical.hsaco', 'review-ssm-register-b.py', 'review-ssm-wave16.py', 'review.py', 'core-case.py', 'expected-raw.hsaco', 'review-ssm-q8-byte-transport.py', 'review-output-q8-address.py', 'fixture-raw'}:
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
            destination.chmod(0o500 if name.endswith('.py') or name.startswith('fixture-') else 0o400)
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
def validate_preflight(info,name):
    expected={'fixture-raw': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'output-q8-byte-transport', 'source_bytes': 16711680, 'alignment_phases': 8, 'arms': 2, 'performance_assessed': False}, 'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'plain-output-q8-buffer32', 'm': 2560, 'k': 6144, 'performance_assessed': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'schema': 'synapse-lie.output-q8-address-window.v1', 'label': 'lie-output-q8-address-20261030-r598', 'whole_seconds': 1800, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'cases': ['raw', 'numerical'], 'case_seconds': {'raw': 180, 'numerical': 600}, 'fixture_argv': {'raw': ['../fixture-raw', '--qualify', 'arrays.bin.gz'], 'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']}, 'operation_contract': {'raw_records': 16, 'raw_scale_encodings': 65536, 'raw_alignment_phases': 8, 'numerical_pairs': 39, 'numerical_alignment_phases': [0, 2, 14], 'numerical_rows': [1024, 1025, 1055, 2047, 2048, 2049], 'full_saved_array_pairs': 84, 'encoded_FP64_samples': 1344, 'changed_graph_replays': 3, 'full_graph_nodes': 8, 'full_graph_argument_values': 96, 'graph_edges': 5, 'timing_rows': 2048, 'timed_operator': 'complete original-Q8 recurrent output; resource setup inside kernel', 'timing_banks': 3, 'timing_rounds': 14, 'warmup_rounds': 2, 'measured_pairs': 12, 'timing_calls_per_arm': 48, 'conditioning_calls_per_arm': 24, 'order': 'alternating AB/BA', 'all_samples_retained': True, 'minimum_gain_threshold': None}, 'numerical_contract': {'operator': 'original-Q8 recurrent output', 'm': 2560, 'k': 6144, 'original_kernel_argument_bytes': 160, 'original_K16_order': True, 'no_precision_or_layout_change': True}, 'comparison_contract': {'arms': ['native64', 'buffer32'], 'timing_scope': 'complete projection; buffer resource setup included; CPU copies/oracles outside events', 'timing_rows': 2048, 'rotating_matrices': 3, 'calls_per_arm': 48, 'pairs': 14, 'warmup_pairs': 2, 'measured_pairs': 12, 'conditioning_calls_per_arm': 24, 'all_samples_retained': True, 'minimum_gain_threshold': None}, 'array_archive_uncompressed_bytes': 3420241600, 'local_inputs': {'fixture-raw': 'build/q2-output-q8-address-qualifier-r597/lie-output-q8-transport', 'fixture-numerical': 'build/q2-output-q8-address-qualifier-r597/lie-output-q8-qualify', 'expected-raw.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r597-output-q8-address-qualifier/raw-client-final-images/co00.hsaco', 'expected-numerical.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r597-output-q8-address-qualifier/numerical-client-final-images/co00.hsaco', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r598-output-q8-address-component/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r598-output-q8-address-component/review.py', 'review-output-q8-address.py': 'tools/qualification/review-output-q8-address.py', 'review-ssm-register-b.py': 'tools/qualification/review-ssm-register-b.py', 'review-ssm-wave16.py': 'tools/qualification/review-ssm-wave16.py', 'review-ssm-q8-byte-transport.py': 'tools/qualification/review-ssm-q8-byte-transport.py'}, 'staged_sha256': {'fixture-raw': '3ce82a5ccfdf30d72779ce64d7c152ce2318d04baa96713ab842bc3151a10bce', 'fixture-numerical': '718ae7e8c587824b85b0465cb53011ef82f0a73d99fddd06ac57ea6d4726ce18', 'expected-raw.hsaco': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a', 'expected-numerical.hsaco': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7', 'core-case.py': 'e01ac2789b0a21f58409c75eebeda811ed0bc94e2f18646a843d1c9822999a85', 'review.py': 'ff9710afa07c47009a97d76c2a5e7ad2d4cf5a22cb6b37bdf34fd889d26bdd25', 'review-output-q8-address.py': 'a0770c0c19ecb73ad04870b935c04f9cacc85412a181f6640be277cf2348f080', 'review-ssm-register-b.py': '2fa9fb07c207bba5d7c008a03d241ff41fad3aa1251dedb7a37f1893512c27c5', 'review-ssm-wave16.py': 'ea9cf2f9d6aafac95eaea8d918d4c2446600134b4c98d97d642fdad4eb4d059f', 'review-ssm-q8-byte-transport.py': '7250b6d35a226a30c006727cb8e0e8409bcf6aaa42017522fcabf1f3acafcd82'}, 'staged_sizes': {'fixture-raw': 109976, 'fixture-numerical': 2281664, 'expected-raw.hsaco': 39296, 'expected-numerical.hsaco': 2060000, 'core-case.py': 1640, 'review.py': 2391, 'review-output-q8-address.py': 12961, 'review-ssm-register-b.py': 3445, 'review-ssm-wave16.py': 19093, 'review-ssm-q8-byte-transport.py': 3196}, 'loaded_images': {'raw': {'parent': {'bytes': 39296, 'sha256': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a'}, 'candidate': {'bytes': 39296, 'sha256': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a'}}, 'numerical': {'parent': {'bytes': 2060000, 'sha256': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7'}, 'candidate': {'bytes': 2060000, 'sha256': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7'}}}, 'image_role_purpose': {'raw': 'integer Q8 code/scale transport, no timing', 'numerical': 'unchanged full original-Q8 output arithmetic; address-only comparison'}, 'graph_symbols': {'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_129DenseF16OutputQ8AddressKernelILi0ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_129DenseF16OutputQ8AddressKernelILi1ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE'}, 'expected_image_sha256': {'expected-raw.hsaco': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a', 'expected-numerical.hsaco': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7'}, 'installed_files': [], 'fixed_environment': {}, 'CPU_review_requires': ['numpy'], 'model_inference': False, 'quality_assessed': False, 'performance_assessed': False, 'operator_performance_planned': True, 'production_default_changed': False, 'MTP_optimization_paused': True, 'min_disk_free_bytes': 12884901888, 'min_memory_available_kib': 16777216, 'runtime_min_memory_available_kib': 8388608, 'fixture_names': ['fixture-raw', 'fixture-numerical'], 'preflight_identities': {'fixture-raw': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'output-q8-byte-transport', 'source_bytes': 16711680, 'alignment_phases': 8, 'arms': 2, 'performance_assessed': False}, 'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'plain-output-q8-buffer32', 'm': 2560, 'k': 6144, 'performance_assessed': False}}, 'child_plans': {'raw': {'schema': 'synapse-lie.output-q8-address-component.v1', 'kind': 'raw', 'source_bytes': 16711680, 'performance_assessed': False, 'staged_sha256': {}, 'loaded_images': {'parent': {'bytes': 39296, 'sha256': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a'}, 'candidate': {'bytes': 39296, 'sha256': 'eaae1bd90625177b6e2f8d96c985053202d16800c0f78ea5c4c895419d9a760a'}}}, 'numerical': {'schema': 'synapse-lie.output-q8-address-component.v1', 'kind': 'numerical', 'source_bytes': 16711680, 'performance_assessed': False, 'staged_sha256': {}, 'loaded_images': {'parent': {'bytes': 2060000, 'sha256': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7'}, 'candidate': {'bytes': 2060000, 'sha256': '1a05e2d766433e882b74eabd81e5ff8fa356390f473e8e1e38f5ef9c9cee5ca7'}}, 'function_symbols': {'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_129DenseF16OutputQ8AddressKernelILi0ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_129DenseF16OutputQ8AddressKernelILi1ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE'}}}, 'child_plan_sha256': {'raw': '38156d328327dcf31f7739cabf000112f9e326fbc560e777c697aa5fae2bd73e', 'numerical': '1cb24c4f2481a94f49ca905292300850b2050d641e6a8c7ea3884060655a0905'}, 'case_image_files': {'raw': 'expected-raw.hsaco', 'numerical': 'expected-numerical.hsaco'}}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):
        raise RuntimeError('frozen original-Q8 output scope differs')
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
        for name in p['fixture_names']:
            check = subprocess.run([str(root / name), '--build-info'], env=masked,
                                   capture_output=True, timeout=20)
            (root / (name + '-preflight.log')).write_bytes(check.stdout + check.stderr)
            preflights[name] = check.returncode
            if check.returncode or kfd():
                raise RuntimeError('masked preflight failed: ' + name)
            validate_preflight(json.loads(check.stdout),name)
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
        review_code = run_command([sys.executable, '-B', str(root / 'review.py'), str(root), sys.argv[1]],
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
