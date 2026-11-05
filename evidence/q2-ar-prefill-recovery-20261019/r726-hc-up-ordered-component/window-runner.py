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
    if set(expected) != {'hc_up_subwave_arrays.py', 'core-case.py', 'fixture-numerical', 'review.py', 'expected-parent.hsaco', 'expected-candidate.hsaco', 'review-hc-up-subwave.py'}:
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
    expected={'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'hc-up-subwave', 'hidden': 2560, 'rank': 320, 'streams': 4, 'rows': 1, 'banks': 16, 'timing_rounds': 14}}
    if name not in expected or type(info)is not dict or json.dumps(info,sort_keys=True,allow_nan=False)!=json.dumps(expected[name],sort_keys=True,allow_nan=False):raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'CPU_review_requires': ['numpy'], 'MTP_optimization_paused': True, 'array_archive_uncompressed_bytes': 292432200, 'case_image_files': {'numerical': {'candidate': 'expected-candidate.hsaco', 'parent': 'expected-parent.hsaco'}}, 'case_seconds': {'numerical': 900}, 'cases': ['numerical'], 'child_plan_sha256': {'numerical': 'e27e040a8189bbd3474f0da3a893a479898b717f928b20c01fc566576f95f71a'}, 'child_plans': {'numerical': {'graph_symbols': [['_ZN4gufo6models17qwen38_flash_next4rocm19HcScalarUpMixKernelILb0EEEvPK6__halfPKfS8_S8_PfS9_S9_', '_ZN4gufo6models17qwen38_flash_next4rocm19HcScalarUpMixKernelILb1EEEvPK6__halfPKfS8_S8_PfS9_S9_'], ['_ZN4gufo6models17qwen38_flash_next4rocm20HcSubwaveUpMixKernelILb0EEEvPK6__halfPKfS8_S8_PfS9_S9_', '_ZN4gufo6models17qwen38_flash_next4rocm20HcSubwaveUpMixKernelILb1EEEvPK6__halfPKfS8_S8_PfS9_S9_']], 'loaded_images': {'parent': {'bytes': 13296, 'sha256': '279c540541f81c64d6c8b7a3151fe6040588ac98770510f0ab7be6a50b2c365a'}, 'candidate': {'bytes': 74168, 'sha256': '4e92ba01a9e483efa364176b8c790dfaf0f4f976228a482fb78e0822bd70db26'}}, 'model_inference': False, 'normal_default_changed': False, 'schema': 'synapse-lie.hc-up-subwave-component.v1'}}, 'comparison_contract': {'calls_per_timing_arm': 192, 'conditioning_graph_replays_per_arm': 128, 'discard_slow_samples': False, 'distinct_weight_banks': 16, 'hidden': 2560, 'measured_pairs': 12, 'minimum_gain_threshold': None, 'original_weight_bytes_per_bank': 6553600, 'predeclared_warmups': 2, 'rank': 320, 'rounds': 14, 'rows': 1, 'streams': 4, 'timing_scope': 'GPU events over12sixteen-bank graph replays/192complete HC-up plus mix and injection calls per arm;equal128graph conditioning. Original F16 weights and F32 low/norm/injection,full destinations consumed. Copies/archive/CPU oracle/graph construction excluded. Not modelPP/TG or physical bandwidth/clock cause.'}, 'cpu_limit_mc': 100000, 'expected_image_sha256': {'expected-parent.hsaco': '279c540541f81c64d6c8b7a3151fe6040588ac98770510f0ab7be6a50b2c365a', 'expected-candidate.hsaco': '4e92ba01a9e483efa364176b8c790dfaf0f4f976228a482fb78e0822bd70db26'}, 'fixed_environment': {}, 'fixture_argv': {'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']}, 'fixture_names': ['fixture-numerical'], 'future_grant': False, 'graph_symbols': [['_ZN4gufo6models17qwen38_flash_next4rocm19HcScalarUpMixKernelILb0EEEvPK6__halfPKfS8_S8_PfS9_S9_', '_ZN4gufo6models17qwen38_flash_next4rocm19HcScalarUpMixKernelILb1EEEvPK6__halfPKfS8_S8_PfS9_S9_'], ['_ZN4gufo6models17qwen38_flash_next4rocm20HcSubwaveUpMixKernelILb0EEEvPK6__halfPKfS8_S8_PfS9_S9_', '_ZN4gufo6models17qwen38_flash_next4rocm20HcSubwaveUpMixKernelILb1EEEvPK6__halfPKfS8_S8_PfS9_S9_']], 'image_role_purpose': {'numerical': 'Byte-exact selected native object versus the actual R725 compiler-order-corrected private subwave image. No normal/model caller change.'}, 'installed_files': [{'bytes': 25220, 'path': '/usr/lib/python3.14/site-packages/numpy/__init__.py', 'sha256': '09295a80660f17925ae23765ce8cbd7ff7ceae968d5f2f89349f1cb74c0b9e11'}, {'bytes': 8280296, 'path': '/usr/lib/python3.14/site-packages/numpy/_core/_multiarray_umath.cpython-314-x86_64-linux-gnu.so', 'sha256': '8e1e393f6f9d253d030f08374511491219f0c446afade33d9dc92e40a162b341'}, {'bytes': 28625040, 'path': '/opt/rocm/lib/libamdhip64.so', 'sha256': '4472e429b1ebae2a7230cf77ab591fffa20d91e5d1a0405daaae1c438b18f7ea'}, {'bytes': 4570184, 'path': '/opt/rocm/lib/libhsa-runtime64.so', 'sha256': '0da170e0171beaa5cccbe8221a9f772121c7a51d27773a36cc3a07fb4fb37265'}], 'label': 'lie-hc-up-ordered-component-20261105-r726', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'loaded_images': {'numerical': {'parent': {'bytes': 13296, 'sha256': '279c540541f81c64d6c8b7a3151fe6040588ac98770510f0ab7be6a50b2c365a'}, 'candidate': {'bytes': 74168, 'sha256': '4e92ba01a9e483efa364176b8c790dfaf0f4f976228a482fb78e0822bd70db26'}}}, 'local_inputs': {'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r726-hc-up-ordered-component/core-case.py', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r726-hc-up-ordered-component/binary-images/co01.hsaco', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r726-hc-up-ordered-component/binary-images/co00.hsaco', 'fixture-numerical': 'build/hc-up-ordered-intrinsics-r725/fixture', 'hc_up_subwave_arrays.py': 'tools/qualification/hc_up_subwave_arrays.py', 'review-hc-up-subwave.py': 'tools/qualification/review-hc-up-subwave.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r726-hc-up-ordered-component/review.py'}, 'min_disk_free_bytes': 12884901888, 'min_memory_available_kib': 16777216, 'model_inference': False, 'numerical_contract': {'F32_outputs': True, 'borrowed_origins': [4, 16, 128], 'candidate_blocks': 160, 'candidate_threads': 256, 'exact_original_ordered_FMA_and_reduction': True, 'explicit_ordinary_non_MTP_gate': True, 'hidden': 2560, 'native_blocks': 320, 'native_threads': 256, 'new_quantization': False, 'numerical_object_recompiled': True, 'operator': 'hc-up-subwave', 'original_F16_weights': True, 'original_F32_inputs': True, 'rank': 320, 'rows': 1, 'streams': 4, 'target': 'gfx1151'}, 'operation_contract': {'FP64_rows_by_destination': [99840, 1480, 215040], 'actual_graph_argument_values': 238, 'calls_per_timing_arm': 192, 'captured_edges': 31, 'captured_graphs': 3, 'captured_nodes': 34, 'conditioning_graph_replays_per_arm': 128, 'distinct_timing_weight_banks': 16, 'encoded_operand_cases': 39, 'full_output_pairs': 263, 'graph_replays': 3, 'invalid_bindings_refused': 54, 'measured_pairs': 12, 'numerical_cases': 23, 'original_model_inference': False, 'predeclared_warmup_pairs': 2, 'timed_complete_arrays': 1344, 'timing_pairs': 14}, 'operator_performance_planned': True, 'per_command_seconds': 900, 'performance_assessed': False, 'ports': [], 'preflight_identities': {'fixture-numerical': {'banks': 16, 'hidden': 2560, 'model_inference': False, 'operator': 'hc-up-subwave', 'rank': 320, 'rows': 1, 'streams': 4, 'synthetic': True, 'target': 'gfx1151', 'timing_rounds': 14}}, 'production_default_changed': False, 'quality_assessed': False, 'runtime_min_memory_available_kib': 8388608, 'schema': 'synapse-lie.hc-up-subwave-window.v1', 'staged_sha256': {'core-case.py': '782d65bcbb5ae6024168f091bea43a42f4c9ea7dfc87566b1ff1fee785aeddbd', 'expected-candidate.hsaco': '4e92ba01a9e483efa364176b8c790dfaf0f4f976228a482fb78e0822bd70db26', 'expected-parent.hsaco': '279c540541f81c64d6c8b7a3151fe6040588ac98770510f0ab7be6a50b2c365a', 'fixture-numerical': 'dc33e6be39d6542c5add51a968569e20cab7405479de967ffddcb54800473d1a', 'hc_up_subwave_arrays.py': '1bc8a3db3aaf2b2d0018ca229618f7926372e56db8e9e010403ce01622252ef5', 'review-hc-up-subwave.py': '786399e488c0866d4a7e652fcc84ace3bcdfb2bd680d65f0be1b88163465a82a', 'review.py': '3ff24ff22592f0c15d20f72ea59ce5701186b9964e6ac44b1a90327787a46c76'}, 'staged_sizes': {'core-case.py': 1553, 'expected-candidate.hsaco': 74168, 'expected-parent.hsaco': 13296, 'fixture-numerical': 1738952, 'hc_up_subwave_arrays.py': 18235, 'review-hc-up-subwave.py': 2404, 'review.py': 2175}, 'whole_seconds': 2400}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):
        raise RuntimeError('frozen HC-up subwave scope differs')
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
    for item in p["installed_files"]:
        if sha_file(item["path"]) != item["sha256"]:raise RuntimeError("installed oracle/runtime code changed")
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
