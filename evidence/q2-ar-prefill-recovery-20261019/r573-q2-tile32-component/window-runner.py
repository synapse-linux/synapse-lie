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
    if set(expected) != {'core-case.py', 'expected-carry.hsaco', 'review.py', 'review-q2-tile32.py', 'expected-parent.hsaco', 'review-attention-mask-union-run.py', 'fixture', 'expected-candidate.hsaco', 'q2-array-oracle.py'}:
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
    if info != {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'q2-tile32', 'timing_route': 'captured_graph_GPU_events', 'performance_assessed': False}:
        raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'schema': 'synapse-lie.q2-tile32.v1', 'label': 'lie-q2-tile32-20261029-r573', 'whole_seconds': 2400, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'cases': ['fixture'], 'case_seconds': {'fixture': 900}, 'fixture_argv': ['./fixture', '--qualify', 'arrays.bin.gz'], 'operation_contract': {'full_array_pairs': 48, 'encoded_FP64_witnesses': 1536, 'changed_input_graph_replays': 3, 'timing_pairs': 32, 'warmup_pairs_per_scope': 2, 'measured_pairs_per_scope': 6, 'repeats_per_arm': 8, 'conditioning_calls_per_arm': 2, 'timed_patterns': [7, 8], 'scopes': ['prepared', 'complete'], 'complete_scope': 'GPU descriptor preparation plus candidate matrix; native uses existing native descriptor map', 'actual_graph_nodes': 11, 'actual_graph_arguments': 108, 'actual_graph_edges': 4, 'invalid_candidate_refusals': 104, 'invalid_GPU_map_controls': 3, 'array_archive_uncompressed_bytes': 6773614272}, 'numerical_contract': {'operator': 'q2-tile32', 'target': 'gfx1151', 'm': 2560, 'logical_k': 640, 'physical_k': 768, 'graph_grid': {'matrix': [20, 'tile_count', 1], 'preparation': [1, 1, 1]}, 'actual_arguments': {'parent': 12, 'candidate': 12, 'preparation': 4}, 'images': {'parent': {'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'bytes': 2173616}, 'candidate': {'sha256': 'f5c018e87e310ff319d43474dceb2a12b9f4324594c8d8d00d90562ee3e19dd7', 'bytes': 91664}, 'carry': {'sha256': '93a131371a58fa93ada2921ed4c1835b729c6502d4a8e936e5054b569b4674f6', 'bytes': 42856}}, 'graph_symbols': {'parent': {'symbol': '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi48ELi2ELb0ELb0ELb1ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'display_name': 'void lie::qwen_hip::routed::RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10, 128, 48, 2, false, false, true, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'candidate': {'symbol': '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi32ELi2ELb0ELb0ELb1ELb0ELb0ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'display_name': 'void lie::qwen_hip::routed::RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10, 128, 32, 2, false, false, true, false, false, false, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'preparation': {'symbol': '_ZN12_GLOBAL__N_117Q2Tile32MapKernelEPKiPiPjj', 'display_name': '(anonymous namespace)::Q2Tile32MapKernel(int const*, int*, unsigned int*, unsigned int)'}}, 'fixture_binary_sha256': 'ed02b9bf1b366d75d81b556d26014a7f6f61c8486c50b22fb40d86a9af473e1d'}, 'comparison_contract': {'arms': ['selected-native48', 'private32'], 'scopes': ['prepared', 'complete'], 'patterns': [7, 8], 'warmup_pairs': 2, 'measured_pairs': 6, 'repeats': 8, 'conditioning_calls': 2, 'all_samples_retained': True, 'minimum_gain_threshold': None, 'descriptor_preparation_charged_in_complete': True, 'model_throughput_assessed': False, 'timing_scope': 'captured graph GPU events; consumer-only and integer-map-plus-consumer separately; equal conditioning, alternating AB/BA; no CPU transfer/oracle time'}, 'array_archive_uncompressed_bytes': 6773614272, 'local_inputs': {'fixture': 'build/q2-tile32-component-r572/qualifier/lie-q2-tile32-qualify', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r573-q2-tile32-component/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r573-q2-tile32-component/review.py', 'review-q2-tile32.py': 'tools/qualification/review-q2-tile32.py', 'q2-array-oracle.py': 'tools/qualification/q2-array-oracle.py', 'review-attention-mask-union-run.py': 'tools/qualification/review-attention-mask-union-run.py', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation/isolated-audit/selected-images/co00.hsaco', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r571-q2-tile32-preparation/isolated-audit/candidate-images/co00.hsaco', 'expected-carry.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r572-q2-tile32-qualifier/map-images/co00.hsaco'}, 'staged_sha256': {'fixture': 'ed02b9bf1b366d75d81b556d26014a7f6f61c8486c50b22fb40d86a9af473e1d', 'core-case.py': 'c66004df4f6ea9a4f6a2889809c96bfa3e8a4039efe3d96c9c9fe1d401036cd4', 'review.py': '40ee4a1f57a32a6781afee02fc13de5288274afe8f087b2a25c150c606b193d6', 'review-q2-tile32.py': 'e7b1b773b86b5bd594fb58a4afc4eb1d9f2d5700d2e674381b63375d2a9dddf2', 'q2-array-oracle.py': '465a904112a86c11e628420311c0544da2a85776f8e34184a107d5a3686b07e1', 'review-attention-mask-union-run.py': 'feedc83adb9076c55ded2ecf506b768381e1436da1ca423571a80f458e094dd3', 'expected-parent.hsaco': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'expected-candidate.hsaco': 'f5c018e87e310ff319d43474dceb2a12b9f4324594c8d8d00d90562ee3e19dd7', 'expected-carry.hsaco': '93a131371a58fa93ada2921ed4c1835b729c6502d4a8e936e5054b569b4674f6'}, 'staged_sizes': {'fixture': 3386424, 'core-case.py': 1072, 'review.py': 931, 'review-q2-tile32.py': 15152, 'q2-array-oracle.py': 2036, 'review-attention-mask-union-run.py': 8144, 'expected-parent.hsaco': 2173616, 'expected-candidate.hsaco': 91664, 'expected-carry.hsaco': 42856}, 'loaded_images': {'parent': {'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'bytes': 2173616}, 'candidate': {'sha256': 'f5c018e87e310ff319d43474dceb2a12b9f4324594c8d8d00d90562ee3e19dd7', 'bytes': 91664}, 'carry': {'sha256': '93a131371a58fa93ada2921ed4c1835b729c6502d4a8e936e5054b569b4674f6', 'bytes': 42856}}, 'image_role_purpose': {'parent': 'selected native BN48 matrix', 'candidate': 'original arithmetic with BN32 matrix', 'carry': 'integer-only compact bounds to BN32 descriptor map'}, 'graph_symbols': {'parent': {'symbol': '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi48ELi2ELb0ELb0ELb1ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'display_name': 'void lie::qwen_hip::routed::RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10, 128, 48, 2, false, false, true, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'candidate': {'symbol': '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi32ELi2ELb0ELb0ELb1ELb0ELb0ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'display_name': 'void lie::qwen_hip::routed::RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10, 128, 32, 2, false, false, true, false, false, false, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'preparation': {'symbol': '_ZN12_GLOBAL__N_117Q2Tile32MapKernelEPKiPiPjj', 'display_name': '(anonymous namespace)::Q2Tile32MapKernel(int const*, int*, unsigned int*, unsigned int)'}}, 'expected_image_sha256': {'parent': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'candidate': 'f5c018e87e310ff319d43474dceb2a12b9f4324594c8d8d00d90562ee3e19dd7', 'carry': '93a131371a58fa93ada2921ed4c1835b729c6502d4a8e936e5054b569b4674f6'}, 'installed_files': [], 'fixed_environment': {}, 'CPU_review_requires': ['numpy'], 'model_inference': False, 'quality_assessed': False, 'performance_assessed': False, 'operator_performance_planned': True, 'production_default_changed': False, 'MTP_optimization_paused': True, 'min_disk_free_bytes': 17179869184, 'min_memory_available_kib': 16777216, 'runtime_min_memory_available_kib': 8388608}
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
