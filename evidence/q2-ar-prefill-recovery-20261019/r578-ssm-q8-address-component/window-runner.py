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
    if set(expected) != {'expected-raw.hsaco', 'fixture-buffer32', 'expected-numerical.hsaco', 'core-case.py', 'fixture-global32', 'review-ssm-wave16.py', 'review-ssm-q8-byte-transport.py', 'review-ssm-q8-native-address.py', 'fixture-raw', 'review-ssm-register-b.py', 'review.py'}:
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
    expected={'fixture-global32': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-native-address', 'comparison': 1, 'full_kernel_ABI': True, 'performance_assessed': False}, 'fixture-buffer32': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-native-address', 'comparison': 2, 'full_kernel_ABI': True, 'performance_assessed': False}, 'fixture-raw': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-byte-transport', 'source_bytes': 44564480, 'alignment_phases': 8, 'arms': 2, 'performance_assessed': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'schema': 'synapse-lie.ssm-q8-address-window.v1', 'label': 'lie-ssm-q8-address-20261029-r578', 'whole_seconds': 3000, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'cases': ['raw', 'global32', 'buffer32'], 'case_seconds': {'raw': 180, 'global32': 900, 'buffer32': 900}, 'fixture_argv': {'raw': ['../fixture-raw', '--qualify', 'arrays.bin.gz'], 'global32': ['../fixture-global32', '--qualify', 'arrays.bin.gz'], 'buffer32': ['../fixture-buffer32', '--qualify', 'arrays.bin.gz']}, 'operation_contract': {'cases': ['raw', 'global32', 'buffer32'], 'raw_byte_alignment_cases': 16, 'raw_source_bytes': 44564480, 'raw_byte_archive_uncompressed_bytes': 713034240, 'complete_numerical_cases_per_variant': 11, 'full_numerical_array_pairs_per_variant': 22, 'encoded_FP64_per_variant': 44, 'changed_input_graph_replays_per_variant': 3, 'invalid_binding_refusals_per_variant': 19, 'timing_pairs_per_variant': 8, 'warmup_pairs': 2, 'measured_pairs': 6, 'graph_nodes_per_variant': 16, 'graph_argument_values_per_variant': 152, 'all_samples_retained': True, 'minimum_gain_threshold': None, 'model_throughput_assessed': False}, 'numerical_contract': {'operator': 'ssm-original-q8-address', 'm': 16384, 'k': 2560, 'channels': 10240, 'taps': 4, 'original_kernel_argument_bytes': 160, 'original_K16_order': True, 'no_precision_or_layout_change': True}, 'comparison_contract': {'arms': ['native64', 'global32', 'buffer32'], 'timing_scope': 'complete projection plus convolution boundary; buffer resource setup included; no CPU oracle/transfer time', 'pairs_per_variant': 8, 'warmup_pairs': 2, 'measured_pairs': 6, 'conditioning_calls_per_arm': 24, 'all_samples_retained': True, 'minimum_gain_threshold': None}, 'array_archive_uncompressed_bytes': 10314300288, 'local_inputs': {'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r578-ssm-q8-address-component/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r578-ssm-q8-address-component/review.py', 'review-ssm-q8-byte-transport.py': 'tools/qualification/review-ssm-q8-byte-transport.py', 'review-ssm-q8-native-address.py': 'tools/qualification/review-ssm-q8-native-address.py', 'review-ssm-register-b.py': 'tools/qualification/review-ssm-register-b.py', 'review-ssm-wave16.py': 'tools/qualification/review-ssm-wave16.py', 'fixture-global32': 'build/q2-ssm-q8-address-qualifier-r577/lie-ssm-q8-address-1', 'fixture-buffer32': 'build/q2-ssm-q8-address-qualifier-r577/lie-ssm-q8-address-2', 'fixture-raw': 'build/q2-ssm-q8-address-qualifier-r577/lie-ssm-q8-transport', 'expected-raw.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r577-ssm-q8-address-qualifier/raw-images/co00.hsaco', 'expected-numerical.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r577-ssm-q8-address-qualifier/global32-images/co00.hsaco'}, 'staged_sha256': {'core-case.py': '11d6d4210ed786b58bac72f9c73d31f16e72797058e5127f887cbd9d9ba449c3', 'review.py': '85314c38d18acadaa3328b4a56df321c295480b8bd096af6a04583380c3d4f5e', 'review-ssm-q8-byte-transport.py': '7250b6d35a226a30c006727cb8e0e8409bcf6aaa42017522fcabf1f3acafcd82', 'review-ssm-q8-native-address.py': '2208ddb0db9234b51adab4fe59e605ca9ccd68518e1413396a12aa1be87403d2', 'review-ssm-register-b.py': '2fa9fb07c207bba5d7c008a03d241ff41fad3aa1251dedb7a37f1893512c27c5', 'review-ssm-wave16.py': 'ea9cf2f9d6aafac95eaea8d918d4c2446600134b4c98d97d642fdad4eb4d059f', 'fixture-global32': 'b4422222d4f0c425f8d21407cac4ac191815726c70eb0333b180cd0d54b47a54', 'fixture-buffer32': '3cbe43b01cd3a19da39e93d4f8e0b74199cf0d74aee500f4cf0ac5f4d8be2385', 'fixture-raw': 'a8f8b596c0c01d394110b7934c4bece01ab9b44c1da50ee4c41a699d2e217f22', 'expected-raw.hsaco': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'expected-numerical.hsaco': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56'}, 'staged_sizes': {'core-case.py': 1650, 'review.py': 2610, 'review-ssm-q8-byte-transport.py': 3196, 'review-ssm-q8-native-address.py': 1499, 'review-ssm-register-b.py': 3445, 'review-ssm-wave16.py': 19093, 'fixture-global32': 2437304, 'fixture-buffer32': 2437304, 'fixture-raw': 109544, 'expected-raw.hsaco': 38872, 'expected-numerical.hsaco': 2222720}, 'loaded_images': {'raw': {'parent': {'sha256': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'bytes': 38872}, 'candidate': {'sha256': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'bytes': 38872}}, 'global32': {'parent': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}, 'candidate': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}}, 'buffer32': {'parent': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}, 'candidate': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}}}, 'image_role_purpose': {'raw': 'all original integer Q8 bytes/alignment; no timing', 'numerical': 'complete original arithmetic; address-only variants'}, 'graph_symbols': {'NATIVE': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi0ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'GLOBAL': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi1ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'BUFFER': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'BOUNDARY': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_121SsmConvBoundaryKernelEPKfS4_S4_Pfjjj'}, 'expected_image_sha256': {'expected-raw.hsaco': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'expected-numerical.hsaco': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56'}, 'installed_files': [], 'fixed_environment': {}, 'CPU_review_requires': ['numpy'], 'model_inference': False, 'quality_assessed': False, 'performance_assessed': False, 'operator_performance_planned': True, 'production_default_changed': False, 'MTP_optimization_paused': True, 'min_disk_free_bytes': 17179869184, 'min_memory_available_kib': 16777216, 'runtime_min_memory_available_kib': 8388608, 'fixture_names': ['fixture-raw', 'fixture-global32', 'fixture-buffer32'], 'preflight_identities': {'fixture-global32': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-native-address', 'comparison': 1, 'full_kernel_ABI': True, 'performance_assessed': False}, 'fixture-buffer32': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-native-address', 'comparison': 2, 'full_kernel_ABI': True, 'performance_assessed': False}, 'fixture-raw': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-q8-byte-transport', 'source_bytes': 44564480, 'alignment_phases': 8, 'arms': 2, 'performance_assessed': False}}, 'child_plans': {'raw': {'schema': 'synapse-lie.ssm-q8-byte-transport.v1', 'cases': ['fixture'], 'performance_assessed': False, 'operator_performance_planned': False, 'staged_sha256': {}, 'loaded_images': {'parent': {'sha256': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'bytes': 38872}, 'candidate': {'sha256': 'cabf31f7c2637d0f8de9885720a2c594edebeff7d00093048285172cc54f34e5', 'bytes': 38872}}, 'source_bytes': 44564480}, 'global32': {'schema': 'synapse-lie.ssm-q8-native-address-component.v1', 'cases': ['fixture'], 'performance_assessed': False, 'operator_performance_planned': True, 'staged_sha256': {}, 'loaded_images': {'parent': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}, 'candidate': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}}, 'comparison_id': 1, 'array_encoding': 'interleaved-16k-v1', 'function_symbols': {'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi0ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi1ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_121SsmConvBoundaryKernelEPKfS4_S4_Pfjjj'}}, 'buffer32': {'schema': 'synapse-lie.ssm-q8-native-address-component.v1', 'cases': ['fixture'], 'performance_assessed': False, 'operator_performance_planned': True, 'staged_sha256': {}, 'loaded_images': {'parent': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}, 'candidate': {'sha256': '01844bac60edcb25144ca818f7cf6a9a361c211d9acc7b0a1fbc21a7b2828c56', 'bytes': 2222720}}, 'comparison_id': 2, 'array_encoding': 'interleaved-16k-v1', 'function_symbols': {'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi0ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_126DenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT9_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_121SsmConvBoundaryKernelEPKfS4_S4_Pfjjj'}}}, 'child_plan_sha256': {'raw': '00c30b71c814370d8f4e9342b7218effecbf4c8cb4559e83c34f70a80ec416fe', 'global32': '7cc795e359a7f638475a2ca134fdd871441c14a1dacd8b6e4feb3fc486fc94b8', 'buffer32': '701f97053410a0ce8c9d50d09bad5732f55cd5e0c8542b9fc5c8e36d9aba2215'}, 'case_image_files': {'raw': 'expected-raw.hsaco', 'global32': 'expected-numerical.hsaco', 'buffer32': 'expected-numerical.hsaco'}}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):
        raise RuntimeError('frozen original-Q8 SSM scope differs')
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
