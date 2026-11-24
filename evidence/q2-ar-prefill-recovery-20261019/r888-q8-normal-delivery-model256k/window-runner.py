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
    if set(expected) != {'fixture-candidate', 'expected-hint.hsaco', 'core-case.py', 'walk-review.py', 'tokens.json', 'expected-cu.hsaco', 'review.py', 'reference-frontiers.json', 'storage-inspect.py', 'fixture-control'}:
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
    for row in p["installed_files"]:
        path=Path(row["path"])
        if sha_file(path)!=row["sha256"] or ("bytes"in row and path.stat().st_size!=row["bytes"]):
            raise RuntimeError("Installed SDK identity changed: "+str(path))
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
        "scope": "Whole original-model diagnostic process including loading,profiling and checks;not unprofiled throughput"})
    return child.returncode


# SPDX-License-Identifier: MIT
def validate_preflight(info,name):
    expected={'fixture-control': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}, 'fixture-candidate': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}}
    if name not in expected or info!=expected[name]:raise RuntimeError("model client identity differs")


def validate_scope(p,root,method_only=False):
    def same(a,b):
        return type(a)is type(b)and (a.keys()==b.keys()and all(same(a[k],b[k])for k in a)if isinstance(a,dict)else len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))if isinstance(a,list)else a==b)
    expected={'MTP_optimization_paused': True, 'actual_model_processes': 6, 'all_samples_retained': True, 'archive_limits': {'per_file_bytes': 536870912, 'total_collected_bytes': 3221225472}, 'authorization': 'Standing user .157 optimization authorization,CPU100C,owner-waived FDs/ports. Six canonical original-Q2 C1 AR PP2048/TG128 walks at all128frontiers through256K: two process warmups and four ABBA. Compare saved normal R790 native-CU to qualified R886 hint delivery with identical frontend objects/protocol. No private hint override,build/install/tuning/conversion/model hash/foreign cleanup or future grant.', 'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'build_proof_sha256': '6558e9006a9b00fcae4e59569c529ea9577c758fe4303e3354e7584ae7fdccac', 'case_seconds': {'candidate-a': 1500, 'candidate-b': 1500, 'candidate-warmup': 1500, 'control-a': 1500, 'control-b': 1500, 'control-warmup': 1500}, 'case_specs': [{'candidate': False, 'loaded_roles': {'parent': 'cu', 'candidate': 'cu'}, 'maximum': 262144, 'measured': False, 'name': 'control-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True, 'fixture': 'fixture-control'}, {'candidate': True, 'loaded_roles': {'parent': 'hint', 'candidate': 'hint'}, 'maximum': 262144, 'measured': False, 'name': 'candidate-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True, 'fixture': 'fixture-candidate'}, {'candidate': False, 'loaded_roles': {'parent': 'cu', 'candidate': 'cu'}, 'maximum': 262144, 'measured': True, 'name': 'control-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False, 'fixture': 'fixture-control'}, {'candidate': True, 'loaded_roles': {'parent': 'hint', 'candidate': 'hint'}, 'maximum': 262144, 'measured': True, 'name': 'candidate-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False, 'fixture': 'fixture-candidate'}, {'candidate': True, 'loaded_roles': {'parent': 'hint', 'candidate': 'hint'}, 'maximum': 262144, 'measured': True, 'name': 'candidate-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False, 'fixture': 'fixture-candidate'}, {'candidate': False, 'loaded_roles': {'parent': 'cu', 'candidate': 'cu'}, 'maximum': 262144, 'measured': True, 'name': 'control-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False, 'fixture': 'fixture-control'}], 'cases': ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b'], 'comparison_contract': {'baseline_unchanged': True, 'cache_ram_mb': 0, 'chunk': 2048, 'context_capacity': 262273, 'generated_tokens': 128, 'live_session_cache': False, 'measured_order': 'ABBA', 'minimum_gain_threshold': None, 'output_ID_gate': False, 'physical_new_tokens': 2048, 'pointwise_comparison': True, 'process_warmups': 2, 'profiled_timing_used': False, 'protocol': 'core-corpus-walk-v2', 'restore': 'auto', 'retained_sample_spread': True, 'same_executable_path': False, 'selected_control': 'Qualified R790 normal native-CU build with MTP view fixes; R886 candidate includes normal hint and host observation integration', 'same_frontend_objects': True, 'comparison_scope': 'net-normal-build-upgrade'}, 'cpu_limit_mc': 100000, 'depths': [2048, 4096, 6144, 8192, 10240, 12288, 14336, 16384, 18432, 20480, 22528, 24576, 26624, 28672, 30720, 32768, 34816, 36864, 38912, 40960, 43008, 45056, 47104, 49152, 51200, 53248, 55296, 57344, 59392, 61440, 63488, 65536, 67584, 69632, 71680, 73728, 75776, 77824, 79872, 81920, 83968, 86016, 88064, 90112, 92160, 94208, 96256, 98304, 100352, 102400, 104448, 106496, 108544, 110592, 112640, 114688, 116736, 118784, 120832, 122880, 124928, 126976, 129024, 131072, 133120, 135168, 137216, 139264, 141312, 143360, 145408, 147456, 149504, 151552, 153600, 155648, 157696, 159744, 161792, 163840, 165888, 167936, 169984, 172032, 174080, 176128, 178176, 180224, 182272, 184320, 186368, 188416, 190464, 192512, 194560, 196608, 198656, 200704, 202752, 204800, 206848, 208896, 210944, 212992, 215040, 217088, 219136, 221184, 223232, 225280, 227328, 229376, 231424, 233472, 235520, 237568, 239616, 241664, 243712, 245760, 247808, 249856, 251904, 253952, 256000, 258048, 260096, 262144], 'excluded_samples': 0, 'expected_event_counts': {'complete': 1, 'core_ready': 1, 'identity': 1, 'input': 128, 'job': 128, 'kernel_dispatch': 1, 'sample': 128, 'walk_point': 128}, 'expected_identity': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'off', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'off', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'checkpoint_timing': 'capture and restore/replay excluded from new-suffix PP and TG; retained in job total and separate counters', 'cohort_kind': 'independent-users', 'context_capacity': 262273, 'ctx_max': 262144, 'ctx_start': 2048, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'ignore', 'event': 'identity', 'execution': 'shared-reactive-core', 'frontier_count': 128, 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'input_kind': 'physical-tokens', 'live_session_cache': False, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'measurement_contract': 'core-corpus-walk-v2', 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefill_measurement': 'new physical tokens after temporary core checkpoint restore or untimed prefix replay', 'prefix_cache_bytes': 0, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reactive_probe': False, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 1, 'rope_scaling': 'yarn2', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'step_incr': 2048, 'suite': 'corpus-walk-core', 'synthetic': False, 'temporary_checkpoint_max_payload_bytes': 18446744073709551615, 'temporary_checkpoint_policy': 'snapshot-auto', 'users': 1, 'vision_model': '', 'warmups': 0}, 'expected_images': {'cu': {'bytes': 56896, 'sha256': 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c'}, 'hint': {'bytes': 57344, 'sha256': 'b6a92336ff5b537d3b466f81e13761ffa1ae273b330e613466ef4f4d48cb6e50'}}, 'fixed_environment': {'LIE_QWEN_AR_Q8_REGISTER_ROWS': '0', 'LIE_QWEN_AR_Q8_ROW_WAVES': '0', 'LIE_QWEN_AR_Q8_SHARED_INPUT': '0', 'LIE_QWEN_MTP_EXACT_DOWN': '1', 'LIE_QWEN_MTP_GROUPED_GATE': '1', 'LIE_QWEN_MTP_HC_DOWN8': '1', 'LIE_QWEN_MTP_HC_PAIR': '1', 'LIE_QWEN_MTP_ROUTER_ROWS': '1', 'LIE_QWEN_MTP_SHARED_ROWS': '1', 'LIE_QWEN_MTP_TOPK_ROWS': '1', 'LIE_QWEN_PLE_CACHE64K': '0', 'LIE_QWEN_PREFILL_OUTPUT_TILE128': '0', 'LIE_QWEN_PREFILL_Q2_STAGE4': '0', 'LIE_QWEN_PREFILL_SSM_SCHEDULE': '0', 'LIE_QWEN_PREFILL_SSM_TILE128': '0'}, 'fixture_names': ['fixture-control', 'fixture-candidate'], 'future_grant': False, 'hypothesis': 'Measure net normal-build delivery including host-observability changes; isolated private-leaf attribution remains R870. No isolated numerical-kernel gain is inferred from this whole-build comparison.', 'installed_files': [{'bytes': 26727894, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/attention-tagged-normal-r718/libgufo_core.a', 'sha256': 'd23f5888e86b502462ef241daf961ad62763251d585e301eb317b8b48fe34c55'}, {'bytes': 26269620, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/attention-tagged-normal-r718/libgufo_qwen38_flash_next.a', 'sha256': 'd5cb873bd9271ec9bd8686f96ef23639c4489161e0756d02daeac450dd32667d'}, {'bytes': 319422, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/attention-tagged-normal-r718/liblie_qwen_matrix.a', 'sha256': '3140daf5e1428157ad8bf824d7406c0ed4c33f0179e3d556651be60788bb65cf'}, {'bytes': 20101142, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-hc-recovery-r372b/src/models/qwen38_flash_next/libgufo_qwen38_flash_next_mmq.a', 'sha256': 'a076a4f446df833600035db307b3e46409646d7f0e56972c05a9615af64c7608'}, {'bytes': 45808, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-indexer-carry-normal-r406/indexer-carry-normal-main.o', 'sha256': 'c1e93b3d1157ccbeb9076bf4e1be8d94d153df88421be2c2dc272cfe8a9f45a0'}, {'bytes': 124056, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-bench.dir/tools/core-bench.c.o', 'sha256': '4086b9d86403a2103767d7d711c3042163c10e3d2e40ee8e461399d6c73be2e0'}, {'bytes': 68432, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-bench.dir/tools/lie-bench.c.o', 'sha256': '0974b244cfde7fad57a28d90e500cf3d7d3df866542f930c1970a320a04deae9'}, {'bytes': 35320, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-bench.dir/tools/state-bench.c.o', 'sha256': 'd74dfdd7b4a87ac2f86c74204d199cf5573ec26f1a23ad5bb09827f51d47d9ac'}, {'bytes': 14248, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/actuator.c.o', 'sha256': '8a755c1e7728411033885ec874a113c1624652582b530e0bb6f6f69c734f2625'}, {'bytes': 16480, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/connection_transport.c.o', 'sha256': 'd7628e88a1da5c7ed3fb0c0813499280d5e234161b667f3c056246c1bd904a6c'}, {'bytes': 9456, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/debug_witness.c.o', 'sha256': '76bacfbd5939bc677d48473e1d8f747ee9b146aacdd3bf0d9a66b78f3bda962e'}, {'bytes': 2568, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/event_delivery.c.o', 'sha256': '3af89709c2461ad916eebfe0d07161563170176162055fe1261beb2458b22f72'}, {'bytes': 4120, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai.c.o', 'sha256': '5da5d59c48f039f8a821801d9980cad62578ad76f5a004e2ea36c9009f095515'}, {'bytes': 1976, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_admission.c.o', 'sha256': 'f10dd00e93585766e37c2fe7e459362dd45459c1750325f6165945792ee45ed4'}, {'bytes': 5840, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_admission_bridge.c.o', 'sha256': '223d225c36d6b1d86c88ecddd032e25ce9656a56f24123a5c53c3b99967b796d'}, {'bytes': 11872, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_choices.c.o', 'sha256': 'd7ffa5a27116f385d8f22355e893933826bae08bfed93140b1e59c6ec3be5440'}, {'bytes': 2456, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_models.c.o', 'sha256': '2ccecd7407a5b1afac02c1ef88aeda04a5e0865dda6efcb40cfe7b406db42b5f'}, {'bytes': 3632, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_replay.c.o', 'sha256': 'f6515f32a918af180d6ab9265d90bc14ef520b01fa60beec4dadd171a2ef69c2'}, {'bytes': 4272, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_request_options.c.o', 'sha256': '1f6d2c73c6eb77eac25ac45abccde15902473a9b22f015169b7a3453feaaa4d1'}, {'bytes': 8992, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_single.c.o', 'sha256': '1970603c71e464fc502dd3a24ece2f0e862621b61a492301eb8456b7f02fcd99'}, {'bytes': 5104, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_steering.c.o', 'sha256': '0bcdc2a96029b6f32f35364b6bc7fab5a2105e02191fdcbf5feb99034a8f63ca'}, {'bytes': 4152, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_steering_parse.c.o', 'sha256': '684c73cbaa1712dd412ca946a105be98dd756ce04dfb215935cf0cc1143ad4b6'}, {'bytes': 7520, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_steering_wire.c.o', 'sha256': '87db7d1f0589dc557caa81e740cfea5bbd1859cb6019e2282bbe9644c8bbb76e'}, {'bytes': 10136, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_stored.c.o', 'sha256': '75c3fc29f57e64459a8185eed3ca11b4d88a34a44f3f28bd78842e2c6ee24281'}, {'bytes': 3200, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_stored_metadata.c.o', 'sha256': '766f99554c23ec6fce0be6f69bf3ff072e19aac9e6cc231883bc2b30cca5ed40'}, {'bytes': 7416, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_stored_wire.c.o', 'sha256': '874beb404a53cdbb654fd07c72b9fb5e2812dd41e4ef579723a998354f55fbb0'}, {'bytes': 11264, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/openai_wire.c.o', 'sha256': 'be84a2940b53cffbc8e9a471a7f9ff0b55253876aa2efe7ae81a52232200efb1'}, {'bytes': 3312, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/request_admission.c.o', 'sha256': 'ce3ae1886c3c154a27a900ffca7cd87d29310ed44007001237662e8e69408940'}, {'bytes': 4672, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/request_lifecycle.c.o', 'sha256': 'ec0c2cda5aaa538ea6525a1f6c54f7b1758df2e36fa4c3a6915f324ac8290415'}, {'bytes': 9912, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/request_transport.c.o', 'sha256': '1f222554e20b44b7a5eb9528a3a2817f10ea7e434b13b5d480db65c3ef9c4b62'}, {'bytes': 7712, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/response.c.o', 'sha256': '4079c9194d0ea098a7ef085d3ffc99793b268112a972620e3637b4f7b3f2ac11'}, {'bytes': 19712, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/server_options.c.o', 'sha256': 'f0a3b7b130cad204330f1fbdc8ea719d2f30061a61eb391369f0188994104779'}, {'bytes': 4616, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/server_views.c.o', 'sha256': '3ba71741047842d9d355fbf92836b1400ce869bd4c17a2a2437e2fe15117c8de'}, {'bytes': 3264, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/stored_admission.c.o', 'sha256': '8fec51c7705f8be634b3ee57d2f4f631522744cd37880dca3ec867c98c72b294'}, {'bytes': 2456, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/stored_job_attach.c.o', 'sha256': 'f9d527812aee2e4e78c356cc00a5b4002c7bbd30998cb31aaae0a021789a7133'}, {'bytes': 10232, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/stored_lifecycle.c.o', 'sha256': '77c0c138e19865a264c60a0981eed8e4c42f555eb2ff5f8794e27267c26d3877'}, {'bytes': 2952, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/stored_record_prepare.c.o', 'sha256': 'bd24aee04ba9de4c410fee8e5b7db96e7b9efacae13cf0ad6c03958e308c37c2'}, {'bytes': 32632, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/telemetry.c.o', 'sha256': '8066d00cbbb3187e896384fef8b0c8d13f8b73409f63c850a671196087a24ee3'}, {'bytes': 4880, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/telemetry_bridge.c.o', 'sha256': '1388a52ab00dc02e35d449ee65763dfe9c9e00e6a112f13ccb8cd58d16531b85'}, {'bytes': 34664, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/telemetry_detail.c.o', 'sha256': '5e2b848e990f46711a4415b6e44dc2151b17d7ba0e0d116205bf08d135fc21f7'}, {'bytes': 17904, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/telemetry_registration.c.o', 'sha256': '80b54c6dfd4a780677215833399dff15fdca885f57c98433c6ac081b667c2e7c'}, {'bytes': 1736, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/http/url.c.o', 'sha256': '867470c50b2c7f4f47d4c259bd32c6d5a433ba613f1f117f83407b99b1d5b1e5'}, {'bytes': 11520, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/CMakeFiles/synapse-lie-server.dir/src/server.c.o', 'sha256': '1d4efb393c95ed4a00377ab900049834cc58e3aa553c2c3bd5d78431cce9f5aa'}, {'bytes': 1632, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/direct-main.o', 'sha256': '4ed38a21013c05489459b25c95a63d01de4febe683067ac7e7e91dd55db74b19'}, {'bytes': 468380, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_bench_native.a', 'sha256': '56f9c2cc1627eb289c5977a525bbe24eb42da2263c4144e48139fa0ddf3a907a'}, {'bytes': 4956, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_byte_bpe.a', 'sha256': '02a6f2e546e51315c14665a0068f763c5ad26a64eacee29e4fbf913cc3e7f756'}, {'bytes': 3804, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_chat_history.a', 'sha256': 'c7a88f856cbdcad6da8d304a53e97ca9a2cad443b1a8682021321f6bd637b201'}, {'bytes': 361206, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_core.a', 'sha256': 'dfc283938ab5655f5a1be86225942307a3b9bd0eee6d78c88ca662ce2ab63337'}, {'bytes': 6300, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_dispatch.a', 'sha256': 'd621891075b873e0de142d1951c5defd9f698b0696174ec06886539a93cd22a8'}, {'bytes': 5522, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_file_mapping.a', 'sha256': '54c339d2a34fa90bfe03481abe09d454a8737a017bef4f0665de75062759fe69'}, {'bytes': 12232, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_flow.a', 'sha256': '65dd03c1435230f6ba924efaf2cf9569c31fa0c23ba820aff983005b26cc4309'}, {'bytes': 47614, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gguf.a', 'sha256': '762a58680f6f6d6fd767241cafccc294be7cec06016fbcdec13b4d6fc7f546db'}, {'bytes': 3296, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gguf_geometry.a', 'sha256': 'be078091a0afd2c8cc81d976bde6fe420f4abff5ef9908596ecd08b2b8e868fa'}, {'bytes': 10498, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gguf_metadata.a', 'sha256': '767aed7c13fd3b769ab53efef8d91b0d329a80bbec7dc3921f925cb5c56a3ca2'}, {'bytes': 16508, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gguf_reader.a', 'sha256': '39726dd8bde253b3912f5d317ab9f5d95e9ff241cddb71a61860dafb27e436a5'}, {'bytes': 9226, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gguf_tensors.a', 'sha256': '6ded6f2d96a4d7e3aa8c863ed67950fd4acc1f0abf0bb16e3fe0bc8d61875bde'}, {'bytes': 11866, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_grammar_unicode.a', 'sha256': 'edf47f7affdf6a8b4f48fffc0ac30de204356304307c827b793371f130e41983'}, {'bytes': 1511848, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_gufo.a', 'sha256': '387d4bf97ced453bfc7b3253d147f1a9be7d94c62ff67c4f4cfcbccc206e4218'}, {'bytes': 7076, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_inference.a', 'sha256': '80969de9680ed6e6590882a4a5e9c6879985964190f063e5208db24a3db52ab8'}, {'bytes': 5352, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_kernel_plan_json.a', 'sha256': 'eff6b918d81a9a54e247567ed3331d5df2792a27b809dc628388164db298ee85'}, {'bytes': 11926, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_kvc.a', 'sha256': '8f175cdba411014b75fed5d6e47c375e8337205a6a601f2445cc86816066f4bb'}, {'bytes': 9202, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_memory_live.a', 'sha256': '5eff7b850cf9eb99b77e02a1996c8766e33fc69277cadf45cff34ead563140b0'}, {'bytes': 2534, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_memory_live_linux.a', 'sha256': '702013d1c25507b3ad6d9233397c69769075b1c640f72716d8633f6e2b1ec374'}, {'bytes': 23088, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_metrics.a', 'sha256': '4ea8e12ce4d800690ce2b716a79adf6accc2c51ada19fb9016e627141bc4ec02'}, {'bytes': 60776, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_model_config.a', 'sha256': 'd7f7a12010e73713288b609a953735bb62626f5145e8b3ff2798750c3bf3174d'}, {'bytes': 7002, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_model_files.a', 'sha256': '00d708168f740308bd385c685418c2df511d7a7b4123ddcbab221d4d69cc9873'}, {'bytes': 1516, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_model_open.a', 'sha256': '50e2de3dd042fa6428d190ea8b6bd2b5c42892451b53c9f6a7b1ec2964921401'}, {'bytes': 5540, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_model_root.a', 'sha256': '5bc4a8d571f4e4348dc1dca337088cacbb763d8ba1d59fde051986661d736a7b'}, {'bytes': 3608, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_prompt.a', 'sha256': '7452705f8548fc1fb33a546210f4dbfeb5059e1a0a37573d5107915c70c6f3d5'}, {'bytes': 9128, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_prompt_policy.a', 'sha256': '8594299d33196b327224e72172e97c671d56562f3aaa29f413f40a2b94824bd7'}, {'bytes': 8940, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen35_split.a', 'sha256': 'd399799b1bb97ae3be19de2748d9412d87a00504d5425e6ae9cc17f47ab3e6a6'}, {'bytes': 26460, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_chat.a', 'sha256': '5a11ce94aae6a06eb3c901f61422d589f440e9160cf74061c57e62be33889eed'}, {'bytes': 48790, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_gguf_catalog.a', 'sha256': '297382f68fd8d672f827b4ffaf1ab41cc5cb0d65650c21c41be758e400692b4f'}, {'bytes': 46142, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_kvc.a', 'sha256': '5e38cdae52f1dd6f6281cdc53666b34eec86f76c1174f74914bd7c86e59b1a97'}, {'bytes': 1628, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_model_construction.a', 'sha256': 'bf26ad682f7f18d478367b075e57379ceb07dffdbf2ca3a557fcedb917b0ac7b'}, {'bytes': 18044, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_mtp_batch.a', 'sha256': '77ac0825ecc06c029597f801a88bc69206a302e367837636da5e32079c24d10a'}, {'bytes': 42026, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_ngram.a', 'sha256': '300b4654419b4c95d197e160d92bf4d865705a52cf5fd0f08473cb5061721790'}, {'bytes': 28220, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_session_control.a', 'sha256': '5be682553f70aef79163bef4bf6d8f7fb596047a6362b7321f21a2b20699a78e'}, {'bytes': 3160, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_state.a', 'sha256': 'b76caffd831dfe06cd030131b8a2ebdf7cb55a603603fb9d4ee3ffd677c06016'}, {'bytes': 20194, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_qwen_tokenizer.a', 'sha256': '4f4ad8aabaa4af18d2263b3bf554cb610da82751645f7e61d3dcc6b6e0958fc6'}, {'bytes': 5876, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_reasoning.a', 'sha256': 'ae5f449350d786cc8c876ea1307d795a75fbd5b5d3292ba9eec9e08083265d53'}, {'bytes': 4678, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_release_plan.a', 'sha256': 'f01c014aaa50883fa232494885b47d38c18ae2d7c400cff59bafc86185808992'}, {'bytes': 3670, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_resource_slot.a', 'sha256': '4af4c93b337b6fd452b7bf055370a18868bc17bd876662bc67190ce3a2e2cef0'}, {'bytes': 15670, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_retention.a', 'sha256': '029160ed2fd34e80ee3ad68519564d23e04ab02cf7c30d9e38abaf1efd601123'}, {'bytes': 5506, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_rope.a', 'sha256': '8bc586bb1a23d28ac3301bb14b6a7c3082b6d6a1d825e332490f8933e6031538'}, {'bytes': 19416, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_row_backing.a', 'sha256': 'd2075dab4ea3f62b13b8b528c946758f0bdf8b929910a6033b573216f7b784f1'}, {'bytes': 18054, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_row_gather.a', 'sha256': 'f5dbb10616cbafc607cbcdbb514ff34917305b3753d0994c4e675fcbff6acb0f'}, {'bytes': 32192, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_row_reader.a', 'sha256': '3929e598c9c8f5ead57084c867fd7303b075f393866add4f352becde4b71d945'}, {'bytes': 156382, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_runtime.a', 'sha256': '888a6904caefcd9c3946d554d55f5ded83257e663a1bcb969097dbd8c41b47f0'}, {'bytes': 651620, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_sampling.a', 'sha256': 'db5ec191675d64da646c5ab0b1b27cc55ee9f08c56e4eca7fa6cae848207ce9a'}, {'bytes': 3786, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_scheduler.a', 'sha256': 'b24aca4dfb5bec78eb43c061aa615658c182171d804766c4c1b403435449347c'}, {'bytes': 12970, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_sequence_policy.a', 'sha256': 'a1bafde6e111b5d81ece4261ffabdb64c1fb8680703af11bf58b8a64d7f1afb3'}, {'bytes': 25046, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_session_storage.a', 'sha256': 'a6b4f69751d01b07681ce7425375a8319e42ff4b6392571abd42a04eeee8750f'}, {'bytes': 22422, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_state.a', 'sha256': 'd6bb0212eaafdf9e6b1b3e05c98e71c7841de2ca2442d32444c763975432d908'}, {'bytes': 51410, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_steering.a', 'sha256': 'cbd08aa5c549d5520250cda16ddb911b0b0623f7f1a01a24add0f2f04d483734'}, {'bytes': 10748, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_steering_state.a', 'sha256': '35ad643d13a1114c2d2e50637bb6896fc20d91e7822f5cb5ec98c4caade9f7cc'}, {'bytes': 81782, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_store.a', 'sha256': '4dc282eedc9857a58f12fe1a003f111d7703b78bdc4be3860fdfbe7a9539066b'}, {'bytes': 3170, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_text.a', 'sha256': '37feda6db38ba9ae75c40776fa41312b5494ad107c34e04f4097739362bded69'}, {'bytes': 5758, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_tool_arguments.a', 'sha256': 'f4165b09128ff8ace7594dc960074379643011a727f52f98926db6c73773563c'}, {'bytes': 7152, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_vision.a', 'sha256': '281803dc1abafdcf14da6590787222544b4cfb64a1137c30b4b33762192a4f27'}, {'bytes': 10182, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_vision_image_decode.a', 'sha256': 'e634d98e1a6454f354d7de5bac29dfdde951fc8a767251326b5f29dffeb1de7b'}, {'bytes': 12148, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_weight_decode.a', 'sha256': '14d4cff4f6414df557eb6689f89d8a6a3761a40ce1491054a86749a8c89ff785'}, {'bytes': 17764, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_weight_upload.a', 'sha256': 'c73d2646236a68cb6d426ae89864e64bc99061f6a31cd4e673ddcbdaa255c9c7'}, {'bytes': 88690, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/liblie_weights.a', 'sha256': '9ec28137960945c73aadf4cd88424c048dde12315cc9ecc5425475b7c579d428'}, {'bytes': 465262, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-attention-tagged-normal-build-20261105-r718-r2/workspace/build/q2-product-recovery-r372/third_party/libuv/libuv.a', 'sha256': '3917e193667426b0a9c0df89b0743a370b9861a407b4ae00f97b5a761eabd5d0'}, {'bytes': 16000, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-mini-context-server-build-20261107-r866/workspace/build/response.c.o', 'sha256': '51efc3226652cd2d1bd814880f41b2f0e483f19d09adb55fe64ac0fcdff179a6'}, {'bytes': 26482070, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-mtp-matrix-views-normal-build-20261106-r790/workspace/build/model/libgufo_qwen38_flash_next.a', 'sha256': '4055d599209086c91594f5f3dd46e0ebab1f1df2839d0d2f3ecb3fc213787724'}, {'bytes': 26727934, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-cu-normal-build-20261105-r757/workspace/build/model/libgufo_core.a', 'sha256': '09a7425825c1efce311c98156ec5901266596d1665e811ae75c7be1eb0f9b7d2'}, {'bytes': 26480398, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-cu-normal-build-20261105-r757/workspace/build/model/libgufo_qwen38_flash_next.a', 'sha256': '05af46b251f86e4590f77205c4a3b2a376bd6493493755e248ef96d9595a39aa'}, {'bytes': 339198, 'path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-cu-normal-build-20261105-r757/workspace/build/model/liblie_qwen_matrix.a', 'sha256': 'bd0585113650fc63caf20fad715171cbdf18f7d3eb4466ddb10924f309da448c'}, {'bytes': 28625040, 'path': '/opt/rocm/lib/libamdhip64.so', 'sha256': '4472e429b1ebae2a7230cf77ab591fffa20d91e5d1a0405daaae1c438b18f7ea'}, {'bytes': 697536, 'path': '/opt/rocm/lib/libhipblas.so', 'sha256': '97c880fd351c3fee31c867bf7303e894377f3d31a11b6ce83f8cea83d4f9d85f'}, {'bytes': 66299912, 'path': '/opt/rocm/lib/libhipblaslt.so', 'sha256': 'b968e32e8ad22b1812c2b1502b5eddb0fdabf5fead95b5fd447a8cf0e208bff3'}, {'bytes': 4570184, 'path': '/opt/rocm/lib/libhsa-runtime64.so', 'sha256': '0da170e0171beaa5cccbe8221a9f772121c7a51d27773a36cc3a07fb4fb37265'}, {'bytes': 287095592, 'path': '/opt/rocm/lib/librocblas.so', 'sha256': '9f1f808ac10d3aed67d2893ad83a840311362db6b25d0eacdb3c7fcc60923c9b'}, {'bytes': 178158016, 'path': '/opt/rocm/llvm/bin/clang', 'sha256': '4fe3d39c0f2cf06ff4dee0635db82000ab1a2ee5a8f1547eaac8d9bf4710f525'}, {'bytes': 178158016, 'path': '/opt/rocm/llvm/bin/clang++', 'sha256': '4fe3d39c0f2cf06ff4dee0635db82000ab1a2ee5a8f1547eaac8d9bf4710f525'}, {'bytes': 4084464, 'path': '/opt/rocm/llvm/bin/llvm-dis', 'sha256': 'c4ce322ba8c2ea3b9094beb36988b7ef06a60e6b10df0ba48072a11efbb6659b'}, {'bytes': 26816096, 'path': '/opt/rocm/llvm/bin/llvm-objdump', 'sha256': '8d1c2f0df92e192df9283295ec0acaf16e3a22c8ec7d77979b62fa054ab38f62'}, {'bytes': 10092192, 'path': '/opt/rocm/llvm/bin/llvm-readelf', 'sha256': 'e9da690c1e0317ca39934edbe88424ddfeca916feff9f225fe5e5ca9a83c053a'}, {'bytes': 55792, 'path': '/usr/bin/ar', 'sha256': '0c1aceed56dde02eeed19228a4ba712f5e5d571bc7efb84f94960dd191b66656'}, {'bytes': 2459264, 'path': '/usr/bin/c++', 'sha256': 'ec99e5202f3f819997a480cb3cbc95505e07213be0ffe6a51f8900b91a5b716a'}, {'bytes': 2455168, 'path': '/usr/bin/cc', 'sha256': 'c348a945846fa0e76c17c4df61f326b5323b5b527f432abb1f1f5ed787e2e68a'}, {'bytes': 132728, 'path': '/usr/bin/clang++', 'sha256': '955bd814c506adcea90adb82ad5aca6c2271ce60db5519d702e7cd60818b39aa'}, {'bytes': 12020760, 'path': '/usr/bin/cmake', 'sha256': '8a0d109053a767de42872c666bfbf637b4214b69bc91a3f1e5c01ad6904c100e'}, {'bytes': 13161048, 'path': '/usr/bin/ctest', 'sha256': 'd93db925702c7d6c1d6adb9fc77f753ab184edbbd29187ac3c7cf325e9610792'}, {'bytes': 415928, 'path': '/usr/bin/ninja', 'sha256': 'f1c4d25e6f5719c2596c5996c37e838f9d0460b93f4d34baa1a61d90eaee14a2'}, {'bytes': 48560, 'path': '/usr/bin/nm', 'sha256': 'ec0bfb75038561afe044cd9667a303e16a24cba6d15ca4dc331dad3b8d501b9b'}, {'bytes': 169528, 'path': '/usr/bin/objcopy', 'sha256': 'f14a0ba11dac314e7a04a47faf7729c2be10ab91e4bb1337fb5415c5e8303d01'}, {'bytes': 6954536, 'path': '/usr/lib/libcrypto.so', 'sha256': '7cbcdaf70b12a69ef8518188e62a0c2cb46838c01f42c002d09625a4eb07c2e2'}, {'bytes': 1054232, 'path': '/usr/lib/libcurl.so', 'sha256': '32a37411a15ae3a38bac69eb9afb043aa8d4b7a432f97062f26aa0da57289241'}, {'bytes': 4024880, 'path': '/usr/lib/libicui18n.so', 'sha256': '0cf36e645e153271fce2ec1affd463b3535cad4e0c05298a0620aa4b197e6022'}, {'bytes': 2451504, 'path': '/usr/lib/libicuuc.so', 'sha256': '874d8a44bf66f6a8c30c94d5e3f4f2f7fe1c4483ef0bc660a77d86d74bc9fd27'}, {'bytes': 686104, 'path': '/usr/lib/libjpeg.so', 'sha256': 'd6cd94abf2b7a9aa59a0e056c83bbfdf8900fbf7101bfba8ea0ee1ca45958665'}, {'bytes': 92472, 'path': '/usr/lib/libjson-c.so', 'sha256': '9bc832bf8224aea4e161865d4f9ec24de3774eb07e15a984c84336dd8535982e'}, {'bytes': 75648, 'path': '/usr/lib/libllhttp.so', 'sha256': '6bd93e9b4d2edc3b034937705325619cb9c7ea09d6387c396284725fdd93d450'}, {'bytes': 362520, 'path': '/usr/lib/libpng.so', 'sha256': 'c7ba08766ef5799ea23464a0aa377559630f925dffaac8affb83c77620668222'}, {'bytes': 239776, 'path': '/usr/lib/libz.so', 'sha256': '2a252a45a28d93ca2e6a7d2662f6cef5cfa666c9da2f8cfbc90bc521c45a03c5'}, {'bytes': 1439688, 'path': '/usr/lib/libzstd.so', 'sha256': 'c60355be9fecd6434fdf19b824d4fd6758191e19277fd8618f0e255196384e53'}, {'bytes': 25220, 'path': '/usr/lib/python3.14/site-packages/numpy/__init__.py', 'sha256': '09295a80660f17925ae23765ce8cbd7ff7ceae968d5f2f89349f1cb74c0b9e11'}, {'bytes': 8280296, 'path': '/usr/lib/python3.14/site-packages/numpy/_core/_multiarray_umath.cpython-314-x86_64-linux-gnu.so', 'sha256': '8e1e393f6f9d253d030f08374511491219f0c446afade33d9dc92e40a162b341'}, {'path': '/opt/rocm/bin/rocprofv3', 'sha256': 'ecae3de73277b3c095b6c2fc1368e84241ea0a664f187ec3d983a5ea056d2efc'}, {'path': '/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0', 'sha256': '20c1ebbf192ca94a8801d8cc2752021e597983d179fa00f512ab8626045c561a'}], 'label': 'lie-q8-normal-delivery-model256k-20261108-r888', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'local_inputs': {'reference-frontiers.json': 'evidence/q2-ar-prefill-recovery-20261019/r822-q8-compatible-model256k/reference-frontiers.json', 'storage-inspect.py': 'evidence/q2-ar-prefill-recovery-20261019/r785-attention-uniform-keys-normal-model256k/storage-inspect.py', 'tokens.json': 'evidence/q2-ar-prefill-recovery-20261019/r317-original-aa8k/tokens.json', 'fixture-control': 'evidence/q2-ar-prefill-recovery-20261019/r790-mtp-matrix-views-normal-build-r2/lie-mtp-matrix-views-normal-build-20261106-r790/workspace/build/model/synapse-lie-bench-captured', 'fixture-candidate': 'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886/workspace/build/model/synapse-lie-bench-captured', 'expected-cu.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/control-code-images/co31.hsaco', 'expected-hint.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886/workspace/build/images-captured/co31.hsaco', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/review.py', 'walk-review.py': 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/walk-review.py'}, 'measured_frontiers': 512, 'min_disk_free_bytes': 34359738368, 'min_memory_available_kib': 16777216, 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'model_inference': True, 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'model_performance_planned': True, 'normal_cache': {'bytes': 102400491520, 'home': '/home/paperboy', 'inventory_before': {}, 'root': '/home/paperboy/.cache/synapse-lie/encoded-rows-v1', 'xdg_cache_home': ''}, 'normal_default_changed': False, 'normal_selected': 'R886 normal delivery, pending throughput promotion', 'numerical_contract': 'Original38 GPU images exact in both normal builds; only native-CU versus qualified hint module differs. Original weights and arithmetic preserved; no precision conversion.', 'per_command_seconds': 1500, 'performance_assessed': False, 'ports': [], 'preflight_identities': {'fixture-control': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}, 'fixture-candidate': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}}, 'profiler_used': False, 'quality_assessed': False, 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'review_seconds': 600, 'route_qualification': {'label': 'lie-q8-normal-delivery-model-gates-20261108-r887', 'plan_sha256': '04bf6f4ae471bc564d1c08376ac83fa26e4032537bc7000fa39950b387e5e155', 'qualification_sha256': 'd29fa07b0fbdde0955222359a91a4fe19a1224c3633bd8b7310bec0ef3c0161c', 'strong_sha256': 'e8b18703f7b65fc8fdd3e7ff93b1856f2b8cdcd9e64918d9b44870d22561af55', 'release_sha256': '539737f5010459eaa31a983c8f9b584aa140799140bd051c9dcca5fb8afaf413', 'actual_hint_calls': 192, 'actual_MTP_hint_calls': 0}, 'runtime_min_memory_available_kib': 8388608, 'same_binary': False, 'schema': 'synapse-lie.q8-normal-delivery-model256k.v1', 'source_commit': '34c52b6f4f05c19ba88664dc00971076fa0f818a', 'source_sha256': {'evidence/q2-ar-prefill-recovery-20261019/r785-attention-uniform-keys-normal-model256k/storage-inspect.py': 'fc97010a04f0e8f2b976c649c38d5037fcd9dc1c67839accdf8722eee59c4c5d', 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/core-case.py': 'df795c309e61bbb7ca7db18d507e9db39c50f6f68a4e03a5975b0eb6232bcc16', 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/review.py': 'f35d88e1b510a9279e60f2019ca5453ca20fe0f13e5578f2e13c5e0d291fca64', 'evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/walk-review.py': 'b4b678fe5f17a3a9a80e5da789ad3d6d144d7d0f3ece7b4b565a0766284fd05b'}, 'staged_sha256': {'reference-frontiers.json': 'caeacce9d485ba9b691abadf6d0b05a8e4704fbe705bf4a5f74db25183351af3', 'storage-inspect.py': 'fc97010a04f0e8f2b976c649c38d5037fcd9dc1c67839accdf8722eee59c4c5d', 'tokens.json': 'c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e', 'fixture-control': '5198bcc559688e551ecd238d4b977e45975a694cfdb9909551d4cc118be70f4a', 'fixture-candidate': 'bf61df0713739f29fde8b1fcae040ff50d69755370bd7153d1ea7021a5e547a6', 'expected-cu.hsaco': 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c', 'expected-hint.hsaco': 'b6a92336ff5b537d3b466f81e13761ffa1ae273b330e613466ef4f4d48cb6e50', 'core-case.py': 'df795c309e61bbb7ca7db18d507e9db39c50f6f68a4e03a5975b0eb6232bcc16', 'review.py': 'f35d88e1b510a9279e60f2019ca5453ca20fe0f13e5578f2e13c5e0d291fca64', 'walk-review.py': 'b4b678fe5f17a3a9a80e5da789ad3d6d144d7d0f3ece7b4b565a0766284fd05b'}, 'staged_sizes': {'reference-frontiers.json': 220184, 'storage-inspect.py': 2201, 'tokens.json': 1294594, 'fixture-control': 56605064, 'fixture-candidate': 56611416, 'expected-cu.hsaco': 56896, 'expected-hint.hsaco': 57344, 'core-case.py': 4194, 'review.py': 8560, 'walk-review.py': 11623}, 'warmup_frontiers': 256, 'whole_seconds': 12000, 'same_frontend_objects': True}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):raise RuntimeError("frozen model-profile scope differs")
    if not method_only and(p.get("predecessor_pending")or p.get("method_only_draft")is not False):raise RuntimeError("draft cannot admit")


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
        for preflight_index,name in enumerate(p['fixture_names']):
            check = subprocess.run([str(root / name), '--suite','core','--build-info'], env=masked,
                                   capture_output=True, timeout=20)
            (root / (name + f'-{preflight_index}-preflight.log')).write_bytes(check.stdout + check.stderr)
            preflights[str(preflight_index)+'-'+name] = check.returncode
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
