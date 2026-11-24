# SPDX-License-Identifier: MIT
"""One bounded current-model route diagnostic; owned lifecycle retained."""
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
    if set(expected) != {'expected-candidate.hsaco', 'route-review.py', 'storage-inspect.py', 'review.py', 'expected-parent.hsaco', 'fixture-bench', 'fixture-route-replay', 'binding.json', 'tokens.json', 'core-case.py'}:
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
    expected={'fixture-bench': {'event': 'identity', 'schema': 'synapse-lie.bench.v1', 'program': 'synapse-lie-bench', 'build_id': 'unrecorded', 'engine': 'gufo-embedded-f783fedb', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ownership': 'delegated', 'dense_sampling': 'lie-c17-dense', 'synthetic': False, 'suite': 'corpus-walk', 'mode': 'ar', 'pp_target': 2048, 'output_limit': 128, 'repetitions': 1, 'warmups': 1, 'measurement_contract': 'corpus-walk-v2', 'eos_policy': 'ignore', 'scope': 'simplified direct executor; physical-prefix reuse, not HTTP conversation/cache restore or independent kernels', 'prefill_chunk': 2048, 'prefill_capacity': 2048, 'timing_clock': 'CLOCK_MONOTONIC', 'wall_clock_scope': 'CLOCK_REALTIME for telemetry correlation only; durations use monotonic phase bounds', 'unsupported': 'cold-file loading, allocation-exact HIP peak, MTP quality/FP64 oracle', 'execution': 'LIE-reactive-ready-batch'}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'MTP_optimization_paused': True, 'allow_prior_mutation': False, 'authorization': 'Standing user authorization for all necessary .157 tests and CPU100C. Five-FD/GLM-off waivers remain leases=[]/owner-waived-five-fds; no waived-lock claim. Fresh boot/registry/KFD/model/storage/CPU gates, bounded owned groups, collection/hash/independent review/replay/strong closure/release/external retirement remain mandatory. No remote build/install/tuning/foreign cleanup/model mutation or future grant.', 'backing': None, 'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'build_receipt_sha256': '340e90517a257579f2118c425c65d9bece52f33ce3df2d97a1fbcb109e0ad1c4', 'case_seconds': {'route-capture': 900}, 'cases': ['route-capture'], 'chunk': 2048, 'context': 262273, 'cpu_limit_mc': 100000, 'execute_case_indices': [0], 'expected_event_counts': {'complete': 1, 'core_ready': 1, 'identity': 1, 'input': 1, 'job': 1, 'kernel_dispatch': 1, 'sample': 1, 'walk_point': 1}, 'expected_identity': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'off', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'off', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'checkpoint_timing': 'capture and restore/replay excluded from new-suffix PP and TG; retained in job total and separate counters', 'cohort_kind': 'independent-users', 'context_capacity': 262273, 'ctx_max': 2048, 'ctx_start': 2048, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'ignore', 'event': 'identity', 'execution': 'shared-reactive-core', 'frontier_count': 1, 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'input_kind': 'physical-tokens', 'live_session_cache': False, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'measurement_contract': 'core-corpus-walk-v2', 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 1, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefill_measurement': 'new physical tokens after temporary core checkpoint restore or untimed prefix replay', 'prefix_cache_bytes': 0, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reactive_probe': False, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 1, 'rope_scaling': 'yarn2', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'step_incr': 2048, 'suite': 'corpus-walk-core', 'synthetic': False, 'temporary_checkpoint_max_payload_bytes': 18446744073709551615, 'temporary_checkpoint_policy': 'snapshot-auto', 'users': 1, 'vision_model': '', 'warmups': 0}, 'expected_reader_owned_bytes': 5703936, 'expected_route_events': 48, 'expected_source_storage': {'cache_inventory': {}, 'passed': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'persistent_copy_created': False, 'source_bytes': 102400491520, 'source_offset': 44806635520, 'source_stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}, 'unencoded_coverage_bytes': 102400491520}, 'fixed_environment': {'LIE_QWEN_AR_Q8_REGISTER_ROWS': '0', 'LIE_QWEN_AR_Q8_ROW_WAVES': '0', 'LIE_QWEN_AR_Q8_SHARED_INPUT': '0', 'LIE_QWEN_MTP_EXACT_DOWN': '1', 'LIE_QWEN_MTP_GROUPED_GATE': '1', 'LIE_QWEN_MTP_HC_DOWN8': '1', 'LIE_QWEN_MTP_HC_PAIR': '1', 'LIE_QWEN_MTP_ROUTER_ROWS': '1', 'LIE_QWEN_MTP_SHARED_ROWS': '1', 'LIE_QWEN_MTP_TOPK_ROWS': '1', 'LIE_QWEN_PLE_CACHE64K': '0', 'LIE_QWEN_PREFILL_OUTPUT_TILE128': '0', 'LIE_QWEN_PREFILL_Q2_STAGE4': '0', 'LIE_QWEN_PREFILL_SSM_SCHEDULE': '0', 'LIE_QWEN_PREFILL_SSM_TILE128': '0'}, 'fresh_process_warmups': 0, 'future_grant': False, 'hip_fatbin_sha256': '36ff024cf22693392c05bd5e467184e74e34eb173208f55f1595df4e1f68ed22', 'input_prefix_provenance': {'GPU_used': False, 'every_previous_128K_prefix_identical': True, 'full_array_and_TG_fit_capacity': True, 'sha256': 'c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e', 'source': 'evidence/q2-ar-prefill-recovery-20261019/r267-prefill-boundary-model256k/lie-q2-prefill-boundary-model256k-20261023-r267/tokens.json', 'token_count': 262144}, 'installed_files': [], 'label': 'lie-current-iq2-route-capture-20261031-r670', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'local_inputs': {'fixture-bench': 'build/current-route-capture-r669/synapse-lie-bench-route-captured', 'fixture-route-replay': 'build/current-route-capture-r669/route_capture_replay_normal', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r667-q8-paired-transport-preparation/selected-normal-images/co09.hsaco', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r667-q8-paired-transport-preparation/selected-normal-images/co09.hsaco', 'binding.json': 'evidence/q2-ar-prefill-recovery-20261019/r670-current-iq2-route-capture/build-result.json', 'tokens.json': 'evidence/q2-ar-prefill-recovery-20261019/r317-original-aa8k/tokens.json', 'route-review.py': 'tools/qualification/review-qwen-route-capture.py', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r670-current-iq2-route-capture/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r670-current-iq2-route-capture/review.py', 'storage-inspect.py': 'evidence/q2-ar-prefill-recovery-20261019/r670-current-iq2-route-capture/storage-inspect.py'}, 'min_memory_available_kib': 16777216, 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'new_model_processes': 1, 'no_cache_eviction': True, 'no_foreign_cleanup': True, 'no_install': True, 'no_model_hash': True, 'no_model_mutation': True, 'no_remote_build': True, 'no_tuning': True, 'normal_cache': {'bytes': 102400491520, 'home': '/home/paperboy', 'inventory_before': {}, 'root': '/home/paperboy/.cache/synapse-lie/encoded-rows-v1', 'xdg_cache_home': ''}, 'normal_default_changed': False, 'observer_optional_after_admission': True, 'ordinary_IQ2_wide_automatic_both': True, 'output_witness': [[11]], 'per_command_seconds': 900, 'performance_assessed': False, 'ports': [], 'profiled': False, 'quality_assessed': False, 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'reuse_previous_measurements': False, 'runtime_min_memory_available_kib': 8388608, 'schema': 'synapse-lie.current-iq2-route-capture.v1', 'source_has_frozen_uncommitted_qualification_updates': True, 'staged_sha256': {'fixture-bench': 'f99b4536efad595047b2bde0801c44e4bd4d2fc84df1c50aec9f87504ea31ecd', 'fixture-route-replay': '169375c02d3fcbe9d621c295c35e46ec43a51ccfd566f4ba853312f51a5608ef', 'expected-parent.hsaco': '74b7f4c606cf4be3344e69f70a4e4c73d193cd1b304a1a6e54379e65de27a641', 'expected-candidate.hsaco': '74b7f4c606cf4be3344e69f70a4e4c73d193cd1b304a1a6e54379e65de27a641', 'binding.json': '340e90517a257579f2118c425c65d9bece52f33ce3df2d97a1fbcb109e0ad1c4', 'tokens.json': 'c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e', 'route-review.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'core-case.py': 'eb1a92adb4c68d69e81b9ef76ea1b333d5af8f0482d7d6bd6beafaa57c9c0892', 'review.py': '9b3622a787350f6f2505f48879f0810a637c74f873a6af7ee33c4ee66dbf3335', 'storage-inspect.py': 'fc97010a04f0e8f2b976c649c38d5037fcd9dc1c67839accdf8722eee59c4c5d'}, 'tg': 1, 'walk_ctx_max': 2048, 'walk_step': 2048, 'whole_seconds': 2400, 'min_disk_free_bytes': 12884901888, 'staged_sizes': {'fixture-bench': 56146336, 'fixture-route-replay': 20792, 'expected-parent.hsaco': 131304, 'expected-candidate.hsaco': 131304, 'binding.json': 29071, 'tokens.json': 1294594, 'route-review.py': 4039, 'core-case.py': 3421, 'review.py': 5933, 'storage-inspect.py': 2201}, 'fixture_names': ['fixture-bench'], 'preflight_identities': {'fixture-bench': {'event': 'identity', 'schema': 'synapse-lie.bench.v1', 'program': 'synapse-lie-bench', 'build_id': 'unrecorded', 'engine': 'gufo-embedded-f783fedb', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ownership': 'delegated', 'dense_sampling': 'lie-c17-dense', 'synthetic': False, 'suite': 'corpus-walk', 'mode': 'ar', 'pp_target': 2048, 'output_limit': 128, 'repetitions': 1, 'warmups': 1, 'measurement_contract': 'corpus-walk-v2', 'eos_policy': 'ignore', 'scope': 'simplified direct executor; physical-prefix reuse, not HTTP conversation/cache restore or independent kernels', 'prefill_chunk': 2048, 'prefill_capacity': 2048, 'timing_clock': 'CLOCK_MONOTONIC', 'wall_clock_scope': 'CLOCK_REALTIME for telemetry correlation only; durations use monotonic phase bounds', 'unsupported': 'cold-file loading, allocation-exact HIP peak, MTP quality/FP64 oracle', 'execution': 'LIE-reactive-ready-batch'}}, 'CPU_review_requires': ['numpy'], 'model_inference': True, 'prior_CPU_static_preparation_sha256': '340e90517a257579f2118c425c65d9bece52f33ce3df2d97a1fbcb109e0ad1c4', 'source_sha256': {'include/lie/qwen_route.h': '6a058eb2d1add49dc3a5c38bf9e45a38ac099d13650a1750db54effa8a7bce68', 'src/models/qwen_route.c': '2e26aa9637fdc3e4a19b9c852ec071c2d460c1013e62849b4879414919f29dca', 'tools/qualification/iq2_route_capture/CMakeLists.txt': '3856652488962eeb9ee822ac5106ec10153b035400669ba6de39f3c894ed9536', 'tools/qualification/qwen-route-capture.h': '5830d842c792015fe08dfdcaf8e889d8f26bb7ba2ac352d15a0aadb55c800f83', 'tools/qualification/qwen-route-capture.c': '5084caeea6a2a12061b7130fb47165632fa2a6ebdfe918e6eb55c63ab108ed79', 'tools/qualification/qwen-route-capture-wrap.c': '6a1036d559d8393173a175e3e67b683f8fc95ca034da8a0a8b0188bbbd03a592', 'tools/qualification/qwen-route-replay.c': 'f22f640653574fdf05fde3fc0baf7a88b77ca06941a50658220102779751daaf', 'tools/qualification/test-qwen-route-capture.c': '75ad5e1a75251957f453425d197c9e66757c34380bd3c49ca3f9a7c5e86f2a6e', 'tools/qualification/review-qwen-route-capture.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'tools/qualification/test-qwen-route-capture.py': '63771c943736a6ce49b2379be28a3e024f8c3ab9c7dc4816d8570d019be20db9', 'tools/qualification/test-qwen-route-wrap.c': '3571c75c91a141ed0bd2eafe0623f1143c775fed380934c845dcf3d905596fe6'}, 'operator_performance_planned': False, 'production_default_changed': False, 'hypothesis': 'Capture all48actual current normal R654 PP2048 host route counts/state/maps at existing counts_ready boundary;Python independent encoder and original C17 replay must agree exactly. Current routing need not equal historical R347. Serialization invalidates throughput;no numerical change or activation/weight capture.'}
    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):
        raise RuntimeError('frozen current-model route scope differs')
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
