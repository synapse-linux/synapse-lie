# SPDX-License-Identifier: MIT
"""Frozen original Q2 model comparison with latest owned retirement; no future grant."""
import datetime
import fcntl
import struct
import shutil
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
    if set(expected) != {'review.py', 'reference-frontiers.json', 'qwen-candidate', 'profile-review.py', 'binding.json', 'expected-candidate.hsaco', 'created-storage.json', 'core-case.py', 'walk-review.py', 'qwen-control', 'window_progress.py', 'storage-inspect.py', 'expected-parent.hsaco', 'tokens.json'}:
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
            destination.chmod(0o500 if name.endswith('.py') or name.startswith('qwen-') else 0o400)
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
        for name in ('gpu_busy_percent','mem_busy_percent','pp_dpm_sclk','pp_dpm_mclk','mem_info_vram_used','mem_info_gtt_used','mem_info_vis_vram_used'):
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


def identity(s):
    return dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,
                mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def inventory(base):
    root=Path(base)
    return {str(p.relative_to(root)):identity(p.stat(follow_symlinks=False))
            for p in sorted(root.rglob('*')) if p.is_file()}


def inspect(p):
    path=p['model_path'];start=44806635520;length=102400491520;end=start+length
    fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:
        source=identity(os.fstat(fd))
        assert source==p['model_assets']['qwen']['stat']
        pos=start;covered=0
        while pos<end:
            buf=bytearray(32+64*56)
            struct.pack_into('<QQIIII',buf,0,pos,end-pos,0,0,64,0)
            fcntl.ioctl(fd,0xC020660B,buf,True)
            n=struct.unpack_from('<I',buf,20)[0];assert 0<n<=64
            previous=pos
            for i in range(n):
                logical,physical,size=struct.unpack_from('<QQQ',buf,32+i*56)
                flags=struct.unpack_from('<I',buf,32+i*56+40)[0]
                assert size and physical and logical<=pos and logical+size>pos
                assert not flags&~(1|0x1000|0x2000)
                covered+=max(0,min(end,logical+size)-max(start,logical))
                pos=min(end,logical+size)
            assert pos>previous
        assert covered==length and identity(os.fstat(fd))==source
    finally:
        os.close(fd)
    cache=inventory(p['normal_cache']['root'])
    assert cache==p['normal_cache']['inventory_before'], 'new/changed persistent copy'
    return dict(passed=True,path=path,source_stat=source,source_offset=start,
                source_bytes=length,unencoded_coverage_bytes=covered,
                persistent_copy_created=False,cache_inventory=cache)


def expected_specs():
 return [{'name': 'profile-baseline-8192', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'profile-resident-native-8192', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'profile-resident-panel-8192', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'baseline-warmup', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'resident-native-warmup', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'resident-panel-warmup', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'baseline-e0-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e0-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e0-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e0-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e0-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e0-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e1-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e1-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e1-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e1-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e1-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e1-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e2-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e2-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e2-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e2-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e2-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e2-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}]






def validate_preflight(info,p,name):
    if name not in ('qwen-control','qwen-candidate')or info!=p['expected_build_info'][name]:
        raise RuntimeError('masked model identity differs')


def validate_scope(p,root,method_only=False):
    def equal(a,b):
        if type(a)is not type(b):return False
        if isinstance(a,dict):return set(a)==set(b)and all(equal(a[k],b[k])for k in a)
        if isinstance(a,list):return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
        return a==b
    fixed = {'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'normal_cache': {'bytes': 102400491520, 'home': '/home/paperboy', 'inventory_before': {}, 'root': '/home/paperboy/.cache/synapse-lie/encoded-rows-v1', 'xdg_cache_home': ''}, 'expected_source_storage': {'cache_inventory': {}, 'passed': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'persistent_copy_created': False, 'source_bytes': 102400491520, 'source_offset': 44806635520, 'source_stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}, 'unencoded_coverage_bytes': 102400491520}, 'fixed_environment': {'LIE_QWEN_AR_Q8_REGISTER_ROWS': '0', 'LIE_QWEN_AR_Q8_ROW_WAVES': '0', 'LIE_QWEN_AR_Q8_SHARED_INPUT': '0', 'LIE_QWEN_MTP_EXACT_DOWN': '1', 'LIE_QWEN_MTP_GROUPED_GATE': '1', 'LIE_QWEN_MTP_HC_DOWN8': '1', 'LIE_QWEN_MTP_HC_PAIR': '1', 'LIE_QWEN_MTP_ROUTER_ROWS': '1', 'LIE_QWEN_MTP_SHARED_ROWS': '1', 'LIE_QWEN_MTP_TOPK_ROWS': '1', 'LIE_QWEN_PLE_CACHE64K': '0', 'LIE_QWEN_PREFILL_OUTPUT_TILE128': '0', 'LIE_QWEN_PREFILL_Q2_STAGE4': '0', 'LIE_QWEN_PREFILL_SSM_SCHEDULE': '0', 'LIE_QWEN_PREFILL_SSM_TILE128': '0'}, 'expected_identity': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'off', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'off', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'checkpoint_timing': 'capture and restore/replay excluded from new-suffix PP and TG; retained in job total and separate counters', 'cohort_kind': 'independent-users', 'context_capacity': 262273, 'ctx_max': 8192, 'ctx_start': 2048, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'ignore', 'event': 'identity', 'execution': 'shared-reactive-core', 'frontier_count': 4, 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'input_kind': 'physical-tokens', 'live_session_cache': False, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'measurement_contract': 'core-corpus-walk-v2', 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefill_measurement': 'new physical tokens after temporary core checkpoint restore or untimed prefix replay', 'prefix_cache_bytes': 0, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reactive_probe': False, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 1, 'rope_scaling': 'yarn2', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'step_incr': 2048, 'suite': 'corpus-walk-core', 'synthetic': False, 'temporary_checkpoint_max_payload_bytes': 18446744073709551615, 'temporary_checkpoint_policy': 'snapshot-auto', 'users': 1, 'vision_model': '', 'warmups': 0}, 'expected_event_counts': {'complete': 1, 'core_ready': 1, 'identity': 1, 'input': 4, 'job': 4, 'kernel_dispatch': 1, 'sample': 4, 'walk_point': 4}, 'profiler_path': '/opt/rocm/bin/rocprofv3', 'profiler_sha256': 'ecae3de73277b3c095b6c2fc1368e84241ea0a664f187ec3d983a5ea056d2efc', 'installed_files': [{'path': '/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0', 'sha256': '20c1ebbf192ca94a8801d8cc2752021e597983d179fa00f512ab8626045c561a'}], 'ports': [], 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'cpu_limit_mc': 100000, 'runtime_min_memory_available_kib': 16777216, 'min_disk_free_bytes': 17179869184, 'graph_symbols': {'candidate': '_ZN3lie8qwen_hip6routed25RoutedQ2WeightPanelKernelILNS1_10WeightTypeE10ELi128ELi48ELi2ELb0ELb0ELb1ELb0ELb0ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'pack': '_ZN12_GLOBAL__N_123Q2WeightPanelPackKernelEPKjPj', 'parent': '_ZN3lie8qwen_hip6routed25RoutedQ2HalfStorageKernelILNS1_10WeightTypeE10ELi128ELi48ELi2ELb0ELb0ELb1ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_'}, 'kernel_names': {'candidate': 'void lie::qwen_hip::routed::RoutedQ2WeightPanelKernel<(lie::qwen_hip::routed::WeightType)10, 128, 48, 2, false, false, true, false, false, false, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)', 'pack': '(anonymous namespace)::Q2WeightPanelPackKernel(unsigned int const*, unsigned int*)', 'parent': 'void lie::qwen_hip::routed::RoutedQ2HalfStorageKernel<(lie::qwen_hip::routed::WeightType)10, 128, 48, 2, false, false, true, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)10)==((lie::qwen_hip::routed::WeightType)10))&&(!(true)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'mirror_bytes': 15854469120, 'slots': 48, 'expected_image': {'candidate': {'bytes': 111168, 'sha256': 'f903e46bbdcc5cd8535c22a88757100cb164e462850250eb056f45fe24921f44'}, 'parent': {'bytes': 2173616, 'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'}}, 'selector': 'LIE_DIAG_Q2_WEIGHT_PANEL', 'normal_selected': 'R509/R520', 'no_remote_build': True, 'no_install': True, 'no_tuning': True, 'no_foreign_cleanup': True, 'no_model_hash': True, 'no_model_mutation': True, 'schema': 'synapse-lie.q2-panel-residency8k.v1', 'label': 'lie-q2-panel-residency8k-20261029-r557', 'case_specs': [{'name': 'profile-baseline-8192', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'profile-resident-native-8192', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'profile-resident-panel-8192', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': True, 'start': 8192, 'maximum': 8192, 'tg': 1, 'warmup': False, 'measured': False}, {'name': 'baseline-warmup', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'resident-native-warmup', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'resident-panel-warmup', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': True, 'measured': False}, {'name': 'baseline-e0-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e0-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e0-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e0-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e0-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e0-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e1-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e1-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e1-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e1-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e1-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e1-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e2-a', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e2-a', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e2-a', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-panel-e2-b', 'mode': 'resident-panel', 'resident': True, 'candidate': True, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'resident-native-e2-b', 'mode': 'resident-native', 'resident': True, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}, {'name': 'baseline-e2-b', 'mode': 'baseline', 'resident': False, 'candidate': False, 'binary': 'qwen-candidate', 'profiled': False, 'start': 2048, 'maximum': 8192, 'tg': 128, 'warmup': False, 'measured': True}], 'cases': ['profile-baseline-8192', 'profile-resident-native-8192', 'profile-resident-panel-8192', 'baseline-warmup', 'resident-native-warmup', 'resident-panel-warmup', 'baseline-e0-a', 'resident-native-e0-a', 'resident-panel-e0-a', 'resident-panel-e0-b', 'resident-native-e0-b', 'baseline-e0-b', 'resident-panel-e1-a', 'resident-native-e1-a', 'baseline-e1-a', 'baseline-e1-b', 'resident-native-e1-b', 'resident-panel-e1-b', 'baseline-e2-a', 'resident-native-e2-a', 'resident-panel-e2-a', 'resident-panel-e2-b', 'resident-native-e2-b', 'baseline-e2-b'], 'execute_case_indices': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23], 'case_seconds': {'profile-baseline-8192': 450, 'profile-resident-native-8192': 450, 'profile-resident-panel-8192': 450, 'baseline-warmup': 450, 'resident-native-warmup': 450, 'resident-panel-warmup': 450, 'baseline-e0-a': 450, 'resident-native-e0-a': 450, 'resident-panel-e0-a': 450, 'resident-panel-e0-b': 450, 'resident-native-e0-b': 450, 'baseline-e0-b': 450, 'resident-panel-e1-a': 450, 'resident-native-e1-a': 450, 'baseline-e1-a': 450, 'baseline-e1-b': 450, 'resident-native-e1-b': 450, 'resident-panel-e1-b': 450, 'baseline-e2-a': 450, 'resident-native-e2-a': 450, 'resident-panel-e2-a': 450, 'resident-panel-e2-b': 450, 'resident-native-e2-b': 450, 'baseline-e2-b': 450}, 'per_command_seconds': 450, 'whole_seconds': 2400, 'context': 262273, 'chunk': 2048, 'tg': 128, 'depths': [2048, 4096, 6144, 8192], 'profile_depths': [8192], 'new_model_processes': 24, 'fresh_process_warmups': 3, 'profile_tg': 1, 'same_binary': True, 'same_executable_path': True, 'normal_default_changed': False, 'candidate_is_normal_default': False, 'MTP_optimization_paused': True, 'future_grant': False, 'mode_environment': {'baseline': '0', 'resident-native': 'prepared-native', 'resident-panel': '1'}, 'loaded_image_sources_by_mode': {'baseline': {'parent': 'parent', 'candidate': 'parent'}, 'resident-native': {'parent': 'parent', 'candidate': 'candidate'}, 'resident-panel': {'parent': 'parent', 'candidate': 'candidate'}}, 'min_memory_available_kib': 67108864, 'expected_build_info': {'qwen-control': {'event': 'identity', 'schema': 'synapse-lie.core-bench.v1', 'suite': 'core', 'execution': 'shared-reactive-core', 'cohort_kind': 'independent-users', 'mode': 'ar', 'vision_model': '', 'mtp_model': '', 'mtp_draft_tokens_requested': 0, 'provider': 'gufo-embedded-f783fedb', 'build_id': 'unrecorded', 'ownership': 'delegated', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'dense_sampling': 'lie-c17-dense', 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'reasoning_mode': 'on', 'reasoning_effort': 5, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'eos_policy': 'stop', 'generation': {'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0, 'frequency_penalty': 0.0, 'presence_penalty': 0.0, 'repeat_penalty': 1.0, 'repeat_last_n': 64, 'dry_multiplier': 0.0, 'dry_base': 1.75, 'dry_allowed_length': 2, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'seed': -1}, 'steering': {'requested': False, 'ffn': 0.0, 'attention': 0.0, 'vector_budget_bytes': 16777216, 'schedule': []}, 'synthetic': False, 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'cache_policy': 'ram', 'cache_budget_mode': 'auto', 'prefix_cache_bytes': None, 'live_session_cache': True, 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'checkpoint_compression': True, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'state_format': 'ds4-kvc-payload', 'checkpoint_policy': 'ds4', 'cache_min_tokens': 512, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_trim_tokens': 32, 'cache_align_tokens': 2048, 'cache_text_prefix': True, 'cache_capture_finish': True, 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'context_capacity': 4096, 'prefill_chunk': 2048, 'prefill_capacity': 2048, 'users': 1, 'rope_scaling': 'native', 'output_limit': 128, 'warmups': 0, 'repetitions': 3, 'progress_interval_ms': 0, 'diagnostics_enabled': False}, 'qwen-candidate': {'event': 'identity', 'schema': 'synapse-lie.core-bench.v1', 'suite': 'core', 'execution': 'shared-reactive-core', 'cohort_kind': 'independent-users', 'mode': 'ar', 'vision_model': '', 'mtp_model': '', 'mtp_draft_tokens_requested': 0, 'provider': 'gufo-embedded-f783fedb', 'build_id': 'unrecorded', 'ownership': 'delegated', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'dense_sampling': 'lie-c17-dense', 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'reasoning_mode': 'on', 'reasoning_effort': 5, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'eos_policy': 'stop', 'generation': {'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0, 'frequency_penalty': 0.0, 'presence_penalty': 0.0, 'repeat_penalty': 1.0, 'repeat_last_n': 64, 'dry_multiplier': 0.0, 'dry_base': 1.75, 'dry_allowed_length': 2, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'seed': -1}, 'steering': {'requested': False, 'ffn': 0.0, 'attention': 0.0, 'vector_budget_bytes': 16777216, 'schedule': []}, 'synthetic': False, 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'cache_policy': 'ram', 'cache_budget_mode': 'auto', 'prefix_cache_bytes': None, 'live_session_cache': True, 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'checkpoint_compression': True, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'state_format': 'ds4-kvc-payload', 'checkpoint_policy': 'ds4', 'cache_min_tokens': 512, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_trim_tokens': 32, 'cache_align_tokens': 2048, 'cache_text_prefix': True, 'cache_capture_finish': True, 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'context_capacity': 4096, 'prefill_chunk': 2048, 'prefill_capacity': 2048, 'users': 1, 'rope_scaling': 'native', 'output_limit': 128, 'warmups': 0, 'repetitions': 3, 'progress_interval_ms': 0, 'diagnostics_enabled': False}}, 'control_binary_sha256': '63b43b5f7e48b5a2fd126165e1cb173e685189d1c9f8d88f6d8d86142d36cf1b', 'candidate_binary_sha256': '63b43b5f7e48b5a2fd126165e1cb173e685189d1c9f8d88f6d8d86142d36cf1b', 'build_receipt_sha256': '9b52b6dab53d1ed6674b5cff24ba0d06f523728c150215abc79cddc1a16d9c43', 'hip_fatbin_sha256': 'eafd6101b2ea1edc3c5c3e0b5e860a3d251ff8f0092ebc0f2afc014383155247', 'hypothesis': 'One residency-control axis:compare baseline original down,prepared-native with identical48packs/mirror/budget/loan,and prepared-panel consumer. Separate model mirror footprint from numerical consumer choice before further full-curve decisions.', 'isolation': 'Same R556 executable/path,physical corpus,262273capacity,AR/chunk2048/TG128/cache0. Three separate8K/TG1 diagnostic traces,three full-process warmups and eighteen unprofiled2K/4K/6K/8K walks in three balanced palindromic cycles ABCCBA/CBAABC/ABCCBA. This diagnostic does not requalify the full256K curve.', 'source_policy': 'Original GGUF read-only; no re-quantization, model payload hashing, remote build, install, tuning, foreign cleanup or MTP resumption.', 'memory_measurement': 'Resident model diagnostic and full-context reservation plus sampled host available/device usage. Sampling is not exact device high-water accounting.', 'authorization': 'Standing user authorization for .157 optimization tests; five original-FD and repetitive peer gates waived; fresh registry/boot/KFD/model-stat/RAM/storage/thermal checks and own strong closure remain mandatory.', 'performance_assessed': True, 'quality_assessed': False, 'reference_prefix_projection': {'source_sha256': '1f454350b690cb6d0a41730c498fc95856049932b889356ff59bbc747330a216', 'points': 4, 'source_scope': 'Same capacity/source qualified in full R555;exact first4golden vectors retained'}}
    for key,value in fixed.items():
        if not equal(p.get(key),value):raise RuntimeError('frozen scope differs: '+key)
    if root.exists():raise RuntimeError('scope already exists')
    if p.get('method_only_draft')is not method_only:raise RuntimeError('draft cannot admit')
    names={'review.py', 'reference-frontiers.json', 'qwen-candidate', 'profile-review.py', 'binding.json', 'expected-candidate.hsaco', 'created-storage.json', 'core-case.py', 'walk-review.py', 'qwen-control', 'window_progress.py', 'storage-inspect.py', 'expected-parent.hsaco', 'tokens.json'}
    for key in ('local_inputs','staged_sha256','staged_sizes'):
        if set(p[key])!=names:raise RuntimeError('stage inventory differs')
    for name in names:
        d=p['staged_sha256'][name]
        if type(d)is not str or len(d)!=64 or any(c not in '0123456789abcdef'for c in d):raise RuntimeError('bad stage hash')
        if type(p['staged_sizes'][name])is not int or p['staged_sizes'][name]<=0:raise RuntimeError('bad stage size')
    for name,key in [('qwen-control','control_binary_sha256'),('qwen-candidate','candidate_binary_sha256')]:
        if p['staged_sha256'][name]!=p[key]:raise RuntimeError('model binding differs')
    for role in ['parent','candidate']:
        n='expected-'+role+'.hsaco'
        if p['staged_sha256'][n]!=p['expected_image'][role]['sha256']or p['staged_sizes'][n]!=p['expected_image'][role]['bytes']:raise RuntimeError('image binding differs')




def main():
    plan_bytes, p = receive_plan()
    signal.signal(signal.SIGHUP, abort_signal)
    signal.signal(signal.SIGTERM, abort_signal)
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label']
    validate_scope(p, root)
    if sha_file(p['profiler_path'])!=p['profiler_sha256']:
        raise RuntimeError('installed profiler changed')
    for item in p['installed_files']:
        if sha_file(item['path']) != item['sha256']:
            raise RuntimeError('installed ROCtx library changed')
    if inspect(p)!=p['expected_source_storage']:raise RuntimeError('storage metadata changed')
    if shutil.disk_usage(root.parent).free<p['min_disk_free_bytes']:raise RuntimeError('storage below floor')
    before = precheck(p)
    for port in p['ports']:
        import socket
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    owned = []
    admitted = False
    progress = None
    result = {'plan_sha256': sys.argv[1], 'label': p['label'], 'commands': [],
              'future_grant': False, 'passed': False}
    try:
        precheck(p, before)
        root.mkdir(mode=0o700)
        (root / 'plan.json').write_bytes(plan_bytes)
        stage_bundle(root, p)
        sys.path.insert(0, str(root))
        from window_progress import WindowProgress
        progress = WindowProgress(root)
        masked = os.environ.copy()
        masked.update(HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
        masked.update(p['fixed_environment'])
        for key in list(masked):
            if key.startswith('LIE_DIAG_'):masked.pop(key)
        preflights = {}
        for name in ('qwen-control','qwen-candidate'):
            check = subprocess.run([str(root / name), '--suite', 'core', '--build-info'], env=masked,
                                   capture_output=True, timeout=20)
            (root / (name + '-preflight.log')).write_bytes(check.stdout + check.stderr)
            preflights[name] = check.returncode
            if check.returncode==0:validate_preflight(json.loads(check.stdout),p,name)
            if check.returncode or kfd():
                raise RuntimeError('masked preflight failed: ' + name)
        precheck(p, before)
        save(root / 'admission.json', {'plan_sha256': sys.argv[1], 'at': now(),
             'supervisor_pid': os.getpid(), 'supervisor_start_ticks': proc_start(os.getpid()),
             'lease_policy': p['lease_policy'], 'preflight_exits': preflights})
        event(p, 'window_admit', root / 'admission.json')
        admitted = True
        progress.emit({'event':'admitted','label':p['label'],'plan_sha256':sys.argv[1]})
        deadline = time.monotonic() + p['whole_seconds']
        for index in p['execute_case_indices']:
            case = p['cases'][index]
            tail = json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
            if kfd() or tail['label'] != p['label'] or tail['event'] != 'window_admit':
                raise RuntimeError('window ownership changed')
            remaining = min(p['case_seconds'][case], int(deadline-time.monotonic()))
            if remaining < 1:
                raise TimeoutError('whole window deadline')
            argv = [sys.executable, '-B', str(root / 'core-case.py'), str(root), str(index)]
            code = run_command(argv, root / (f'case-{index}-{case}.log'), remaining, p, owned)
            result['commands'].append({'case': case, 'index': index, 'actual_exit_code': code})
            progress.emit({'event':'case_complete','case':case,'index':index,'actual_exit_code':code})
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
            if progress is not None:
                try:
                    progress.emit({'event':'window_complete','passed':result['passed'],
                                   'admitted':admitted,'error':result.get('error')})
                except BaseException as exc:
                    result['passed'] = False
                    result['progress_journal_error'] = repr(exc)
                result['observer_error'] = progress.observer_error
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
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
