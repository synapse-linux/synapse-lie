# SPDX-License-Identifier: MIT
"""Bounded producer-stage IQ2 operand qualification; no model inference."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import resource
import shutil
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
    if set(expected) != {'fixture-buffer32', 'real-routes.json', 'nested-core-case.py', 'expected-global32-candidate.hsaco', 'stage-review.py', 'expected-buffer32-carry.hsaco', 'expected-buffer32-parent.hsaco', 'review.py', 'expected-buffer32-candidate.hsaco', 'review-iq2-feature-wave-output.py', 'fixture-raw', 'review-ssm-wave16.py', 'oracle-grid.json', 'review-iq2-halfwave.py', 'expected-raw-candidate.hsaco', 'review-iq2-feature-wide.py', 'review-iq2-weight-raw.py', 'route-review.py', 'fixture-global32', 'expected-global32-carry.hsaco', 'review-ssm-register-b.py', 'nested-review.py', 'expected-raw-parent.hsaco', 'core-case.py', 'review-iq2-real-route.py', 'expected-global32-parent.hsaco'}:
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
    if shutil.disk_usage("/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run").free < p['min_storage_free_bytes']:
        raise RuntimeError("storage below frozen admission floor")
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
                observation['storage_free_bytes']=shutil.disk_usage("/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run").free
                if observation['storage_free_bytes'] < p['runtime_min_storage_free_bytes']:
                    raise RuntimeError('storage below frozen runtime floor')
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


def validate_preflight(info,name,p):
    exact(info,p['preflight_identities'][name])



def exact(value, expected):
    if type(value) is not type(expected):
        raise RuntimeError('frozen value type differs')
    if isinstance(expected, dict):
        if value.keys() != expected.keys():
            raise RuntimeError('frozen fields differ')
        for key in expected:
            exact(value[key], expected[key])
    elif isinstance(expected, list):
        if len(value) != len(expected):
            raise RuntimeError('frozen list length differs')
        for actual, wanted in zip(value, expected):
            exact(actual, wanted)
    elif value != expected:
        raise RuntimeError('frozen value differs')


def validate_scope(p,method_only=False):
    fixed = {'schema': 'synapse-lie.iq2-weight-address-window.v1', 'label': 'lie-iq2-weight-address-20261030-r587', 'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'cases': ['raw', 'global32-gather0', 'global32-gather1', 'buffer32-gather0', 'buffer32-gather1', 'global32-profile0', 'global32-profile1', 'buffer32-profile0', 'buffer32-profile1'], 'case_specs': [{'name': 'raw', 'mode': 'raw', 'inner_index': None}, {'name': 'global32-gather0', 'mode': 'global32', 'inner_index': 0}, {'name': 'global32-gather1', 'mode': 'global32', 'inner_index': 1}, {'name': 'buffer32-gather0', 'mode': 'buffer32', 'inner_index': 0}, {'name': 'buffer32-gather1', 'mode': 'buffer32', 'inner_index': 1}, {'name': 'global32-profile0', 'mode': 'global32', 'inner_index': 2}, {'name': 'global32-profile1', 'mode': 'global32', 'inner_index': 3}, {'name': 'buffer32-profile0', 'mode': 'buffer32', 'inner_index': 2}, {'name': 'buffer32-profile1', 'mode': 'buffer32', 'inner_index': 3}], 'fixture_names': ['fixture-raw', 'fixture-global32', 'fixture-buffer32'], 'child_plans': {'raw': {'label': 'lie-iq2-weight-address-20261030-r587-raw', 'model_inference': False, 'staged_sha256': {'stage-review.py': '7ad12c76e1f6a8879d701b2833e49f3b5f0a34d6958ecf3e2f56ca4a19a9bcef', 'review-iq2-feature-wave-output.py': 'a1d35c1ea0d1719e61d97ce394e2a3f4af480eb5a6343f6af141975c904c4a2c', 'review-iq2-feature-wide.py': '47fcd71dc955d63cfe46d9118f97a313dab4d08920effceb343ed6dd44730fd1', 'review-iq2-real-route.py': 'e9620a96b074641332a2af08aaaab6c3d6446351e3db10aed4620d8e978552cc', 'review-iq2-halfwave.py': '29d43aea38dacc3f2e8d5b220debbcb799cf9cdc895d6d0250363651c28ae6b2', 'review-iq2-weight-raw.py': '5197aefc7b917dc4dc394a026bf7471c30198354b62f4db4715f21a6cb2d7273', 'review-ssm-register-b.py': '2fa9fb07c207bba5d7c008a03d241ff41fad3aa1251dedb7a37f1893512c27c5', 'review-ssm-wave16.py': 'ea9cf2f9d6aafac95eaea8d918d4c2446600134b4c98d97d642fdad4eb4d059f', 'route-review.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'oracle-grid.json': '7a62debcb315b24c8b153d812336066928d1e288eabb6b8c66d338cc740aea61', 'real-routes.json': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee', 'fixture': 'cb7b7c064ddcb7e53d64664b37c2144b89fe12801bf744b710cab2fa9de5ee58', 'expected-parent.hsaco': 'b072b7630f497d907db7cf61f418f7e2ebdd05fb16f5a4023c23cf608b397c6d', 'expected-candidate.hsaco': 'b072b7630f497d907db7cf61f418f7e2ebdd05fb16f5a4023c23cf608b397c6d'}, 'loaded_images': {'parent': {'bytes': 43024, 'sha256': 'b072b7630f497d907db7cf61f418f7e2ebdd05fb16f5a4023c23cf608b397c6d'}, 'candidate': {'bytes': 43024, 'sha256': 'b072b7630f497d907db7cf61f418f7e2ebdd05fb16f5a4023c23cf608b397c6d'}}, 'schema': 'synapse-lie.iq2-weight-byte-transport.v1', 'performance_assessed': False, 'experts': 11, 'source_bytes': 4646400, 'tuple_bytes': 5632000, 'alignment_phases': 8, 'arms': 3}, 'global32': {'label': 'lie-iq2-weight-address-20261030-r587-global32', 'model_inference': False, 'staged_sha256': {'stage-review.py': '7ad12c76e1f6a8879d701b2833e49f3b5f0a34d6958ecf3e2f56ca4a19a9bcef', 'review-iq2-feature-wave-output.py': 'a1d35c1ea0d1719e61d97ce394e2a3f4af480eb5a6343f6af141975c904c4a2c', 'review-iq2-feature-wide.py': '47fcd71dc955d63cfe46d9118f97a313dab4d08920effceb343ed6dd44730fd1', 'review-iq2-real-route.py': 'e9620a96b074641332a2af08aaaab6c3d6446351e3db10aed4620d8e978552cc', 'review-iq2-halfwave.py': '29d43aea38dacc3f2e8d5b220debbcb799cf9cdc895d6d0250363651c28ae6b2', 'review-iq2-weight-raw.py': '5197aefc7b917dc4dc394a026bf7471c30198354b62f4db4715f21a6cb2d7273', 'review-ssm-register-b.py': '2fa9fb07c207bba5d7c008a03d241ff41fad3aa1251dedb7a37f1893512c27c5', 'review-ssm-wave16.py': 'ea9cf2f9d6aafac95eaea8d918d4c2446600134b4c98d97d642fdad4eb4d059f', 'route-review.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'oracle-grid.json': '7a62debcb315b24c8b153d812336066928d1e288eabb6b8c66d338cc740aea61', 'real-routes.json': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee', 'fixture': '0627d6bc91f9c71894d2ded241542749c8a71cba1e5d0fbf60faf84d4e019bd6', 'expected-parent.hsaco': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'expected-carry.hsaco': '1aa0d024920832339d13e9d1a144cc27325bef52320188c4a71c0d9701188565', 'expected-candidate.hsaco': '9e95646954bdb14c8a7031ae000b4eea9ccbe8382fdb64a17c06578cd4352f7d'}, 'loaded_images': {'parent': {'bytes': 2173616, 'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'}, 'carry': {'bytes': 131096, 'sha256': '1aa0d024920832339d13e9d1a144cc27325bef52320188c4a71c0d9701188565'}, 'candidate': {'bytes': 131744, 'sha256': '9e95646954bdb14c8a7031ae000b4eea9ccbe8382fdb64a17c06578cd4352f7d'}}, 'schema': 'synapse-lie.iq2-feature-weight-global32-mixed.v1', 'operator': 'iq2-feature-weight-global32-real', 'address_mode': 'global32', 'cases': ['gather0', 'gather1', 'profile0', 'profile1'], 'case_gather_modes': {'gather0': 0, 'gather1': 1}, 'case_seconds': {'gather0': 900, 'gather1': 900, 'profile0': 300, 'profile1': 300}, 'control_features': 128, 'candidate_features': 128, 'candidate_tile_rows': 128, 'profiler_path': '/opt/rocm/bin/rocprofv3', 'symbols': {'native64': '_ZN3lie8qwen_hip6routed26RoutedIq2FixedBoundsKernelILNS1_10WeightTypeE16ELi128ELi64ELi2ELb1ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'native128': '_ZN3lie8qwen_hip6routed26RoutedIq2FeatureWideKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_', 'candidate': '_ZN3lie8qwen_hip6routed29RoutedIq2WeightGlobal32KernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_'}, 'profile_kernel_names': {'parent': 'void lie::qwen_hip::routed::RoutedIq2FixedBoundsKernel<(lie::qwen_hip::routed::WeightType)16, 128, 64, 2, true, false, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)16)==((lie::qwen_hip::routed::WeightType)10))&&(!(false)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)', 'carry': 'void lie::qwen_hip::routed::RoutedIq2FeatureWideKernel<128>(void const*, __half const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)', 'candidate': 'void lie::qwen_hip::routed::RoutedIq2WeightGlobal32Kernel<128>(void const*, __half const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'real_route_data_sha256': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee'}, 'buffer32': {'label': 'lie-iq2-weight-address-20261030-r587-buffer32', 'model_inference': False, 'staged_sha256': {'stage-review.py': '7ad12c76e1f6a8879d701b2833e49f3b5f0a34d6958ecf3e2f56ca4a19a9bcef', 'review-iq2-feature-wave-output.py': 'a1d35c1ea0d1719e61d97ce394e2a3f4af480eb5a6343f6af141975c904c4a2c', 'review-iq2-feature-wide.py': '47fcd71dc955d63cfe46d9118f97a313dab4d08920effceb343ed6dd44730fd1', 'review-iq2-real-route.py': 'e9620a96b074641332a2af08aaaab6c3d6446351e3db10aed4620d8e978552cc', 'review-iq2-halfwave.py': '29d43aea38dacc3f2e8d5b220debbcb799cf9cdc895d6d0250363651c28ae6b2', 'review-iq2-weight-raw.py': '5197aefc7b917dc4dc394a026bf7471c30198354b62f4db4715f21a6cb2d7273', 'review-ssm-register-b.py': '2fa9fb07c207bba5d7c008a03d241ff41fad3aa1251dedb7a37f1893512c27c5', 'review-ssm-wave16.py': 'ea9cf2f9d6aafac95eaea8d918d4c2446600134b4c98d97d642fdad4eb4d059f', 'route-review.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'oracle-grid.json': '7a62debcb315b24c8b153d812336066928d1e288eabb6b8c66d338cc740aea61', 'real-routes.json': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee', 'fixture': 'bff2f7f17f7a8b45f93b561c0925157fc8ab9aba7c4264d9ee3ce74eaf623951', 'expected-parent.hsaco': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'expected-carry.hsaco': '1aa0d024920832339d13e9d1a144cc27325bef52320188c4a71c0d9701188565', 'expected-candidate.hsaco': '361774e44782b46dc05bb937f57468d87df15de5a138b415ef36973950a05227'}, 'loaded_images': {'parent': {'bytes': 2173616, 'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'}, 'carry': {'bytes': 131096, 'sha256': '1aa0d024920832339d13e9d1a144cc27325bef52320188c4a71c0d9701188565'}, 'candidate': {'bytes': 132288, 'sha256': '361774e44782b46dc05bb937f57468d87df15de5a138b415ef36973950a05227'}}, 'schema': 'synapse-lie.iq2-feature-weight-buffer32-mixed.v1', 'operator': 'iq2-feature-weight-buffer32-real', 'address_mode': 'buffer32', 'cases': ['gather0', 'gather1', 'profile0', 'profile1'], 'case_gather_modes': {'gather0': 0, 'gather1': 1}, 'case_seconds': {'gather0': 900, 'gather1': 900, 'profile0': 300, 'profile1': 300}, 'control_features': 128, 'candidate_features': 128, 'candidate_tile_rows': 128, 'profiler_path': '/opt/rocm/bin/rocprofv3', 'symbols': {'native64': '_ZN3lie8qwen_hip6routed26RoutedIq2FixedBoundsKernelILNS1_10WeightTypeE16ELi128ELi64ELi2ELb1ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'native128': '_ZN3lie8qwen_hip6routed26RoutedIq2FeatureWideKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_', 'candidate': '_ZN3lie8qwen_hip6routed29RoutedIq2WeightBuffer32KernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_'}, 'profile_kernel_names': {'parent': 'void lie::qwen_hip::routed::RoutedIq2FixedBoundsKernel<(lie::qwen_hip::routed::WeightType)16, 128, 64, 2, true, false, false>(void const*, std::conditional<(((lie::qwen_hip::routed::WeightType)16)==((lie::qwen_hip::routed::WeightType)10))&&(!(false)), float, __half>::type const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)', 'carry': 'void lie::qwen_hip::routed::RoutedIq2FeatureWideKernel<128>(void const*, __half const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)', 'candidate': 'void lie::qwen_hip::routed::RoutedIq2WeightBuffer32Kernel<128>(void const*, __half const*, int const*, int const*, int const*, int const*, float const*, float*, __half*, unsigned long, unsigned long, void const*)'}, 'real_route_data_sha256': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee'}}, 'child_plan_sha256': {'raw': '927ca1012ca2a1924987bcff217c278edec7f576130e981479cba34b4ecf9bb0', 'global32': '4d2a0b5e40d7b9cf975861f52611163810a241276b5e1eb309fa91dfc5c3a88c', 'buffer32': '91f8bcd13f003e6cdddfb5c1d8093d7dead85781c7ac8c076ec90601c619028d'}, 'inner_aliases': {'raw': {'stage-review.py': 'stage-review.py', 'review-iq2-feature-wave-output.py': 'review-iq2-feature-wave-output.py', 'review-iq2-feature-wide.py': 'review-iq2-feature-wide.py', 'review-iq2-real-route.py': 'review-iq2-real-route.py', 'review-iq2-halfwave.py': 'review-iq2-halfwave.py', 'review-iq2-weight-raw.py': 'review-iq2-weight-raw.py', 'review-ssm-register-b.py': 'review-ssm-register-b.py', 'review-ssm-wave16.py': 'review-ssm-wave16.py', 'route-review.py': 'route-review.py', 'oracle-grid.json': 'oracle-grid.json', 'real-routes.json': 'real-routes.json', 'fixture': 'fixture-raw', 'expected-parent.hsaco': 'expected-raw-parent.hsaco', 'expected-candidate.hsaco': 'expected-raw-candidate.hsaco'}, 'global32': {'stage-review.py': 'stage-review.py', 'review-iq2-feature-wave-output.py': 'review-iq2-feature-wave-output.py', 'review-iq2-feature-wide.py': 'review-iq2-feature-wide.py', 'review-iq2-real-route.py': 'review-iq2-real-route.py', 'review-iq2-halfwave.py': 'review-iq2-halfwave.py', 'review-iq2-weight-raw.py': 'review-iq2-weight-raw.py', 'review-ssm-register-b.py': 'review-ssm-register-b.py', 'review-ssm-wave16.py': 'review-ssm-wave16.py', 'route-review.py': 'route-review.py', 'oracle-grid.json': 'oracle-grid.json', 'real-routes.json': 'real-routes.json', 'fixture': 'fixture-global32', 'expected-parent.hsaco': 'expected-global32-parent.hsaco', 'expected-carry.hsaco': 'expected-global32-carry.hsaco', 'expected-candidate.hsaco': 'expected-global32-candidate.hsaco'}, 'buffer32': {'stage-review.py': 'stage-review.py', 'review-iq2-feature-wave-output.py': 'review-iq2-feature-wave-output.py', 'review-iq2-feature-wide.py': 'review-iq2-feature-wide.py', 'review-iq2-real-route.py': 'review-iq2-real-route.py', 'review-iq2-halfwave.py': 'review-iq2-halfwave.py', 'review-iq2-weight-raw.py': 'review-iq2-weight-raw.py', 'review-ssm-register-b.py': 'review-ssm-register-b.py', 'review-ssm-wave16.py': 'review-ssm-wave16.py', 'route-review.py': 'route-review.py', 'oracle-grid.json': 'oracle-grid.json', 'real-routes.json': 'real-routes.json', 'fixture': 'fixture-buffer32', 'expected-parent.hsaco': 'expected-buffer32-parent.hsaco', 'expected-carry.hsaco': 'expected-buffer32-carry.hsaco', 'expected-candidate.hsaco': 'expected-buffer32-candidate.hsaco'}}, 'case_seconds': {'raw': 180, 'global32-gather0': 900, 'global32-gather1': 900, 'buffer32-gather0': 900, 'buffer32-gather1': 900, 'global32-profile0': 300, 'global32-profile1': 300, 'buffer32-profile0': 300, 'buffer32-profile1': 300}, 'whole_seconds': 7200, 'per_command_seconds': 900, 'review_seconds': 1200, 'cpu_limit_mc': 100000, 'min_memory_available_kib': 67108864, 'runtime_min_memory_available_kib': 16777216, 'min_storage_free_bytes': 25769803776, 'runtime_min_storage_free_bytes': 4294967296, 'installed_files': [{'path': '/opt/rocm/bin/rocprofv3', 'sha256': 'ecae3de73277b3c095b6c2fc1368e84241ea0a664f187ec3d983a5ea056d2efc'}, {'path': '/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0', 'sha256': '20c1ebbf192ca94a8801d8cc2752021e597983d179fa00f512ab8626045c561a'}], 'profiler_path': '/opt/rocm/bin/rocprofv3', 'fixed_environment': {}, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'future_grant': False, 'model_inference': False, 'model_selected': False, 'model_throughput_assessed': False, 'quality_assessed': False, 'production_default_changed': False, 'MTP_optimization_paused': True, 'raw_array_collection': 'Four complete numerical GZip arrays and one full raw transport archive retained/hash verified on .157;independent exact CPUreplay,not local payload-copy claim.', 'comparison_contract': {'all_slow_samples_retained': True, 'conditioning_full_passes': 2, 'individual_kernels_per_pass': 96, 'measured_pairs': 6, 'minimum_gain_threshold': None, 'operators_per_pass': 48, 'pairs': 8, 'predeclared_warmups': 2, 'scope': 'Complete mixed operator eager stream-sync wall; synthetic values and gather locality over real captured counts/maps', 'timed_full_passes': 3}, 'operation_contract': {'K': 2560, 'M': 640, 'activation': 'existing-F16', 'candidate_features_per_CTA': 128, 'candidate_grid_x': 5, 'candidate_tile_rows': 128, 'control_wide_features_per_CTA': 128, 'distinct_synthetic_weight_banks': 48, 'experts': 512, 'native_tail_grid_x': 10, 'new_precision_conversion': False, 'numerical_objects_recompiled': False, 'output': 'existing-F32', 'real_captured_routes': 48, 'storage': 'original-IQ2_XXS', 'synthetic_input_rows': 2048, 'threads': 256, 'unchanged_tail_features_per_CTA': 64, 'unchanged_tile_rows': 64, 'used': 10, 'wave_size': 32, 'weight_mirror_bytes': 0, 'wide_before_tail': True, 'wide_control_grid_x': 5}, 'array_encoding': 'iq2-f32-interleaved-ref-v1', 'hypothesis': 'One original-IQ2 addressing axis: uniform64-bit expert base plus bounded32-bit relative offsets,global versus buffer delivery. Preserve original66-byte codes/scales,K16order,WMMA,F32/SwiGLU,all barriers/tails and existingF16activation.', 'prior_CPU_static_preparation_sha256': '3205a416706e9bd529b019a231a20de12655e0a17db41ecffe8d99fb2d1c7972', 'preflight_identities': {'fixture-raw': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'iq2-weight-byte-transport', 'experts': 11, 'source_bytes': 4646400, 'tuple_bytes': 5632000, 'alignment_phases': 8, 'arms': 3, 'performance_assessed': False}, 'fixture-global32': {'synthetic': True, 'model_inference': False, 'real_route_records': 48, 'operator': 'iq2-feature-weight-global32-real', 'target': 'gfx1151', 'candidate_tile_rows': 128, 'candidate_features': 128, 'native_features': 128, 'native_tail_features': 64, 'threads': 256, 'weight_banks': 48, 'performance_assessed': False}, 'fixture-buffer32': {'synthetic': True, 'model_inference': False, 'real_route_records': 48, 'operator': 'iq2-feature-weight-buffer32-real', 'target': 'gfx1151', 'candidate_tile_rows': 128, 'candidate_features': 128, 'native_features': 128, 'native_tail_features': 64, 'threads': 256, 'weight_banks': 48, 'performance_assessed': False}}, 'authorization': 'Standing user authorization for all necessary .157 tests and CPU100C. Original-FD/peerwaivers:leases=[],no lock or port claim. Fresh boot/registry/KFD/modelstat/resources,own bounded groups/strong/release/two external scans/exact CPUreplay required. No model payload/hash/conversion/remote build/install/tuning/foreign cleanup/future grant.'}
    exact({key:p[key]for key in fixed},fixed)
    if not method_only and(p.get('method_only_draft')is not False or p.get('predecessor_pending')):raise RuntimeError('draft cannot admit')
    names = {'fixture-buffer32', 'real-routes.json', 'nested-core-case.py', 'expected-global32-candidate.hsaco', 'stage-review.py', 'expected-buffer32-carry.hsaco', 'expected-buffer32-parent.hsaco', 'review.py', 'expected-buffer32-candidate.hsaco', 'review-iq2-feature-wave-output.py', 'fixture-raw', 'review-ssm-wave16.py', 'oracle-grid.json', 'review-iq2-halfwave.py', 'expected-raw-candidate.hsaco', 'review-iq2-feature-wide.py', 'review-iq2-weight-raw.py', 'route-review.py', 'fixture-global32', 'expected-global32-carry.hsaco', 'review-ssm-register-b.py', 'nested-review.py', 'expected-raw-parent.hsaco', 'core-case.py', 'review-iq2-real-route.py', 'expected-global32-parent.hsaco'}
    if not all(set(p[k])==names for k in ['local_inputs','staged_sha256','staged_sizes']):raise RuntimeError('stage inventory differs')
    for n in names:
        if type(p['staged_sizes'][n])is not int or p['staged_sizes'][n]<1:raise RuntimeError('stage size differs')
        d=p['staged_sha256'][n]
        if type(d)is not str or len(d)!=64 or any(c not in '0123456789abcdef'for c in d):raise RuntimeError('stage digest differs')




def main():
    plan_bytes, p = receive_plan()
    signal.signal(signal.SIGHUP, abort_signal)
    signal.signal(signal.SIGTERM, abort_signal)
    validate_scope(p)
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label']
    if root.exists():
        raise RuntimeError('owned window directory already exists')
    for item in p['installed_files']:
        if sha_file(item['path']) != item['sha256']:
            raise RuntimeError('installed profiler identity changed')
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
            validate_preflight(json.loads(check.stdout),name,p)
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
                    root / 'independent-review.log', min(p['review_seconds'], int(deadline-time.monotonic())),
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
