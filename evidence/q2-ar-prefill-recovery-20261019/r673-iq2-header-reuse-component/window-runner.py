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
    if set(expected) != {'route-review.py', 'review-iq2-halfwave.py', 'expected-candidate.hsaco', 'review-iq2-feature-wide.py', 'review-iq2-real-route.py', 'real-routes.json', 'review.py', 'expected-parent.hsaco', 'stage-review.py', 'oracle-grid.json', 'expected-carry.hsaco', 'core-case.py', 'fixture-numerical', 'review-iq2-feature-wave-output.py'}:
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
    expected={'fixture-numerical': {'synthetic': True, 'model_inference': False, 'real_route_records': 48, 'operator': 'iq2-feature-header-reuse-real', 'target': 'gfx1151', 'candidate_tile_rows': 128, 'candidate_features': 128, 'native_features': 128, 'native_tail_features': 64, 'threads': 256, 'weight_banks': 48, 'performance_assessed': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'CPU_review_requires': ['numpy'], 'MTP_optimization_paused': True, 'authorization': 'Standing user authorization for all necessary .157 tests and CPU100C. Five-FD/GLM-off waivers remain leases=[]/owner-waived-five-fds; no waived-lock claim. Fresh boot/registry/KFD/model/storage/CPU gates, bounded owned groups, collection/hash/independent review/replay/strong closure/release/external retirement remain mandatory. No remote build/install/tuning/foreign cleanup/model mutation or future grant.', 'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'build_proof_sha256': '0842a4d08df7bbd68dfbc0b2fa69a5fb1199a02a5c6409fc7f32edb962996e6c', 'case_seconds': {'gather0': 900, 'gather1': 900}, 'cases': ['gather0', 'gather1'], 'comparison_contract': {'all_slow_samples_retained': True, 'conditioning_full_passes': 2, 'individual_kernels_per_pass': 96, 'measured_pairs': 6, 'minimum_gain_threshold': None, 'operators_per_pass': 48, 'pairs': 8, 'predeclared_warmups': 2, 'scope': 'Complete mixed operator eager stream-sync wall; synthetic values and gather locality over real captured counts/maps', 'timed_full_passes': 3}, 'cpu_limit_mc': 100000, 'fixed_environment': {}, 'fixture_names': ['fixture-numerical'], 'future_grant': False, 'hypothesis': 'Current128feature compact-prefetch owner retains rawF16 IQ2 header bits over four BK2stages. Only header lifetime changes;current original full images and unchanged native64tails. Historical generic widened-F32scale model regression retained. No source/ISA speed prediction.', 'image_role_purpose': {'parent': 'Unchanged current native64 tail', 'carry': 'Unchanged current128feature BN128 producer', 'candidate': 'Exact R671 header-reuse body'}, 'installed_files': [], 'label': 'lie-iq2-header-reuse-20261031-r673', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'loaded_images': {'parent': {'bytes': 2173616, 'sha256': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0'}, 'carry': {'bytes': 131304, 'sha256': '74b7f4c606cf4be3344e69f70a4e4c73d193cd1b304a1a6e54379e65de27a641'}, 'candidate': {'bytes': 131408, 'sha256': '42f1791b5e07e3fe58b67838c9ecc8a022b8aa0a0f1b71283dc0efac9f2cd4ab'}}, 'local_inputs': {'fixture-numerical': 'build/iq2-header-reuse-qualifier-r672/fixture-build/lie-iq2-header-reuse-qualify', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r673-iq2-header-reuse-component/review.py', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r673-iq2-header-reuse-component/core-case.py', 'real-routes.json': 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json', 'oracle-grid.json': 'evidence/q2-ar-prefill-recovery-20261019/r349-iq2-real-mixed-paired/oracle-grid.json', 'route-review.py': 'tools/qualification/review-qwen-route-capture.py', 'stage-review.py': 'tools/qualification/review-iq2-feature-header-reuse.py', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r672-iq2-header-reuse-qualifier/expected-parent.hsaco', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r672-iq2-header-reuse-qualifier/expected-candidate.hsaco', 'expected-carry.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r672-iq2-header-reuse-qualifier/expected-carry.hsaco', 'review-iq2-feature-wave-output.py': 'tools/qualification/review-iq2-feature-wave-output.py', 'review-iq2-feature-wide.py': 'tools/qualification/review-iq2-feature-wide.py', 'review-iq2-halfwave.py': 'tools/qualification/review-iq2-halfwave.py', 'review-iq2-real-route.py': 'tools/qualification/review-iq2-real-route.py'}, 'min_disk_free_bytes': 12884901888, 'min_memory_available_kib': 16777216, 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'model_inference': False, 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'operation_contract': {'K': 2560, 'M': 640, 'activation': 'existing-F16', 'candidate_features_per_CTA': 128, 'candidate_grid_x': 5, 'candidate_tile_rows': 128, 'control_wide_features_per_CTA': 128, 'distinct_synthetic_weight_banks': 48, 'experts': 512, 'native_tail_grid_x': 10, 'new_precision_conversion': False, 'numerical_objects_recompiled': False, 'output': 'existing-F32', 'real_captured_routes': 48, 'storage': 'original-IQ2_XXS', 'synthetic_input_rows': 2048, 'threads': 256, 'unchanged_tail_features_per_CTA': 64, 'unchanged_tile_rows': 64, 'used': 10, 'wave_size': 32, 'weight_mirror_bytes': 0, 'wide_before_tail': True, 'wide_control_grid_x': 5}, 'operator_performance_planned': True, 'per_command_seconds': 900, 'performance_assessed': False, 'ports': [], 'preflight_identities': {'fixture-numerical': {'synthetic': True, 'model_inference': False, 'real_route_records': 48, 'operator': 'iq2-feature-header-reuse-real', 'target': 'gfx1151', 'candidate_tile_rows': 128, 'candidate_features': 128, 'native_features': 128, 'native_tail_features': 64, 'threads': 256, 'weight_banks': 48, 'performance_assessed': False}}, 'prior_CPU_static_preparation_sha256': '0842a4d08df7bbd68dfbc0b2fa69a5fb1199a02a5c6409fc7f32edb962996e6c', 'production_default_changed': False, 'quality_assessed': False, 'raw_array_collection': 'Full gzip arrays remain remote and are hash-verified/replayed there with GPU masked after release;all metadata and actual images local.', 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'runtime_min_memory_available_kib': 8388608, 'schema': 'synapse-lie.iq2-feature-header-reuse-mixed.v1', 'source_sha256': {'tools/qualification/iq2-feature-header-reuse-gpu.cpp': '79369c229f08660f6827cd88ac2168cfda3187714504e1c9d0ab5f15b0c1424d', 'tools/qualification/review-iq2-feature-header-reuse.py': '3fbdb5f2d7ef9c8ebc4673c71db7aefe9027f996670352b78f0708a934060b6a', 'tools/qualification/test-iq2-feature-header-reuse-review.py': 'b252672516d00e9fad44b8e320b961f3004a94b314b912cfbd35db86d16727af', 'tools/qualification/iq2-real-route-gpu.hpp': 'd2ef0dd38775d4dda8dc78ed87828bae297a08119b2f3d944ca1b9d499adc7a7', 'tools/qualification/iq2-feature-wide-real-graph.hpp': '24f4540e40b12c35d2bc275e7eef30cd75e2ef2f24baac98d34414720262372a', 'tools/qualification/review-iq2-feature-wide.py': '5b8ceb504055f1634ecd4988f8b7c85f9d635fcb30c93a846d84018833b4be44', 'tools/qualification/iq2-same-feature-qualifier.cmake': '59c3a775b5afdb56b5507372b77820340dcf800f73cdb4720e4c2dce1c54427c', 'tools/qualification/iq2-feature-same-shape-graph.h': '1e64cee3a958a0132d46c68f8f752e5d98c4383816e6802d41619a0153f35287', 'tools/qualification/iq2_feature_header_reuse/CMakeLists.txt': 'ff1382b1fe381ecd05351c7c5a1802da441fe102d5112e6f9823f96ad66cbca0', 'evidence/q2-ar-prefill-recovery-20261019/r672-iq2-header-reuse-qualifier/build.py': 'fb0ec1ba91399f475aec9e89603b5c465b163ddeb2b5a98643b708d2e7d23967'}, 'staged_sha256': {'fixture-numerical': '076fbd989f7060bd61dae05d7693b8018bf19b8c3f12438911b853378f51c29a', 'review.py': '1b944ed5364c96d6bac2bc2555a630e74537bcb863e4fa878730998951b65216', 'core-case.py': '01224c884758c3c4b0a130334266ce3885dabb6d3912b8c9b99879765fa27235', 'real-routes.json': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee', 'oracle-grid.json': '7a62debcb315b24c8b153d812336066928d1e288eabb6b8c66d338cc740aea61', 'route-review.py': '0d39ea6719dbd347fbdf8c5ce4bad0752eda305a4f092d79463dd12f8c4cb538', 'stage-review.py': '3fbdb5f2d7ef9c8ebc4673c71db7aefe9027f996670352b78f0708a934060b6a', 'expected-parent.hsaco': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'expected-candidate.hsaco': '42f1791b5e07e3fe58b67838c9ecc8a022b8aa0a0f1b71283dc0efac9f2cd4ab', 'expected-carry.hsaco': '74b7f4c606cf4be3344e69f70a4e4c73d193cd1b304a1a6e54379e65de27a641', 'review-iq2-feature-wave-output.py': 'a1d35c1ea0d1719e61d97ce394e2a3f4af480eb5a6343f6af141975c904c4a2c', 'review-iq2-feature-wide.py': '5b8ceb504055f1634ecd4988f8b7c85f9d635fcb30c93a846d84018833b4be44', 'review-iq2-halfwave.py': '29d43aea38dacc3f2e8d5b220debbcb799cf9cdc895d6d0250363651c28ae6b2', 'review-iq2-real-route.py': 'e9620a96b074641332a2af08aaaab6c3d6446351e3db10aed4620d8e978552cc'}, 'staged_sizes': {'fixture-numerical': 2993224, 'review.py': 1891, 'core-case.py': 2279, 'real-routes.json': 322617, 'oracle-grid.json': 5245, 'route-review.py': 4039, 'stage-review.py': 1188, 'expected-parent.hsaco': 2173616, 'expected-candidate.hsaco': 131408, 'expected-carry.hsaco': 131304, 'review-iq2-feature-wave-output.py': 4875, 'review-iq2-feature-wide.py': 11779, 'review-iq2-halfwave.py': 11885, 'review-iq2-real-route.py': 10722}, 'whole_seconds': 4800, 'case_gather_modes': {'gather0': 0, 'gather1': 1}, 'symbols': {'native64': '_ZN3lie8qwen_hip6routed26RoutedIq2FixedBoundsKernelILNS1_10WeightTypeE16ELi128ELi64ELi2ELb1ELb0ELb0EEEvPKvPKNSt11conditionalIXaaeqT_LS3_10EntT5_Ef6__halfE4typeEPKiSD_SD_SD_PKfPfPS7_mmS5_', 'native128': '_ZN3lie8qwen_hip6routed26RoutedIq2FeatureWideKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_', 'candidate': '_ZN3lie8qwen_hip6routed33RoutedIq2FeatureHeaderReuseKernelILi128EEEvPKvPK6__halfPKiS9_S9_S9_PKfPfPS5_mmS4_'}, 'qualification': {'FP64_witnesses_per_gather': 1632, 'actual_binding_refusals_per_gather': 21, 'actual_graph_nodes_per_gather': 192, 'changed_input_graph_replays_per_gather': 3, 'edges_per_gather': 191, 'explicit_arguments_per_gather': 2304, 'full_array_pairs_per_gather': 435, 'gathers': 2}, 'array_encoding': 'iq2-f32-interleaved-ref-v1', 'real_route_data_sha256': 'aae7ab3d75a33884988aa49de9673448f3fd726111c9158dcb969077ef2650ee', 'control_features': 128, 'candidate_features': 128, 'candidate_tile_rows': 128}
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
