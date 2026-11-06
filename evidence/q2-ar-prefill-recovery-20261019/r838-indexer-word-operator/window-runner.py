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
    if set(expected) != {'fixture-numerical', 'review-indexer-word.py', 'review-indexer-float-carry.py', 'expected-carry.hsaco', 'expected-candidate.hsaco', 'review-indexer-query-pair.py', 'review.py', 'core-case.py', 'expected-parent.hsaco', 'prove-indexer-query-pair.py'}:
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
    expected={'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'indexer-word-mark', 'arms': ['selected-four-native-mark', 'selected-four-word-mark'], 'contexts': [8192, 32768, 131072, 262144], 'numeric_cases': 24, 'queries': 'F32', 'pooled_keys': 'F16', 'scores': 'F32', 'same_scorer': True, 'distinct_marks': True, 'performance_assessed': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'CPU_review_requires': ['Python standard library', 'libm.so.6:fmaf'], 'MTP_optimization_paused': True, 'archive_limits': {'compressed_bytes': 8589934592, 'total_collected_bytes': 10737418240}, 'case_image_files': {'parent': 'expected-parent.hsaco', 'candidate': 'expected-candidate.hsaco', 'carry': 'expected-carry.hsaco'}, 'case_seconds': {'numerical': 900}, 'cases': ['numerical'], 'child_plan_sha256': {'numerical': '985f3d30338b9021adc3c57d26c458d8e3bba0bb5e2f0f1ccb6d282932e5c2e1'}, 'child_plans': {'numerical': {'schema': 'synapse-lie.indexer-word-component.v1', 'cases': ['fixture'], 'numeric_cases': [[2, 0, 0, 4, 512, 1024, 0], [3, 2050, 0, 4, 512, 1024, 0], [17, 4096, 11, 4, 512, 2048, 0], [31, 8190, 17, 4, 512, 4096, 0], [32, 8191, 3, 4, 512, 4096, 0], [33, 16360, 0, 4, 512, 8192, 0], [127, 32641, 19, 4, 512, 16384, 0], [128, 65408, 7, 4, 512, 32768, 0], [129, 130943, 5, 4, 512, 65600, 0], [511, 130561, 0, 4, 512, 65600, 0], [512, 130560, 0, 4, 512, 65600, 0], [513, 130559, 0, 4, 512, 65600, 0], [17, 32751, 0, 4, 512, 16384, 1], [17, 32751, 0, 4, 512, 16384, 2], [17, 32751, 0, 4, 512, 16384, 3], [17, 32751, 0, 4, 512, 16384, 4], [129, 262015, 5, 4, 512, 65600, 0], [511, 261633, 0, 4, 512, 65600, 0], [512, 261632, 0, 4, 512, 65600, 0], [513, 261631, 0, 4, 512, 65600, 0], [17, 262127, 0, 4, 512, 65600, 1], [17, 262127, 0, 4, 512, 65600, 2], [17, 262127, 0, 4, 512, 65600, 3], [17, 262127, 0, 4, 512, 65600, 4]], 'expected_images': {'parent': '19325b76c206ec577a33f5c100a8c581b86f10d9fc67448b1464f3e3f8ec03c8', 'candidate': 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3', 'carry': '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527'}, 'performance_assessed': False, 'operator_performance_planned': True, 'array_encoding': 'LIEIXW01-interleaved16k'}}, 'comparison_contract': {'calls_per_timing_arm': 12, 'distinct_input_banks': 3, 'contexts': [8192, 32768, 131072, 262144], 'timing_rounds_per_depth': 14, 'warmup_rounds_per_depth': 2, 'measured_pairs_per_depth': 12, 'balanced_AB_BA': True, 'discard_slow_samples': False, 'minimum_gain_threshold': None, 'timing_scope': 'Same-process GPU events over the complete shared scorer plus native or word mark;three rotating banks and graph replay;full array comparisons and copies outside events;not model PP/TG'}, 'cpu_limit_mc': 100000, 'expected_image_sha256': {'expected-parent.hsaco': '19325b76c206ec577a33f5c100a8c581b86f10d9fc67448b1464f3e3f8ec03c8', 'expected-candidate.hsaco': 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3', 'expected-carry.hsaco': '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527'}, 'fixed_environment': {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, 'fixture_argv': {'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']}, 'fixture_names': ['fixture-numerical'], 'future_grant': False, 'image_role_purpose': {'numerical': 'Exact selected four-query F32 scorer reused in both arms;native versus word-publication mark only;all three complete actual loaded images required'}, 'installed_files': [{'bytes': 28625040, 'path': '/opt/rocm/lib/libamdhip64.so', 'sha256': '4472e429b1ebae2a7230cf77ab591fffa20d91e5d1a0405daaae1c438b18f7ea'}, {'bytes': 4570184, 'path': '/opt/rocm/lib/libhsa-runtime64.so', 'sha256': '0da170e0171beaa5cccbe8221a9f772121c7a51d27773a36cc3a07fb4fb37265'}, {'bytes': 178158016, 'path': '/opt/rocm/llvm/bin/clang++', 'sha256': '4fe3d39c0f2cf06ff4dee0635db82000ab1a2ee5a8f1547eaac8d9bf4710f525'}, {'bytes': 26816096, 'path': '/opt/rocm/llvm/bin/llvm-objdump', 'sha256': '8d1c2f0df92e192df9283295ec0acaf16e3a22c8ec7d77979b62fa054ab38f62'}, {'bytes': 10092192, 'path': '/opt/rocm/llvm/bin/llvm-readelf', 'sha256': 'e9da690c1e0317ca39934edbe88424ddfeca916feff9f225fe5e5ca9a83c053a'}, {'bytes': 2459264, 'path': '/usr/bin/c++', 'sha256': 'ec99e5202f3f819997a480cb3cbc95505e07213be0ffe6a51f8900b91a5b716a'}, {'bytes': 2455168, 'path': '/usr/bin/cc', 'sha256': 'c348a945846fa0e76c17c4df61f326b5323b5b527f432abb1f1f5ed787e2e68a'}, {'bytes': 12020760, 'path': '/usr/bin/cmake', 'sha256': '8a0d109053a767de42872c666bfbf637b4214b69bc91a3f1e5c01ad6904c100e'}, {'bytes': 415928, 'path': '/usr/bin/ninja', 'sha256': 'f1c4d25e6f5719c2596c5996c37e838f9d0460b93f4d34baa1a61d90eaee14a2'}, {'bytes': 48560, 'path': '/usr/bin/nm', 'sha256': 'ec0bfb75038561afe044cd9667a303e16a24cba6d15ca4dc331dad3b8d501b9b'}, {'bytes': 169528, 'path': '/usr/bin/objcopy', 'sha256': 'f14a0ba11dac314e7a04a47faf7729c2be10ab91e4bb1337fb5415c5e8303d01'}, {'bytes': 239776, 'path': '/usr/lib/libz.so', 'sha256': '2a252a45a28d93ca2e6a7d2662f6cef5cfa666c9da2f8cfbc90bc521c45a03c5'}, {'bytes': 13161048, 'path': '/usr/bin/ctest', 'sha256': 'd93db925702c7d6c1d6adb9fc77f753ab184edbbd29187ac3c7cf325e9610792'}, {'bytes': 25220, 'path': '/usr/lib/python3.14/site-packages/numpy/__init__.py', 'sha256': '09295a80660f17925ae23765ce8cbd7ff7ceae968d5f2f89349f1cb74c0b9e11'}, {'bytes': 8280296, 'path': '/usr/lib/python3.14/site-packages/numpy/_core/_multiarray_umath.cpython-314-x86_64-linux-gnu.so', 'sha256': '8e1e393f6f9d253d030f08374511491219f0c446afade33d9dc92e40a162b341'}], 'label': 'lie-indexer-word-operator-20261107-r838', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'loaded_images': {'numerical': {'parent': {'bytes': 101728, 'sha256': '19325b76c206ec577a33f5c100a8c581b86f10d9fc67448b1464f3e3f8ec03c8'}, 'candidate': {'bytes': 57704, 'sha256': 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3'}, 'carry': {'bytes': 200800, 'sha256': '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527'}}}, 'local_inputs': {'fixture-numerical': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/build/client/lie-indexer-word-qualify', 'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r838-indexer-word-operator/core-case.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r838-indexer-word-operator/review.py', 'review-indexer-word.py': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/tools/qualification/review-indexer-word.py', 'review-indexer-float-carry.py': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/tools/qualification/review-indexer-float-carry.py', 'review-indexer-query-pair.py': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/tools/qualification/review-indexer-query-pair.py', 'prove-indexer-query-pair.py': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/tools/qualification/prove-indexer-query-pair.py', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/inputs/expected-parent.hsaco', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/inputs/expected-candidate.hsaco', 'expected-carry.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r837-indexer-word-client-link-complete/lie-indexer-word-client-link-20261107-r837/workspace/inputs/expected-carry.hsaco'}, 'min_disk_free_bytes': 34359738368, 'min_memory_available_kib': 16777216, 'model_inference': False, 'numerical_contract': {'operator': 'F32 indexer score plus exact stable top-k mask', 'target': 'gfx1151', 'queries': 'F32', 'keys': 'F16', 'scores': 'F32', 'mask': 'uint32 bitset', 'same_four_query_scorer': True, 'numerical_objects_recompiled': False, 'score_arithmetic_changed': False, 'new_precision_narrowing': False, 'stable_lowest_index_ties': True, 'ratio': 4, 'budget': 512, 'maximum_blocks': 65600, 'sole_delta': 'Mask publication through one wave owner per complete word instead of global atomicOR'}, 'operation_contract': {'numerical_cases': 24, 'encoded_operand_records': 39, 'logical_records': 207, 'full_output_pairs': 78, 'changed_input_graph_replays': 3, 'captured_graphs': 9, 'captured_nodes': 52, 'captured_edges': 43, 'graph_argument_values': 442, 'distinct_timing_input_banks': 3, 'timed_complete_array_comparisons': 672, 'timing_rounds_per_depth': 14, 'warmup_rounds_per_depth': 2, 'measured_pairs_per_depth': 12, 'contexts': [8192, 32768, 131072, 262144], 'original_model_inference': False}, 'operator_performance_planned': True, 'per_command_seconds': 900, 'performance_assessed': False, 'ports': [], 'preflight_identities': {'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'indexer-word-mark', 'arms': ['selected-four-native-mark', 'selected-four-word-mark'], 'contexts': [8192, 32768, 131072, 262144], 'numeric_cases': 24, 'queries': 'F32', 'pooled_keys': 'F16', 'scores': 'F32', 'same_scorer': True, 'distinct_marks': True, 'performance_assessed': False}}, 'production_default_changed': False, 'quality_assessed': False, 'runtime_min_memory_available_kib': 8388608, 'schema': 'synapse-lie.indexer-word-window.v1', 'staged_sha256': {'fixture-numerical': 'c4d66cd52e4dbcb33cdec0bda498d7ad64872c32789d42e20149f4b3f679e479', 'core-case.py': 'c6169c75c525ad15e66a8cfc5a5dc6ae1699faa8241fa8cf89712fc2b5fd5274', 'review.py': 'b8b2d27a9f3f720afbf88497bf0b38b795ab9faa7e8ae14fd8c79f96b06327f6', 'review-indexer-word.py': '853bb8752a283ba60d2ce365f89259824d675e42947de14208b45868a939fbf8', 'review-indexer-float-carry.py': 'd69288d26a04fc04ca835eedf9cc928b2a17b0e5b655ba9b89bb75f3cdaad82b', 'review-indexer-query-pair.py': '1285728e54cabacf8e81891dac0e6fc1c6d15b98cc88ab55a9dd1f2da04d9b65', 'prove-indexer-query-pair.py': '6af958fb031dbb680ef7c2fbf53349ecf98cf56f6f0ee9ceff273c133abd8da0', 'expected-parent.hsaco': '19325b76c206ec577a33f5c100a8c581b86f10d9fc67448b1464f3e3f8ec03c8', 'expected-candidate.hsaco': 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3', 'expected-carry.hsaco': '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527'}, 'staged_sizes': {'fixture-numerical': 560280, 'core-case.py': 1703, 'review.py': 2588, 'review-indexer-word.py': 9488, 'review-indexer-float-carry.py': 10315, 'review-indexer-query-pair.py': 10709, 'prove-indexer-query-pair.py': 3806, 'expected-parent.hsaco': 101728, 'expected-candidate.hsaco': 57704, 'expected-carry.hsaco': 200800}, 'whole_seconds': 2400}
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
