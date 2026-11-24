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
    if set(expected) != {'fixture-numerical', 'core-case.py', 'review-ssm-register-b.py', 'expected-candidate.hsaco', 'review.py', 'review-ssm-stage32.py', 'review-ssm-wave16.py', 'expected-parent.hsaco'}:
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
    expected={'fixture-numerical': {'synthetic': True, 'model_inference': False, 'target': 'gfx1151', 'operator': 'ssm-stage32', 'rows': 2048, 'full_kernel_ABI': True, 'native_tail_cases_separate': True, 'performance_assessed': False}}
    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")


def validate_scope(p, root, *, method_only=False):
    def same(a,b):
        if type(a)is not type(b):return False
        if isinstance(b,dict):return a.keys()==b.keys()and all(same(a[k],b[k])for k in b)
        if isinstance(b,list):return len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))
        return a==b
    expected={'schema': 'synapse-lie.ssm-stage32-window.v1', 'label': 'lie-ssm-stage32-20261106-r773', 'whole_seconds': 2400, 'per_command_seconds': 900, 'cpu_limit_mc': 100000, 'future_grant': False, 'leases': [], 'lease_policy': 'owner-waived-five-fds', 'ports': [], 'cases': ['numerical'], 'case_seconds': {'numerical': 900}, 'fixture_argv': {'numerical': ['../fixture-numerical', '--qualify', 'arrays.bin.gz']}, 'operation_contract': {'FP64_witness_pairs': 44, 'captured_edges': 13, 'captured_graphs': 3, 'captured_nodes': 16, 'changed_input_graph_replays': 3, 'complete_calls_per_arm': 3, 'conditioning_complete_calls_per_arm': 24, 'distinct_timing_weight_banks': 3, 'full_output_pairs': 22, 'graph_argument_values': 152, 'invalid_bindings_refused': 25, 'measured_pairs': 6, 'native_tail_control_cases': 6, 'numerical_cases': 11, 'original_model_inference': False, 'private_full_array_pairs': 10, 'private_rows': [2048], 'timed_complete_array_comparisons': 48, 'timing_rounds': 8, 'warmup_rounds': 2}, 'numerical_contract': {'activation_addressing': ['flat64', 'flat64'], 'both_weight_buffer_mode': 2, 'candidate_tile': [256, 128, 1, 8, 1], 'channels': 10240, 'compiler_mode_candidate': 1, 'compiler_mode_native': 1, 'convolution_history_tail_unchanged': True, 'exactness_class': 'exact-to-parent', 'k': 2560, 'm': 16384, 'native_grid': 'selected fixed4', 'numerical_object_recompiled': False, 'numerical_values_or_K16_order_changed': False, 'operator': 'SSM original-Q8 input projection and fused convolution', 'original_Q8_0_bytes_and_F16_reconstruction': True, 'original_kernel_argument_bytes': 160, 'pair_abs': 0, 'pair_rel': 0, 'parent_tile': [256, 128, 2, 8, 1], 'same_K16_WMMA_F32_accumulation': True, 'stage_blocks_candidate': 1, 'stage_blocks_native': 2, 'taps': 4, 'target': 'gfx1151', 'threads': [256, 256], 'token_tile': [128, 128]}, 'comparison_contract': {'calls_per_timing_arm': 3, 'conditioning_complete_calls_per_arm': 24, 'discard_slow_samples': False, 'distinct_weight_banks': 3, 'measured_pairs': 6, 'minimum_gain_threshold': None, 'rows': 2048, 'timing_rounds': 8, 'timing_scope': 'Same-process GPU events over complete projection plus boundary;3distinct-weight-bank calls per arm,24equal conditioning calls per round;copies/archive/oracles outside events;not model PP/TG', 'warmup_rounds': 2}, 'array_archive_uncompressed_bytes': 4800633024, 'local_inputs': {'core-case.py': 'evidence/q2-ar-prefill-recovery-20261019/r773-ssm-stage32-component/core-case.py', 'expected-candidate.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772/workspace/expected-candidate.hsaco', 'expected-parent.hsaco': 'evidence/q2-ar-prefill-recovery-20261019/r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772/workspace/expected-parent.hsaco', 'fixture-numerical': 'build/ssm-stage32-qualifier-r772/lie-ssm-stage32-qualify', 'review-ssm-register-b.py': 'evidence/q2-ar-prefill-recovery-20261019/r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772/workspace/client-build/review-ssm-register-b.py', 'review-ssm-stage32.py': 'evidence/q2-ar-prefill-recovery-20261019/r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772/workspace/client-build/review-ssm-stage32.py', 'review-ssm-wave16.py': 'evidence/q2-ar-prefill-recovery-20261019/r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772/workspace/client-build/review-ssm-wave16.py', 'review.py': 'evidence/q2-ar-prefill-recovery-20261019/r773-ssm-stage32-component/review.py'}, 'staged_sha256': {'core-case.py': '3fe3680780ea51e6d688287c799d4e4afbd677f9a03ad86cdf954eb9f9210ef9', 'expected-candidate.hsaco': 'bcc1589dced37a7bf4f69b690884aa8b52e14a9f4360813d28f8cf1f2c5570d5', 'expected-parent.hsaco': 'a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242', 'fixture-numerical': 'bdedb2e51c793209fce2e4d27f1f5d4353b2f6d04eb3a45ce414e0fc896946b3', 'review-ssm-register-b.py': 'c7f477f6dd5af08507469bd9b1ba083bb73e9797a81d27d129b44a71bdc42e4b', 'review-ssm-stage32.py': '1067f996b12673024e09a3c945e6d26b26571c96eded0e7a04f11af413f972fe', 'review-ssm-wave16.py': 'dc2a5ef023a80b8880be27e8d010e20b1afa39d871f1797c53b80277c4289f3c', 'review.py': 'cb2059461db700046b0093f4631d0a06e2bf5b469a3556bbb4ead13822cac6eb'}, 'staged_sizes': {'core-case.py': 1763, 'expected-candidate.hsaco': 185240, 'expected-parent.hsaco': 2303728, 'fixture-numerical': 4191208, 'review-ssm-register-b.py': 3914, 'review-ssm-stage32.py': 2062, 'review-ssm-wave16.py': 26854, 'review.py': 2494}, 'loaded_images': {'numerical': {'candidate': {'bytes': 185240, 'sha256': 'bcc1589dced37a7bf4f69b690884aa8b52e14a9f4360813d28f8cf1f2c5570d5'}, 'parent': {'bytes': 2303728, 'sha256': 'a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242'}}}, 'image_role_purpose': {'numerical': 'Selected native R718 fixed4 projection/boundary and separately compiled K32-stage SSM pair;both complete loaded images required.'}, 'graph_symbols': {'boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_121SsmConvBoundaryKernelEPKfS4_S4_Pfjjj', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_124DenseF16SsmStage32KernelILi256ELi128ELi1ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT8_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate_boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_124SsmStage32BoundaryKernelEPKfS4_S4_Pfjjj', 'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_127DenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT8_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE'}, 'expected_image_sha256': {'expected-candidate.hsaco': 'bcc1589dced37a7bf4f69b690884aa8b52e14a9f4360813d28f8cf1f2c5570d5', 'expected-parent.hsaco': 'a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242'}, 'installed_files': [{'bytes': 12020760, 'path': '/usr/bin/cmake', 'sha256': '8a0d109053a767de42872c666bfbf637b4214b69bc91a3f1e5c01ad6904c100e'}, {'bytes': 415928, 'path': '/usr/bin/ninja', 'sha256': 'f1c4d25e6f5719c2596c5996c37e838f9d0460b93f4d34baa1a61d90eaee14a2'}, {'bytes': 2459264, 'path': '/usr/bin/c++', 'sha256': 'ec99e5202f3f819997a480cb3cbc95505e07213be0ffe6a51f8900b91a5b716a'}, {'bytes': 2455168, 'path': '/usr/bin/cc', 'sha256': 'c348a945846fa0e76c17c4df61f326b5323b5b527f432abb1f1f5ed787e2e68a'}, {'bytes': 55792, 'path': '/usr/bin/ar', 'sha256': '0c1aceed56dde02eeed19228a4ba712f5e5d571bc7efb84f94960dd191b66656'}, {'bytes': 169528, 'path': '/usr/bin/objcopy', 'sha256': 'f14a0ba11dac314e7a04a47faf7729c2be10ab91e4bb1337fb5415c5e8303d01'}, {'bytes': 48560, 'path': '/usr/bin/nm', 'sha256': 'ec0bfb75038561afe044cd9667a303e16a24cba6d15ca4dc331dad3b8d501b9b'}, {'bytes': 178158016, 'path': '/opt/rocm/llvm/bin/clang++', 'sha256': '4fe3d39c0f2cf06ff4dee0635db82000ab1a2ee5a8f1547eaac8d9bf4710f525'}, {'bytes': 10092192, 'path': '/opt/rocm/llvm/bin/llvm-readelf', 'sha256': 'e9da690c1e0317ca39934edbe88424ddfeca916feff9f225fe5e5ca9a83c053a'}, {'bytes': 28625040, 'path': '/opt/rocm/lib/libamdhip64.so', 'sha256': '4472e429b1ebae2a7230cf77ab591fffa20d91e5d1a0405daaae1c438b18f7ea'}, {'bytes': 4570184, 'path': '/opt/rocm/lib/libhsa-runtime64.so', 'sha256': '0da170e0171beaa5cccbe8221a9f772121c7a51d27773a36cc3a07fb4fb37265'}, {'bytes': 697536, 'path': '/opt/rocm/lib/libhipblas.so', 'sha256': '97c880fd351c3fee31c867bf7303e894377f3d31a11b6ce83f8cea83d4f9d85f'}, {'bytes': 66299912, 'path': '/opt/rocm/lib/libhipblaslt.so', 'sha256': 'b968e32e8ad22b1812c2b1502b5eddb0fdabf5fead95b5fd447a8cf0e208bff3'}, {'bytes': 287095592, 'path': '/opt/rocm/lib/librocblas.so', 'sha256': '9f1f808ac10d3aed67d2893ad83a840311362db6b25d0eacdb3c7fcc60923c9b'}, {'bytes': 6954536, 'path': '/usr/lib/libcrypto.so', 'sha256': '7cbcdaf70b12a69ef8518188e62a0c2cb46838c01f42c002d09625a4eb07c2e2'}, {'bytes': 1054232, 'path': '/usr/lib/libcurl.so', 'sha256': '32a37411a15ae3a38bac69eb9afb043aa8d4b7a432f97062f26aa0da57289241'}, {'bytes': 4024880, 'path': '/usr/lib/libicui18n.so', 'sha256': '0cf36e645e153271fce2ec1affd463b3535cad4e0c05298a0620aa4b197e6022'}, {'bytes': 2451504, 'path': '/usr/lib/libicuuc.so', 'sha256': '874d8a44bf66f6a8c30c94d5e3f4f2f7fe1c4483ef0bc660a77d86d74bc9fd27'}, {'bytes': 686104, 'path': '/usr/lib/libjpeg.so', 'sha256': 'd6cd94abf2b7a9aa59a0e056c83bbfdf8900fbf7101bfba8ea0ee1ca45958665'}, {'bytes': 92472, 'path': '/usr/lib/libjson-c.so', 'sha256': '9bc832bf8224aea4e161865d4f9ec24de3774eb07e15a984c84336dd8535982e'}, {'bytes': 75648, 'path': '/usr/lib/libllhttp.so', 'sha256': '6bd93e9b4d2edc3b034937705325619cb9c7ea09d6387c396284725fdd93d450'}, {'bytes': 362520, 'path': '/usr/lib/libpng.so', 'sha256': 'c7ba08766ef5799ea23464a0aa377559630f925dffaac8affb83c77620668222'}, {'bytes': 239776, 'path': '/usr/lib/libz.so', 'sha256': '2a252a45a28d93ca2e6a7d2662f6cef5cfa666c9da2f8cfbc90bc521c45a03c5'}, {'bytes': 1439688, 'path': '/usr/lib/libzstd.so', 'sha256': 'c60355be9fecd6434fdf19b824d4fd6758191e19277fd8618f0e255196384e53'}, {'bytes': 26816096, 'path': '/opt/rocm/llvm/bin/llvm-objdump', 'sha256': '8d1c2f0df92e192df9283295ec0acaf16e3a22c8ec7d77979b62fa054ab38f62'}], 'fixed_environment': {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}, 'CPU_review_requires': ['numpy'], 'model_inference': False, 'quality_assessed': False, 'performance_assessed': False, 'operator_performance_planned': True, 'production_default_changed': False, 'MTP_optimization_paused': True, 'min_disk_free_bytes': 12884901888, 'min_memory_available_kib': 16777216, 'runtime_min_memory_available_kib': 8388608, 'fixture_names': ['fixture-numerical'], 'preflight_identities': {'fixture-numerical': {'full_kernel_ABI': True, 'model_inference': False, 'native_tail_cases_separate': True, 'operator': 'ssm-stage32', 'performance_assessed': False, 'rows': 2048, 'synthetic': True, 'target': 'gfx1151'}}, 'child_plans': {'numerical': {'array_encoding': 'interleaved-16k-v1', 'cases': ['fixture'], 'comparison_id': 1, 'function_symbols': {'boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_121SsmConvBoundaryKernelEPKfS4_S4_Pfjjj', 'candidate': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_124DenseF16SsmStage32KernelILi256ELi128ELi1ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT8_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE', 'candidate_boundary': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_124SsmStage32BoundaryKernelEPKfS4_S4_Pfjjj', 'parent': '_ZN3lie8qwen_hip14f16_projection12_GLOBAL__N_127DenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1ELb0ELb0ELb0ELb0ELb0ELb0EEEvPKvPK6__halfPfmmmPKNSt11conditionalIXT8_EfS6_E4typeEPS6_PvPKfS9_NS2_25AttentionProjectionOutputE'}, 'loaded_images': {'candidate': {'bytes': 185240, 'sha256': 'bcc1589dced37a7bf4f69b690884aa8b52e14a9f4360813d28f8cf1f2c5570d5'}, 'parent': {'bytes': 2303728, 'sha256': 'a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242'}}, 'operator_performance_planned': True, 'performance_assessed': False, 'schema': 'synapse-lie.ssm-stage32-component.v1', 'staged_sha256': {}}}, 'child_plan_sha256': {'numerical': '2bbb43b23411e64bec3891037ea46998ebb5108b5c2f63ba5f2163d2a3deb914'}, 'case_image_files': {'candidate': 'expected-candidate.hsaco', 'parent': 'expected-parent.hsaco'}}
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
