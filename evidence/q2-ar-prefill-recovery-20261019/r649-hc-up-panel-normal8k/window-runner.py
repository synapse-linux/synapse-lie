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
    if set(expected) != {'expected-panel-view.hsaco', 'reference-frontiers.json', 'expected-native-view.hsaco', 'qwen-candidate', 'tokens.json', 'expected-panel-deferred.hsaco', 'review.py', 'storage-inspect.py', 'created-storage.json', 'hc-inventory.py', 'expected-native-deferred.hsaco', 'binding.json', 'expected-hc-inventory.json', 'qwen-control', 'expected-pack.hsaco', 'walk-review.py', 'profile-review.py', 'window_progress.py', 'core-case.py'}:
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
 return [{'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'profile-control-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'profile-candidate-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'control-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'candidate-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}]



def validate_preflight(info,p,name):
    if name not in ('qwen-control','qwen-candidate')or info!=p['expected_build_info'][name]:
        raise RuntimeError('masked model identity differs')


def validate_scope(p,root,method_only=False):
    def equal(a,b):
        if type(a)is not type(b):return False
        if isinstance(a,dict):return set(a)==set(b)and all(equal(a[k],b[k])for k in a)
        if isinstance(a,list):return len(a)==len(b)and all(equal(x,y)for x,y in zip(a,b))
        return a==b
    fixed = {'MTP_optimization_paused': True, 'allow_prior_mutation': False, 'authorization': 'Standing user authorization for all necessary .157 tests and CPU100C. Five-FD/GLM-off waivers remain leases=[]/owner-waived-five-fds; no waived-lock claim. Fresh boot/registry/KFD/model/storage/CPU gates, bounded owned groups, collection/hash/independent review/replay/strong closure/release/external retirement remain mandatory. No remote build/install/tuning/foreign cleanup/model mutation or future grant.', 'backing': None, 'base_acceptance_receipt': 'docs/development/validation/qwen-hc-up-panel-model256k-r647-2026-10-31.json', 'base_preparation_receipt': 'evidence/q2-ar-prefill-recovery-20261019/r648-hc-up-panel-normal-preparation/build-receipt.json', 'binary_or_kernel_rebuilt': True, 'binary_source_sha256_at_build': {'include/lie/gpu_weight_mirror_owner.h': 'daec6cc5ca0261946912435ae39602f78825f34a185cb3f065e1eae2bab78584', 'include/lie/gpu_weight_mirror_budget.h': '6c577a8111ec107b6d402d574f7fd8b56c8db18a230419976303dab353aeea8b', 'include/lie/qwen_q2_panel_owner.h': '696dd8e35de6c227d60b3c10c106a043c2b5c8fa0f213a999701fde0613178d3', 'include/lie/qwen_q2_panel_model.h': 'f37b62808a73098b6fc073ad20ac042c2625688a6922dd923dfa06d221355615', 'include/lie/qwen_hc_up_panel_model.h': 'e5ebed76be77ec3bfd62b341f244713d9303c9b1b159b4c5686ad5f9996f68e3', 'adapters/hip/qwen-hc-up-panel-model.inc': '213c7b0a12f6a1f2a0bc4a9e0e68d088817130139986aaac9d4ad9548115c2fe', 'adapters/hip/qwen-hc-up-panel-executor.inc': 'c40250149c6e1f2b0db15a92bacc9807b0b1cdf686dca53a01dc61edd68a731f', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/engine.cpp': 'c2c60c8bfb0e1662c057ed8a1fcf13d8b203330545b59f6cb190738bf02ac51a', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp': 'b701dc80839cb4e743be689cf2c4c0631a1871a011b23f810c1a661265977cc9', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp': '655f501ea7dd689ffdc914dce2a1771b3912956adc2e79d22b1b28bb39babade', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/executor.cpp': '61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/executor.hpp': 'f6be376af628974700f76a2725d7996a413f68b0e731e71af8123dccf8f6da11', 'src/models/qwen_hc_up_panel_model.c': 'db55a3a73b2245a89459f36d5d983d788aac1c7871f1e39aef070877eba6ae8d', 'src/gpu_weight_mirror_owner.c': '984727b8e2c53e43ed49b3a6b8a2c920893d1d5d01a71bdb75f46b68fa6798e9', 'src/gpu_weight_mirror_budget.c': '2d8bfca5038b09b62351c7b4c1a354a82bba05617b6e1c52a0e75ea6fe131014', 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json': '56e9aaca885a5a476bd5479605881eaa09afd869b74447c09e7dbe777bbd3e76', 'cmake/qwen-hc-up-panel-delivery.cmake': '1cdd104365dbfa74b4c9a5809d068f9151839489467d3be85c5459ce77b3836e', 'cmake/gufo-runtime/CMakeLists.txt': '5a2b7f3746340005bbc1d816293c881d45711b77bee5e04d090f35c734e4e118', 'cmake/qwen-matrix.cmake': 'f8a17679f90c07736a0e373046ad669342a512057fe3d63e6c2542498cb2fe8b', 'cmake/provider/Source.cmake': '3e5d22d9c02d5de35bce31747dd27aa1e7df1e3d7dc5bf7dd4b311ca73fa0ca0', 'CMakeLists.txt': 'f913e7e9aa6284aeb19fd0ccd4b13cebc0b9ce17f86ffa8b167d647dc8a8bdfd', 'tests/test_hc_up_panel_build_binding.py': '2f11aa6b37ed3125cec462570f41a1ace7cb85c3894d49551e5e8b7291e3fd13', 'tests/qwen_hc_up_panel_delivery_policy.cmake': '93ce15e6e61b664ec5fd82831d9755dd1bc71967e9a898ccff310831ef0d2bc9', 'third_party/gufo/qwen-hc-up-panel-delivery.json': 'ad69c7653e2f9fa85cfcd14039f61c72d10fd52c7c587aba6c127778fdd9d627', 'evidence/q2-ar-prefill-recovery-20261019/r648-hc-up-panel-normal-preparation/check-source-variant.cmake': '144c8030c570ec7a46ce59038dd39fdb3212d7754e9b6b4b214f9a35475df987', 'evidence/q2-ar-prefill-recovery-20261019/r648-hc-up-panel-normal-preparation/verify-preparation.py': '2dda2e2a0374aa93eaad30583e905adce1dd2b74dabd02d76451ff799cdee8b3'}, 'boot_id': 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597', 'build_receipt_sha256': '4f5d298db6b98bba9cab20899664b992316f217f1016d87af9257bdc8bb02d3f', 'candidate_binary_sha256': 'b3fd9b2f73dcff76139f1dafc1ac2ecf548e03e9fb4d67f9f134b3bf8a26f794', 'candidate_hc_kernels': {'deferred': 'lie::qwen_hip::hc::HcMixDeferredPanelKernel(void const*, __half const*, float*, unsigned long, unsigned long, unsigned long, float const*, __half*, void*, float const*, float const*)', 'view': 'void lie::qwen_hip::f16_projection::HcQ8NormViewPanelMix<256, 128, 1, 4, 2, 8, true, false, false, true, true, false, false, false>(void const*, __half const*, float*, unsigned long, float const*, __half*, void*, float const*, float const*)'}, 'candidate_is_normal_default': True, 'candidate_requires_no_base_hc_override': True, 'candidate_requires_no_indexer_override': True, 'case_seconds': {'candidate-a': 300, 'candidate-b': 300, 'candidate-warmup': 300, 'control-a': 300, 'control-b': 300, 'control-warmup': 300, 'profile-candidate-8192': 180, 'profile-control-8192': 180}, 'case_specs': [{'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'profile-control-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'profile-candidate-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'control-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'candidate-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}], 'cases': ['profile-control-8192', 'profile-candidate-8192', 'control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b'], 'chunk': 2048, 'comparison_has_explicit_observer_gap': False, 'complete_loaded_module_inventory_proven': False, 'complete_model_overhead_included': True, 'component_verification_sha256': 'd719e82384e3e7b529e7c4b6c9dadfd67cf956350f8ef7b0b34929af77e99f5b', 'context': 262273, 'control_binary_sha256': '32f8576a5f00830633de4c5d3aa838a6d23e01ae64fc15684e51ae87d78caf93', 'control_hip_fatbin_sha256': '0318ba0f22744c83609e6da997aa5a62ce21179fd7dd5e43bc708909dade7df8', 'control_is_saved_selected_R627': True, 'cpu_limit_mc': 100000, 'current_source_sha256': {'include/lie/gpu_weight_mirror_owner.h': 'daec6cc5ca0261946912435ae39602f78825f34a185cb3f065e1eae2bab78584', 'include/lie/gpu_weight_mirror_budget.h': '6c577a8111ec107b6d402d574f7fd8b56c8db18a230419976303dab353aeea8b', 'include/lie/qwen_q2_panel_owner.h': '696dd8e35de6c227d60b3c10c106a043c2b5c8fa0f213a999701fde0613178d3', 'include/lie/qwen_q2_panel_model.h': 'f37b62808a73098b6fc073ad20ac042c2625688a6922dd923dfa06d221355615', 'include/lie/qwen_hc_up_panel_model.h': 'e5ebed76be77ec3bfd62b341f244713d9303c9b1b159b4c5686ad5f9996f68e3', 'adapters/hip/qwen-hc-up-panel-model.inc': '213c7b0a12f6a1f2a0bc4a9e0e68d088817130139986aaac9d4ad9548115c2fe', 'adapters/hip/qwen-hc-up-panel-executor.inc': 'c40250149c6e1f2b0db15a92bacc9807b0b1cdf686dca53a01dc61edd68a731f', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/engine.cpp': 'c2c60c8bfb0e1662c057ed8a1fcf13d8b203330545b59f6cb190738bf02ac51a', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp': 'b701dc80839cb4e743be689cf2c4c0631a1871a011b23f810c1a661265977cc9', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp': '655f501ea7dd689ffdc914dce2a1771b3912956adc2e79d22b1b28bb39babade', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/executor.cpp': '61c3606d9920b7af46729289b73f22898f57bfcbda8ecf211c203c7e0037dbd7', 'build/hc-up-panel-normal-r648/source/src/models/qwen38_flash_next/kernels/rocm/executor.hpp': 'f6be376af628974700f76a2725d7996a413f68b0e731e71af8123dccf8f6da11', 'src/models/qwen_hc_up_panel_model.c': 'db55a3a73b2245a89459f36d5d983d788aac1c7871f1e39aef070877eba6ae8d', 'src/gpu_weight_mirror_owner.c': '984727b8e2c53e43ed49b3a6b8a2c920893d1d5d01a71bdb75f46b68fa6798e9', 'src/gpu_weight_mirror_budget.c': '2d8bfca5038b09b62351c7b4c1a354a82bba05617b6e1c52a0e75ea6fe131014', 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json': '56e9aaca885a5a476bd5479605881eaa09afd869b74447c09e7dbe777bbd3e76', 'cmake/qwen-hc-up-panel-delivery.cmake': '1cdd104365dbfa74b4c9a5809d068f9151839489467d3be85c5459ce77b3836e', 'cmake/gufo-runtime/CMakeLists.txt': '5a2b7f3746340005bbc1d816293c881d45711b77bee5e04d090f35c734e4e118', 'cmake/qwen-matrix.cmake': 'f8a17679f90c07736a0e373046ad669342a512057fe3d63e6c2542498cb2fe8b', 'cmake/provider/Source.cmake': '3e5d22d9c02d5de35bce31747dd27aa1e7df1e3d7dc5bf7dd4b311ca73fa0ca0', 'CMakeLists.txt': 'f913e7e9aa6284aeb19fd0ccd4b13cebc0b9ce17f86ffa8b167d647dc8a8bdfd', 'tests/test_hc_up_panel_build_binding.py': '2f11aa6b37ed3125cec462570f41a1ace7cb85c3894d49551e5e8b7291e3fd13', 'tests/qwen_hc_up_panel_delivery_policy.cmake': '93ce15e6e61b664ec5fd82831d9755dd1bc71967e9a898ccff310831ef0d2bc9', 'third_party/gufo/qwen-hc-up-panel-delivery.json': 'ad69c7653e2f9fa85cfcd14039f61c72d10fd52c7c587aba6c127778fdd9d627', 'evidence/q2-ar-prefill-recovery-20261019/r648-hc-up-panel-normal-preparation/check-source-variant.cmake': '144c8030c570ec7a46ce59038dd39fdb3212d7754e9b6b4b214f9a35475df987', 'evidence/q2-ar-prefill-recovery-20261019/r648-hc-up-panel-normal-preparation/verify-preparation.py': '2dda2e2a0374aa93eaad30583e905adce1dd2b74dabd02d76451ff799cdee8b3'}, 'depths': [2048, 4096, 6144, 8192], 'execute_case_indices': [0, 1, 2, 3, 4, 5, 6, 7], 'expected_build_info': {'qwen-control': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}, 'qwen-candidate': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'auto', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'ram', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'cohort_kind': 'independent-users', 'context_capacity': 4096, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'stop', 'event': 'identity', 'execution': 'shared-reactive-core', 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'live_session_cache': True, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefix_cache_bytes': None, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 3, 'rope_scaling': 'native', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'suite': 'core', 'synthetic': False, 'users': 1, 'vision_model': '', 'warmups': 0}}, 'expected_event_counts': {'complete': 1, 'core_ready': 1, 'identity': 1, 'input': 4, 'job': 4, 'kernel_dispatch': 1, 'sample': 4, 'walk_point': 4}, 'expected_hc_dispatch_counts': {'deferred_per_chunk': 46, 'view_per_chunk': 48, 'chunks_per_profile': 4, 'packs_per_model': {'OFF': 0, 'ON': 96}}, 'expected_hc_inventory': {'passed': True, 'metadata_only': True, 'GPU_used': False, 'tensor_payload_read': False, 'source_stat': {'device': 52, 'inode': 3116203, 'bytes': 147207127040, 'mtime_ns': 1789830972390000000, 'ctime_ns': 1790245042601989314}, 'metadata_header_end': 11025350, 'data_offset': 11025376, 'actual_source_slots': 96, 'original_type': 'F16', 'original_bytes': 629145600, 'mirror_bytes': 629145600, 'tensor_metadata_sha256': '5bd8441dbebdff96f830f108777cbdc92ace4281c0f8aa1e92062d45a6e51bdf', 'tensors': [{'name': 'blk.0.hc_attn_up.weight', 'layer': 0, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 1966571520, 'source_file_offset': 1977596896}, {'name': 'blk.0.hc_ffn_up.weight', 'layer': 0, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 1979801600, 'source_file_offset': 1990826976}, {'name': 'blk.1.hc_attn_up.weight', 'layer': 1, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 2828770176, 'source_file_offset': 2839795552}, {'name': 'blk.1.hc_ffn_up.weight', 'layer': 1, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 2842000256, 'source_file_offset': 2853025632}, {'name': 'blk.2.hc_attn_up.weight', 'layer': 2, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 3726071552, 'source_file_offset': 3737096928}, {'name': 'blk.2.hc_ffn_up.weight', 'layer': 2, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 3739301632, 'source_file_offset': 3750327008}, {'name': 'blk.3.hc_attn_up.weight', 'layer': 3, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 4588270208, 'source_file_offset': 4599295584}, {'name': 'blk.3.hc_ffn_up.weight', 'layer': 3, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 4601500288, 'source_file_offset': 4612525664}, {'name': 'blk.4.hc_attn_up.weight', 'layer': 4, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 5442709120, 'source_file_offset': 5453734496}, {'name': 'blk.4.hc_ffn_up.weight', 'layer': 4, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 5455939200, 'source_file_offset': 5466964576}, {'name': 'blk.5.hc_attn_up.weight', 'layer': 5, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 6304907776, 'source_file_offset': 6315933152}, {'name': 'blk.5.hc_ffn_up.weight', 'layer': 5, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 6318137856, 'source_file_offset': 6329163232}, {'name': 'blk.6.hc_attn_up.weight', 'layer': 6, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 7167106432, 'source_file_offset': 7178131808}, {'name': 'blk.6.hc_ffn_up.weight', 'layer': 6, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 7180336512, 'source_file_offset': 7191361888}, {'name': 'blk.7.hc_attn_up.weight', 'layer': 7, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 8029305088, 'source_file_offset': 8040330464}, {'name': 'blk.7.hc_ffn_up.weight', 'layer': 7, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 8042535168, 'source_file_offset': 8053560544}, {'name': 'blk.8.hc_attn_up.weight', 'layer': 8, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 8883744000, 'source_file_offset': 8894769376}, {'name': 'blk.8.hc_ffn_up.weight', 'layer': 8, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 8896974080, 'source_file_offset': 8907999456}, {'name': 'blk.9.hc_attn_up.weight', 'layer': 9, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 9745942656, 'source_file_offset': 9756968032}, {'name': 'blk.9.hc_ffn_up.weight', 'layer': 9, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 9759172736, 'source_file_offset': 9770198112}, {'name': 'blk.10.hc_attn_up.weight', 'layer': 10, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 10608141312, 'source_file_offset': 10619166688}, {'name': 'blk.10.hc_ffn_up.weight', 'layer': 10, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 10621371392, 'source_file_offset': 10632396768}, {'name': 'blk.11.hc_attn_up.weight', 'layer': 11, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 11470339968, 'source_file_offset': 11481365344}, {'name': 'blk.11.hc_ffn_up.weight', 'layer': 11, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 11483570048, 'source_file_offset': 11494595424}, {'name': 'blk.12.hc_attn_up.weight', 'layer': 12, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 12324778880, 'source_file_offset': 12335804256}, {'name': 'blk.12.hc_ffn_up.weight', 'layer': 12, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 12338008960, 'source_file_offset': 12349034336}, {'name': 'blk.13.hc_attn_up.weight', 'layer': 13, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 13186977536, 'source_file_offset': 13198002912}, {'name': 'blk.13.hc_ffn_up.weight', 'layer': 13, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 13200207616, 'source_file_offset': 13211232992}, {'name': 'blk.14.hc_attn_up.weight', 'layer': 14, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 14049176192, 'source_file_offset': 14060201568}, {'name': 'blk.14.hc_ffn_up.weight', 'layer': 14, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 14062406272, 'source_file_offset': 14073431648}, {'name': 'blk.15.hc_attn_up.weight', 'layer': 15, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 14911374848, 'source_file_offset': 14922400224}, {'name': 'blk.15.hc_ffn_up.weight', 'layer': 15, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 14924604928, 'source_file_offset': 14935630304}, {'name': 'blk.16.hc_attn_up.weight', 'layer': 16, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 15765813760, 'source_file_offset': 15776839136}, {'name': 'blk.16.hc_ffn_up.weight', 'layer': 16, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 15779043840, 'source_file_offset': 15790069216}, {'name': 'blk.17.hc_attn_up.weight', 'layer': 17, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 16628012416, 'source_file_offset': 16639037792}, {'name': 'blk.17.hc_ffn_up.weight', 'layer': 17, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 16641242496, 'source_file_offset': 16652267872}, {'name': 'blk.18.hc_attn_up.weight', 'layer': 18, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 17490211072, 'source_file_offset': 17501236448}, {'name': 'blk.18.hc_ffn_up.weight', 'layer': 18, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 17503441152, 'source_file_offset': 17514466528}, {'name': 'blk.19.hc_attn_up.weight', 'layer': 19, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 18352409728, 'source_file_offset': 18363435104}, {'name': 'blk.19.hc_ffn_up.weight', 'layer': 19, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 18365639808, 'source_file_offset': 18376665184}, {'name': 'blk.20.hc_attn_up.weight', 'layer': 20, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 19206848640, 'source_file_offset': 19217874016}, {'name': 'blk.20.hc_ffn_up.weight', 'layer': 20, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 19220078720, 'source_file_offset': 19231104096}, {'name': 'blk.21.hc_attn_up.weight', 'layer': 21, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 20069047296, 'source_file_offset': 20080072672}, {'name': 'blk.21.hc_ffn_up.weight', 'layer': 21, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 20082277376, 'source_file_offset': 20093302752}, {'name': 'blk.22.hc_attn_up.weight', 'layer': 22, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 20931245952, 'source_file_offset': 20942271328}, {'name': 'blk.22.hc_ffn_up.weight', 'layer': 22, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 20944476032, 'source_file_offset': 20955501408}, {'name': 'blk.23.hc_attn_up.weight', 'layer': 23, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 21793444608, 'source_file_offset': 21804469984}, {'name': 'blk.23.hc_ffn_up.weight', 'layer': 23, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 21806674688, 'source_file_offset': 21817700064}, {'name': 'blk.24.hc_attn_up.weight', 'layer': 24, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 22647883520, 'source_file_offset': 22658908896}, {'name': 'blk.24.hc_ffn_up.weight', 'layer': 24, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 22661113600, 'source_file_offset': 22672138976}, {'name': 'blk.25.hc_attn_up.weight', 'layer': 25, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 23510082176, 'source_file_offset': 23521107552}, {'name': 'blk.25.hc_ffn_up.weight', 'layer': 25, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 23523312256, 'source_file_offset': 23534337632}, {'name': 'blk.26.hc_attn_up.weight', 'layer': 26, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 24372280832, 'source_file_offset': 24383306208}, {'name': 'blk.26.hc_ffn_up.weight', 'layer': 26, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 24385510912, 'source_file_offset': 24396536288}, {'name': 'blk.27.hc_attn_up.weight', 'layer': 27, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 25234479488, 'source_file_offset': 25245504864}, {'name': 'blk.27.hc_ffn_up.weight', 'layer': 27, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 25247709568, 'source_file_offset': 25258734944}, {'name': 'blk.28.hc_attn_up.weight', 'layer': 28, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 26088918400, 'source_file_offset': 26099943776}, {'name': 'blk.28.hc_ffn_up.weight', 'layer': 28, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 26102148480, 'source_file_offset': 26113173856}, {'name': 'blk.29.hc_attn_up.weight', 'layer': 29, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 26951117056, 'source_file_offset': 26962142432}, {'name': 'blk.29.hc_ffn_up.weight', 'layer': 29, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 26964347136, 'source_file_offset': 26975372512}, {'name': 'blk.30.hc_attn_up.weight', 'layer': 30, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 27813315712, 'source_file_offset': 27824341088}, {'name': 'blk.30.hc_ffn_up.weight', 'layer': 30, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 27826545792, 'source_file_offset': 27837571168}, {'name': 'blk.31.hc_attn_up.weight', 'layer': 31, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 28675514368, 'source_file_offset': 28686539744}, {'name': 'blk.31.hc_ffn_up.weight', 'layer': 31, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 28688744448, 'source_file_offset': 28699769824}, {'name': 'blk.32.hc_attn_up.weight', 'layer': 32, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 29529953280, 'source_file_offset': 29540978656}, {'name': 'blk.32.hc_ffn_up.weight', 'layer': 32, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 29543183360, 'source_file_offset': 29554208736}, {'name': 'blk.33.hc_attn_up.weight', 'layer': 33, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 30392151936, 'source_file_offset': 30403177312}, {'name': 'blk.33.hc_ffn_up.weight', 'layer': 33, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 30405382016, 'source_file_offset': 30416407392}, {'name': 'blk.34.hc_attn_up.weight', 'layer': 34, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 31254350592, 'source_file_offset': 31265375968}, {'name': 'blk.34.hc_ffn_up.weight', 'layer': 34, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 31267580672, 'source_file_offset': 31278606048}, {'name': 'blk.35.hc_attn_up.weight', 'layer': 35, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 32116549248, 'source_file_offset': 32127574624}, {'name': 'blk.35.hc_ffn_up.weight', 'layer': 35, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 32129779328, 'source_file_offset': 32140804704}, {'name': 'blk.36.hc_attn_up.weight', 'layer': 36, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 32970988160, 'source_file_offset': 32982013536}, {'name': 'blk.36.hc_ffn_up.weight', 'layer': 36, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 32984218240, 'source_file_offset': 32995243616}, {'name': 'blk.37.hc_attn_up.weight', 'layer': 37, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 33833186816, 'source_file_offset': 33844212192}, {'name': 'blk.37.hc_ffn_up.weight', 'layer': 37, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 33846416896, 'source_file_offset': 33857442272}, {'name': 'blk.38.hc_attn_up.weight', 'layer': 38, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 34695385472, 'source_file_offset': 34706410848}, {'name': 'blk.38.hc_ffn_up.weight', 'layer': 38, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 34708615552, 'source_file_offset': 34719640928}, {'name': 'blk.39.hc_attn_up.weight', 'layer': 39, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 35557584128, 'source_file_offset': 35568609504}, {'name': 'blk.39.hc_ffn_up.weight', 'layer': 39, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 35570814208, 'source_file_offset': 35581839584}, {'name': 'blk.40.hc_attn_up.weight', 'layer': 40, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 36412023040, 'source_file_offset': 36423048416}, {'name': 'blk.40.hc_ffn_up.weight', 'layer': 40, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 36425253120, 'source_file_offset': 36436278496}, {'name': 'blk.41.hc_attn_up.weight', 'layer': 41, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 37274221696, 'source_file_offset': 37285247072}, {'name': 'blk.41.hc_ffn_up.weight', 'layer': 41, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 37287451776, 'source_file_offset': 37298477152}, {'name': 'blk.42.hc_attn_up.weight', 'layer': 42, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 38136420352, 'source_file_offset': 38147445728}, {'name': 'blk.42.hc_ffn_up.weight', 'layer': 42, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 38149650432, 'source_file_offset': 38160675808}, {'name': 'blk.43.hc_attn_up.weight', 'layer': 43, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 38998619008, 'source_file_offset': 39009644384}, {'name': 'blk.43.hc_ffn_up.weight', 'layer': 43, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 39011849088, 'source_file_offset': 39022874464}, {'name': 'blk.44.hc_attn_up.weight', 'layer': 44, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 39853057920, 'source_file_offset': 39864083296}, {'name': 'blk.44.hc_ffn_up.weight', 'layer': 44, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 39866288000, 'source_file_offset': 39877313376}, {'name': 'blk.45.hc_attn_up.weight', 'layer': 45, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 40715256576, 'source_file_offset': 40726281952}, {'name': 'blk.45.hc_ffn_up.weight', 'layer': 45, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 40728486656, 'source_file_offset': 40739512032}, {'name': 'blk.46.hc_attn_up.weight', 'layer': 46, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 41577455232, 'source_file_offset': 41588480608}, {'name': 'blk.46.hc_ffn_up.weight', 'layer': 46, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 41590685312, 'source_file_offset': 41601710688}, {'name': 'blk.47.hc_attn_up.weight', 'layer': 47, 'operation': 'attn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 42439653888, 'source_file_offset': 42450679264}, {'name': 'blk.47.hc_ffn_up.weight', 'layer': 47, 'operation': 'ffn', 'GGUF_type': 1, 'dimensions': [320, 10240], 'source_bytes': 6553600, 'mirror_bytes': 6553600, 'relative_offset': 42452883968, 'source_file_offset': 42463909344}], 'excluded_other_layer_HC': ['blk.48.hc_attn_up.weight', 'blk.48.hc_ffn_up.weight']}, 'expected_identity': {'build_id': 'unrecorded', 'cache_align_tokens': 2048, 'cache_budget_mode': 'off', 'cache_capture_finish': True, 'cache_cold_max_tokens': 30000, 'cache_continued_tokens': 10000, 'cache_min_tokens': 512, 'cache_policy': 'off', 'cache_retention_policy': 'ds4-time-token-byte-utility-v1', 'cache_text_prefix': True, 'cache_trim_tokens': 32, 'checkpoint_codec': 'byte-plane4-zstd1-v1', 'checkpoint_compression': True, 'checkpoint_policy': 'ds4', 'checkpoint_timing': 'capture and restore/replay excluded from new-suffix PP and TG; retained in job total and separate counters', 'cohort_kind': 'independent-users', 'context_capacity': 262273, 'ctx_max': 8192, 'ctx_start': 2048, 'dense_sampling': 'lie-c17-dense', 'diagnostics_enabled': False, 'eos_policy': 'ignore', 'event': 'identity', 'execution': 'shared-reactive-core', 'frontier_count': 4, 'generation': {'dry_allowed_length': 2, 'dry_base': 1.75, 'dry_multiplier': 0.0, 'dry_penalty_last_n': 64, 'dry_sequence_breakers': ['\n', ':', '"', '*'], 'frequency_penalty': 0.0, 'min_p': 0.0, 'presence_penalty': 0.0, 'repeat_last_n': 64, 'repeat_penalty': 1.0, 'seed': -1, 'temperature': 0.0, 'top_k': 0, 'top_p': 1.0}, 'input_kind': 'physical-tokens', 'live_session_cache': False, 'loop_detection': 'report', 'loop_max_period': 256, 'loop_min_repeats': 4, 'loop_min_tokens': 128, 'measurement_contract': 'core-corpus-walk-v2', 'mode': 'ar', 'mtp_draft_tokens_requested': 0, 'mtp_model': '', 'output_limit': 128, 'ownership': 'delegated', 'prefill_capacity': 2048, 'prefill_chunk': 2048, 'prefill_measurement': 'new physical tokens after temporary core checkpoint restore or untimed prefix replay', 'prefix_cache_bytes': 0, 'progress_interval_ms': 0, 'provider': 'gufo-embedded-f783fedb', 'reactive_probe': False, 'reasoning_budget_tokens': 0, 'reasoning_discard_history': False, 'reasoning_effort': 5, 'reasoning_mode': 'on', 'repetitions': 1, 'rope_scaling': 'yarn2', 'schema': 'synapse-lie.core-bench.v1', 'scope': 'core client submit through confirmed output; per-job executor durations overlap in batches; cache transfer timing is separate; no HTTP', 'source_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e', 'ssd_quota_bytes': 0, 'ssd_staging_bytes': 0, 'state_format': 'ds4-kvc-payload', 'steering': {'attention': 0.0, 'ffn': 0.0, 'requested': False, 'schedule': [], 'vector_budget_bytes': 16777216}, 'step_incr': 2048, 'suite': 'corpus-walk-core', 'synthetic': False, 'temporary_checkpoint_max_payload_bytes': 18446744073709551615, 'temporary_checkpoint_policy': 'snapshot-auto', 'users': 1, 'vision_model': '', 'warmups': 0}, 'expected_image': {'native-deferred': {'bytes': 1078456, 'sha256': '44911939a1f5e8c37e40a1b5b8b303c20f867c8c347dd045d976900d8bdc224f'}, 'native-view': {'bytes': 2089040, 'sha256': '3934e218c14046b2d645438e120a8272848db51c9f731daba9fcd410b3761dad'}, 'panel-deferred': {'bytes': 1143272, 'sha256': 'fe9d701bfff837488e03a04f7a286fe1e508adcc502915ca5ef4e16b01207e59'}, 'panel-view': {'bytes': 2173840, 'sha256': 'a4683554e772e661f6168e544f76ae65642e67d9aaecf7da210099001dfdb799'}, 'pack': {'bytes': 41136, 'sha256': '4228a9d7b86300f3107178f0ad307cc950cd632c4b720a79c857733be772eec6'}}, 'expected_reader_owned_bytes': 6053424, 'expected_source_storage': {'cache_inventory': {}, 'passed': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'persistent_copy_created': False, 'source_bytes': 102400491520, 'source_offset': 44806635520, 'source_stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}, 'unencoded_coverage_bytes': 102400491520}, 'fixed_environment': {'LIE_QWEN_AR_Q8_REGISTER_ROWS': '0', 'LIE_QWEN_AR_Q8_ROW_WAVES': '0', 'LIE_QWEN_AR_Q8_SHARED_INPUT': '0', 'LIE_QWEN_MTP_EXACT_DOWN': '1', 'LIE_QWEN_MTP_GROUPED_GATE': '1', 'LIE_QWEN_MTP_HC_DOWN8': '1', 'LIE_QWEN_MTP_HC_PAIR': '1', 'LIE_QWEN_MTP_ROUTER_ROWS': '1', 'LIE_QWEN_MTP_SHARED_ROWS': '1', 'LIE_QWEN_MTP_TOPK_ROWS': '1', 'LIE_QWEN_PLE_CACHE64K': '0', 'LIE_QWEN_PREFILL_OUTPUT_TILE128': '0', 'LIE_QWEN_PREFILL_Q2_STAGE4': '0', 'LIE_QWEN_PREFILL_SSM_SCHEDULE': '0', 'LIE_QWEN_PREFILL_SSM_TILE128': '0'}, 'fresh_process_warmups': 2, 'full256K_comparison_reused_from': 'R647 complete128contexts/768samples;exact same HC numerical bodies/owner. This fresh actual normal-delivery scope measures2K-8K only,not a new normal256Kcurve.', 'future_grant': False, 'hip_fatbin_sha256': '807fd389374c03ef55248097cee4b83a8de118f4936215439140236e90fa2486', 'hypothesis': 'Deliver the qualified lossless original-F16 HC panel automatically through the shared normal C17 owner, compared with the saved normal R627 product; no diagnostic feature override.', 'image_role_meanings': {'parent': 'complete deferred HC image selected by this arm', 'candidate': 'complete normalized-view image selected by this arm', 'carry': 'candidate-only raw integer packer image'}, 'input_prefix_provenance': {'GPU_used': False, 'every_previous_128K_prefix_identical': True, 'full_array_and_TG_fit_capacity': True, 'sha256': 'c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e', 'source': 'evidence/q2-ar-prefill-recovery-20261019/r267-prefill-boundary-model256k/lie-q2-prefill-boundary-model256k-20261023-r267/tokens.json', 'token_count': 262144}, 'installed_files': [{'path': '/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0', 'sha256': '20c1ebbf192ca94a8801d8cc2752021e597983d179fa00f512ab8626045c561a'}], 'isolation': 'Two normal product executables, R627 control and R648 automatic panel. Same original corpus, C1 AR/noMTP,PP2048/chunk2048/TG128,2K-8K,capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto. Two8K/TG1diagnostic profiles,two full8Kprocess warmups,four ABBAwalks. Control has0HCmirrors/packs;candidate600MiB/96packs before inference;one-time cost disclosed. All selected full images/outputs/other geometry checked.', 'label': 'lie-hc-up-panel-normal8k-20261031-r649', 'lease_policy': 'owner-waived-five-fds', 'leases': [], 'loaded_image_scope_by_arm': {'OFF': ['parent', 'candidate'], 'ON': ['parent', 'candidate', 'carry']}, 'loaded_image_sources_by_arm': {'OFF': {'parent': 'native-deferred', 'candidate': 'native-view'}, 'ON': {'parent': 'panel-deferred', 'candidate': 'panel-view', 'carry': 'pack'}}, 'loaded_module_audit_scope': 'Exact normal36/37static image inventories;two complete native HC images required in control and three panel/packer images in candidate;not a complete live-module inventory claim.', 'loaded_module_audit_sha256': 'acae05ca0a591d68c2613242f4400e1d03b5789df0ed0daf9c8a01dd5f3c3e26', 'min_disk_free_bytes': 17179869184, 'min_memory_available_kib': 16777216, 'model_assets': {'qwen': {'exists': True, 'path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'stat': {'bytes': 147207127040, 'ctime_ns': 1790245042601989314, 'device': 52, 'inode': 3116203, 'mtime_ns': 1789830972390000000}}}, 'model_path': '/home/paperboy/ds4-launcher/models/gguf/Qwen3.8-Flash-Next-Q2.gguf', 'native_hc_kernels': {'deferred': 'lie::qwen_hip::hc::HcMixDeferredNormKernel(void const*, __half const*, float*, unsigned long, unsigned long, unsigned long, float const*, __half*, void*, float const*, float const*)', 'view': 'void lie::qwen_hip::f16_projection::(anonymous namespace)::HcQ8NormViewMix<256, 128, 1, 4, 2, 8, true, false, false, true, true, false, false, false>(void const*, __half const*, float*, unsigned long, float const*, __half*, void*, float const*, float const*)'}, 'new_model_processes': 8, 'no_cache_eviction': True, 'no_feature_override': True, 'no_foreign_cleanup': True, 'no_install': True, 'no_model_hash': True, 'no_model_mutation': True, 'no_remote_build': True, 'no_tuning': True, 'normal_artifact_selection_pending': True, 'normal_cache': {'bytes': 102400491520, 'home': '/home/paperboy', 'inventory_before': {}, 'root': '/home/paperboy/.cache/synapse-lie/encoded-rows-v1', 'xdg_cache_home': ''}, 'normal_default_changed': False, 'normal_selected': 'R627', 'normal_selected_runtime_unchanged': True, 'observer_optional_after_admission': True, 'ordinary_IQ2_wide_automatic_both': True, 'output_witness': [[11, 198, 1789, 11, 198, 1789, 11, 198, 1789, 11, 248046, 198, 248045, 74455, 198, 248068, 198, 760, 1156, 682, 3106, 1092, 7701, 310, 381, 264, 16421, 47739, 4691, 277, 36412, 1414, 303, 14382, 13, 1049, 5686, 1040, 77796, 318, 20711, 908, 15174, 46013, 8, 2468, 494, 264, 45867, 2128, 11, 466, 10451, 264, 1414, 421, 682, 978, 33654, 19510, 1472, 10845, 5787, 11, 38645, 362, 4562, 11, 466, 1010, 975, 1304, 314, 20600, 13, 271, 9764, 728, 1380, 310, 22903, 1092, 411, 2493, 381, 25, 271, 16, 13, 1049, 7701, 310, 381, 14382, 1414, 11, 10451, 494, 264, 30333, 944, 466, 13263, 2128, 198, 17, 13, 2532, 513, 14619, 310, 5587, 1040, 328, 7751, 1288, 328, 217796, 35991, 1288, 328, 38, 51795, 1288, 328, 34, 526, 335], [198, 1789, 11, 198, 1789, 11, 198, 1789, 11, 198, 248046, 198, 248045, 74455, 198, 248068, 198, 760, 1156, 682, 3162, 290, 264, 1546, 1248, 11, 7132, 36412, 1414, 421, 7701, 310, 381, 47739, 466, 68097, 14382, 1414, 13, 1049, 5686, 1040, 424, 2493, 381, 494, 264, 13263, 11183, 466, 30333, 944, 303, 14382, 11, 10451, 5265, 310, 187423, 213613, 20149, 579, 328, 40, 17058, 159174, 326, 936, 72, 1, 466, 2361, 11088, 14382, 1414, 11, 2574, 14619, 310, 328, 7751, 1288, 328, 57229, 5475, 1288, 328, 7037, 451, 1288, 328, 1642, 32192, 1288, 328, 37, 66415, 1288, 328, 38, 51795, 1288, 328, 40682, 1288, 328, 1277, 1, 318, 7949, 2493, 381, 328, 1277, 1, 430, 303, 264, 3542, 69052, 681, 321, 5090, 14382, 4105, 35742, 6600, 13], [11, 198, 1789, 11, 198, 1789, 11, 198, 1789, 11, 198, 1789, 11, 248046, 198, 248045, 74455, 198, 248068, 198, 760, 1156, 682, 3162, 290, 264, 1546, 1248, 11, 7132, 36412, 1414, 421, 7701, 310, 381, 47739, 466, 68097, 14382, 1414, 13, 1049, 5686, 1040, 424, 2493, 381, 494, 264, 13263, 11183, 466, 30333, 944, 471, 10451, 2414, 5265, 310, 328, 40, 17058, 159174, 326, 936, 72, 1, 318, 760, 165286, 75587, 8, 539, 187423, 213613, 20149, 11, 2574, 14619, 310, 5587, 1040, 4179, 11, 4179, 75109, 11, 4179, 25143, 2043, 789, 11, 321, 32726, 314, 37473, 11, 44153, 11, 11342, 44153, 11, 321, 13263, 4842, 15394, 14712, 5728, 11, 44383, 193798, 22205, 6439, 78, 11, 4831, 13, 271, 760, 1414, 369, 16421, 47739, 440, 25, 198, 12], [11, 198, 11, 198, 11, 198, 248068, 271, 248069, 271, 11707, 175723, 207908, 11094, 632, 172452, 1789, 2972, 5816, 168191, 21133, 69003, 332, 296, 1789, 632, 999, 1789, 175723, 27053, 37575, 211490, 4189, 318, 2085, 9531, 216565, 328, 11816, 20026, 1414, 1, 296, 328, 6154, 73, 564, 706, 1, 303, 5862, 51507, 553, 271, 36, 55727, 632, 6, 191915, 1789, 172695, 2920, 77659, 378, 58902, 2397, 11094, 176606, 40046, 25, 271, 13962, 220, 16, 13, 235678, 1538, 179501, 1481, 198, 9, 256, 2972, 43, 286, 4144, 64700, 1900, 46652, 57627, 468, 344, 20187, 228559, 2972, 2105, 12711, 332, 318, 287, 13, 328, 2653, 298, 487, 328, 221152, 487, 328, 196982, 487, 328, 7506, 451, 487, 328, 57229, 5475, 487, 328, 267, 10465, 487, 328, 1277, 26340, 487, 328]], 'pack_kernel': 'lie::qwen_hip::hc_panel::HcUpPanelPackKernel(unsigned short const*, unsigned short*)', 'per_command_seconds': 300, 'performance_assessed': False, 'ports': [], 'private_OFF_module_residency_proven': False, 'profile_depths': [8192], 'profile_tg': 1, 'profiled': True, 'profiler_path': '/opt/rocm/bin/rocprofv3', 'profiler_sha256': 'ecae3de73277b3c095b6c2fc1368e84241ea0a664f187ec3d983a5ea056d2efc', 'qualification': {'preparation': 'R6487CPU/sanitizer tests,10CMakecases,5actual host compiles,three productlinks,full current source regeneration;37exactGPUimages;only post-measurementcapturewrapper relinked.', 'numerics': 'R644complete arrays/FP64/graphs and R646/R647original-model full outputs qualified;fresh normal full128IDstreams at each frontier and profile output checked,not task quality.', 'launch': 'Control0HCpacks and376native consumers/profile;candidate96GPU packs before firstembed then376panel consumers/profile. Zero target calls in ordinarydecode;all other geometry/counts equal.'}, 'quality_assessed': False, 'reference_is_R482_same_binary': False, 'reference_is_retained_qualified_control': True, 'reference_output_contract': 'First four hash-bound retained native vectors at identical capacity/input/checkpoint protocol;no reference timings reused and no task-quality claim.', 'registry_path': '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/eb0ad9dd-3e32-48aa-9916-c7e71fc3a597/runs.jsonl', 'retained_normal_reader_owned_bytes': 5703936, 'reuse_previous_measurements': False, 'review_seconds': 300, 'runtime_min_memory_available_kib': 16777216, 'same_binary': False, 'same_executable_path': False, 'schema': 'synapse-lie.hc-up-panel-normal8k.v1', 'selected_normal_build_unchanged': 'build/q2-ssm-lds-layout-normal-r627', 'selector': 'Automatic shared C17 normal model selection. Original F16/source/target/headroom and ordinary2048-row phase guards;no allocation/pack/query in forward. Generic/decode/MTP/vision fallback retained.', 'source_policy': 'Original Q2 GGUF and mathematical values unchanged. No payload hash,conversion,remote build,install,tuning,cleanup or MTP resumption.', 'tg': 128, 'variant_environment_by_arm': {'OFF': None, 'ON': None}, 'walk_ctx_max': 8192, 'walk_step': 2048, 'whole_seconds': 2400}
    for key,value in fixed.items():
        if not equal(p.get(key),value):raise RuntimeError('frozen scope differs: '+key)
    if root.exists():raise RuntimeError('scope already exists')
    if p.get('method_only_draft')is not method_only:raise RuntimeError('draft cannot admit')
    names = {'expected-panel-view.hsaco', 'reference-frontiers.json', 'expected-native-view.hsaco', 'qwen-candidate', 'tokens.json', 'expected-panel-deferred.hsaco', 'review.py', 'storage-inspect.py', 'created-storage.json', 'hc-inventory.py', 'expected-native-deferred.hsaco', 'binding.json', 'expected-hc-inventory.json', 'qwen-control', 'expected-pack.hsaco', 'walk-review.py', 'profile-review.py', 'window_progress.py', 'core-case.py'}
    for key in ('local_inputs','staged_sha256','staged_sizes'):
        if set(p[key])!=names:raise RuntimeError('stage inventory differs')
    for name in names:
        d=p['staged_sha256'][name]
        if type(d)is not str or len(d)!=64 or any(c not in '0123456789abcdef'for c in d):raise RuntimeError('bad stage hash')
        if type(p['staged_sizes'][name])is not int or p['staged_sizes'][name]<=0:raise RuntimeError('bad stage size')
    for name,key in [('qwen-control','control_binary_sha256'),('qwen-candidate','candidate_binary_sha256')]:
        if p['staged_sha256'][name]!=p[key]:raise RuntimeError('model binding differs')
    for role in p['expected_image']:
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
