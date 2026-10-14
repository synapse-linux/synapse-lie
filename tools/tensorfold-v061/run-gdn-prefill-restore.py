# SPDX-License-Identifier: MIT
"""Restore/qualify the complete v0.6.1 prefill in the selected native model build.

Exact original front/prefill/back bytes, guards and capture; no full-model or
performance acceptance until the separate source/binary-bound model campaign.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import time

p = argparse.ArgumentParser(description=__doc__)
for key in ("capsule", "attempt"):
    p.add_argument("--" + key, required=True)
a = p.parse_args()
for value in (a.capsule, a.attempt):
    if not value or value in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-." for c in value):
        p.error("Expected one owned directory name")
ROOT = Path("/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark")
CAP = ROOT / "capsules" / a.capsule
BASE = ROOT / "capsules/801f56ba21ff5eba"
SOURCE = ROOT / "builds/native-deferred-flow-qualification-r2/source"
QUALIFIED = ROOT / "builds/native-deferred-flow-qualification-r2/cuda"
OUT = ROOT / "evidence" / a.attempt
BUILD = ROOT / "builds" / a.attempt
COMPILED = BUILD / "source"
CUDA = BUILD / "cuda"
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


o = module("gdn_prefill_restore_observer", SOURCE / "tools/spark-run.py")
r = module("gdn_prefill_restore_runner", SOURCE / "tools/spark-container.py")
fd = os.open(ROOT / "coordination/gpu.lock", os.O_RDWR | os.O_NOFOLLOW)
record = {"started_ns": time.time_ns(), "supervisor": o.identity(os.getpid()), "capsule": str(CAP),
          "scope": "Fresh selected-native full-source build; original front/prefill/back byte and guard/capture/sanitizer comparison",
          "production_model_selection": False, "production_files_changed": 0, "gpu_numerical_run": True,
          "numerical_qualified": False, "complete_conversion_accepted": False,
          "exit_code": 125, "errors": [], "arms": []}
before = None
gate = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record["lease"] = o.check_lease(fd, ROOT / "coordination/gpu.lock")
    if (record["lease"]["device"], record["lease"]["inode"]) != (66306, 35395086):
        raise RuntimeError("Persistent lease identity changed")
    for source in (CAP, BASE, SOURCE):
        manifest = json.loads((source / "source-manifest.json").read_text())
        for name, expected in manifest.items():
            if digest(source / name) != expected:
                raise RuntimeError("Immutable source changed: " + name)
        record.setdefault("source_files_verified", {})[str(source)] = len(manifest)
    gate = json.loads((ROOT / "evidence/native-deferred-flow-qualification-r2/result.json").read_text())
    if gate["exit_code"] or len(gate["arms"]) != 28 or any(x["exit_code"] for x in gate["arms"]):
        raise RuntimeError("Preceding qualification is incomplete")
    expected_manifest = "abea718ee917b778c9642928a9c05b54f1da05be9bc91a4c6b84dd308e483c12"
    if gate["compiled_source"] != str(SOURCE) or gate["compiled_source_manifest_sha256"] != expected_manifest or digest(SOURCE / "source-manifest.json") != expected_manifest:
        raise RuntimeError("Frozen source identity differs")
    if gate["production_files_verified"] != 200 or len(gate["artifacts_sha256"]) != 9:
        raise RuntimeError("Preceding production scope differs")
    for name, expected in gate["artifacts_sha256"].items():
        if digest(QUALIFIED / name) != expected:
            raise RuntimeError("Qualified artifact changed: " + name)
    record["qualified_artifacts_sha256"] = gate["artifacts_sha256"]
    record["qualified_source_manifest_sha256"] = expected_manifest
    if o.reference_processes():
        raise RuntimeError("Reference is active")
    before = json.loads(o.query(["docker", "inspect", o.REFERENCE_CONTAINER]))[0]
    save("reference-before.json", before)
    if before["State"]["Running"] or before["State"]["Pid"]:
        raise RuntimeError("Reference must remain stopped")
    if o.query(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]).strip():
        raise RuntimeError("GPU is occupied")
    free = os.statvfs(ROOT)
    record["free_disk_bytes_before"] = free.f_bavail * free.f_frsize
    if record["free_disk_bytes_before"] < 12 * 1024**3:
        raise RuntimeError("Insufficient persistent build space")
    BUILD.mkdir(exist_ok=False)
    shutil.copytree(SOURCE, COMPILED)
    manifest = json.loads((SOURCE / 'source-manifest.json').read_text())
    original = dict(manifest)
    for name, h in json.loads((CAP / 'source-manifest.json').read_text()).items():
        target=COMPILED/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((CAP/name).read_bytes());manifest[name]=h
    runtime=lambda names:sorted(n for n in names if n.startswith(('src/','include/','kernels/')) or n in ('CMakeLists.txt','tools/cuda-bench.c'))
    changed=[n for n in runtime(original) if original[n]!=manifest[n]]
    if changed!=['kernels/cuda/gdn_prefill.cu'] or len(runtime(manifest))!=200:
        raise RuntimeError('Selected runtime change exceeds complete original prefill restoration')
    if original['kernels/cuda/gdn_prefill.cu']!='0bd14e578e60fc798cae9f7ca636a05bc15221fc649d7e7b31d9c78f0ae79c82':
        raise RuntimeError('Preceding selected prefill differs')
    (COMPILED/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    record.update(compiled_source=str(COMPILED),compiled_source_manifest_sha256=digest(COMPILED/'source-manifest.json'),
                  production_files_verified=200,runtime_changes=changed,original_prefetch_complete=True,
                  reactive_runtime_preserved=True,compiled_native_prefill_selected=True,complete_model_qualified=False,performance_accepted=False)
    mounts = [(str(x), str(x), False) for x in (CAP, BASE, SOURCE, QUALIFIED, COMPILED)] + [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {"LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TENSORFOLD_NO_UPDATE_CHECK": "1",
           "TORCH_EXTENSIONS_DIR": str(BUILD / "cache/torch"), "TRITON_CACHE_DIR": str(BUILD / "cache/triton"),
           "MAX_JOBS": "2", "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
    body = """import json, subprocess, sys
from pathlib import Path
source=Path(SOURCE_VALUE); build=Path(BUILD_VALUE); cuda=Path(CUDA_VALUE)
commands=[['cmake','-S',str(source),'-B',str(cuda),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark',
           '-DLIE_CUDA_KERNELS=ON','-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
 ['cmake','--build',str(cuda),'--parallel','2','--target','synapse-lie-bench','test-cuda-qwen-graph','test-cuda-layer-guards']]
for sanitized in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else []
 suffix='asan' if sanitized else 'ordinary'
 commands.append(['cc','-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror',*flags,
   '-I'+str(source/'include'),'-I/usr/local/cuda/include',str(source/'tests/cuda_gdn_prefill_equal_input.c'),
   '-L'+str(cuda),'-llie_cuda_gdn','-llie_cuda_gdn_contract','-L/usr/local/cuda/lib64','-lcudart','-lstdc++','-lm',
   '-Wl,-rpath,/usr/local/cuda/lib64','-o',str(build/('equal-input-'+suffix))])
for argv in commands:
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code: sys.exit(code)
""".replace('SOURCE_VALUE',repr(str(COMPILED))).replace('BUILD_VALUE',repr(str(BUILD))).replace('CUDA_VALUE',repr(str(CUDA)))

    def arm(name, argv, gpu=False, expected=0):
        proof = OUT / name
        proof.mkdir()
        record["arms"].append({"name": name, "argv": argv})
        save("result.json", record)
        code = r.run(ROOT, SOURCE, proof, argv, mounts=mounts, env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=""), gpu=gpu,
                     budget_mib=8192, timeout=7200 if name=="native-build" else 3600, lease_fd=fd,
                     thermal_profile="fan-controller-firmware-margin-v1")
        record["arms"][-1]["exit_code"] = code
        save("result.json", record)
        if code!=expected:
            raise RuntimeError("Prefill restoration qualification failed: " + name)

    arm('native-build',['python3','-B','-c',body])
    record['artifacts_sha256']={name:digest(CUDA/name) for name in ('synapse-lie-bench','test-cuda-qwen-graph','test-cuda-layer-guards','liblie_cuda_gdn.a')}
    record['diagnostic_artifacts_sha256']={name:digest(BUILD/name) for name in ('equal-input-ordinary','equal-input-asan')}
    fixtures=OUT/'original-fixtures';native=OUT/'native-fields';native.mkdir()
    arm('unchanged-original',['python3','-B',str(CAP/'tools/tensorfold-v061/probe-gdn-prefill.py'),
        '--original-root',str(BASE),'--output',str(fixtures)],True)
    report=json.loads((fixtures/'result.json').read_text())
    if report['exit_code'] or report['case_count']!=24 or len(report['cases'])!=24:
        raise RuntimeError('Original prefill coverage differs')
    record['original_report_sha256']=digest(fixtures/'result.json')
    command=[str(BUILD/'equal-input-ordinary'),str(fixtures)]
    arm('comparison-negative',command+['--corrupt-expected'],True,99)
    arm('equal-input-ordinary',command+[str(native)],True)
    arm('equal-input-asan',[str(BUILD/'equal-input-asan'),str(fixtures)],True)
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        arm('equal-input-'+tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99']+command,True)
    record['actual_controls']={}
    for suffix in ('ordinary','asan','memcheck','initcheck','racecheck','synccheck'):
        log=OUT/('equal-input-'+suffix)/'command.log'
        rows=[json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases=[x for x in rows if 'case' in x];done=[x for x in rows if 'exit_code' in x]
        if len(cases)!=24 or {x['case'] for x in cases}!=set(range(24)) or any(not x['all_bytes_exact'] or x['passes']!=10 for x in cases):
            raise RuntimeError('Actual prefill control coverage differs')
        if len(done)!=1 or done[0]['exit_code'] or done[0]['cases']!=24 or done[0]['passes']!=240:
            raise RuntimeError('Actual prefill completion differs')
        record['actual_controls'][suffix]=dict(done[0],command_log_sha256=digest(log))
    arm('synthetic-model-graph',[str(CUDA/'test-cuda-qwen-graph'),'33','1','1'],True)
    arm('cross-layer-guards',[str(CUDA/'test-cuda-layer-guards')],True)
    record['native_field_manifest']={}
    for item in report['cases']:
        name='case-'+str(item['index']).zfill(3)+'-native.bin'
        path=native/name;expected=fixtures/name.replace('-native.bin','-original.bin')
        if path.read_bytes()!=expected.read_bytes() or path.stat().st_size!=item['expected_bytes'] or digest(path)!=item['sha256']:
            raise RuntimeError('Actual original/native prefill bytes differ')
        record['native_field_manifest'][name]={'bytes':path.stat().st_size,'sha256':digest(path)}
    for name,item in report['fixture_manifest'].items():
        if digest(fixtures/name)!=item['sha256'] or (fixtures/name).stat().st_size!=item['bytes']:
            raise RuntimeError('Original prefill witness changed')
    record.update(operator_cases_exact=24,operator_numerical_qualified=True,fixture_files_verified=len(report['fixture_manifest']),exit_code=0)
except BaseException as error:
    record["errors"].append({"type": type(error).__name__, "message": str(error)})
finally:
    try:
        o.check_lease(fd, ROOT / "coordination/gpu.lock")
        after = json.loads(o.query(["docker", "inspect", o.REFERENCE_CONTAINER]))[0]
        save("reference-after.json", after)
        if after["State"]["Running"] or after["State"]["Pid"]:
            raise RuntimeError("Reference state changed")
        if before:
            for key in ("Config", "HostConfig", "Image", "Id"):
                if before[key] != after[key]:
                    raise RuntimeError("Reference configuration changed: " + key)
            canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(",", ":")) for x in xs)
            if canon(before["Mounts"]) != canon(after["Mounts"]):
                raise RuntimeError("Reference mounts changed")
        for source in (CAP, BASE, SOURCE):
            for name, expected in json.loads((source / "source-manifest.json").read_text()).items():
                if digest(source / name) != expected:
                    raise RuntimeError("Immutable source changed after build: " + name)
        if gate:
            for name, expected in gate["artifacts_sha256"].items():
                if digest(QUALIFIED / name) != expected:
                    raise RuntimeError("Qualified artifact changed after build: " + name)
        for name, expected in record.get("candidate_artifacts_sha256", {}).items():
            if digest(BUILD / name) != expected:
                raise RuntimeError("Candidate artifact changed after build: " + name)
        if (COMPILED/'source-manifest.json').exists():
            if digest(COMPILED/'source-manifest.json')!=record['compiled_source_manifest_sha256']:
                raise RuntimeError('New compiled source manifest changed')
            for name,h in json.loads((COMPILED/'source-manifest.json').read_text()).items():
                if digest(COMPILED/name)!=h:raise RuntimeError('New compiled source changed: '+name)
        for name,h in record.get('artifacts_sha256',{}).items():
            if digest(CUDA/name)!=h:raise RuntimeError('New native artifact changed: '+name)
        for name,h in record.get('diagnostic_artifacts_sha256',{}).items():
            if digest(BUILD/name)!=h:raise RuntimeError('Diagnostic artifact changed: '+name)
        if o.query(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]).strip():
            raise RuntimeError("GPU clients remain")
        record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                      reference_configuration_preserved=True, gpu_free=True)
    except BaseException as error:
        record["errors"].append({"phase": "postflight", "type": type(error).__name__, "message": str(error)})
        record["exit_code"] = 125
    record["ended_ns"] = time.time_ns()
    save("result.json", record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record["exit_code"])
