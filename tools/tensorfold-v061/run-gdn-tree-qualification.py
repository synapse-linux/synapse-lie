# SPDX-License-Identifier: MIT
"""Qualify complete original GDN tree/replay bytes, guards and graphs on .158.

Private equal-input operators only; no model selection or performance acceptance.
Original/qualified sources, binaries and reference remain immutable.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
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
CANDIDATE = ROOT / "builds/native-gdn-tree-build-r1"
OLD_CAP = ROOT / "capsules/5d28654e6f10704b"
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


o = module("gdn_tree_qualification_observer", SOURCE / "tools/spark-run.py")
r = module("gdn_tree_qualification_runner", SOURCE / "tools/spark-container.py")
fd = os.open(ROOT / "coordination/gpu.lock", os.O_RDWR | os.O_NOFOLLOW)
record = {"started_ns": time.time_ns(), "supervisor": o.identity(os.getpid()), "capsule": str(CAP),
          "scope": "Private original/native GDN tree/replay byte comparisons, guard suppression and graph replay; no model forward",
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
    for source in (CAP, BASE, SOURCE, OLD_CAP):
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
    prior = json.loads((ROOT / "evidence/native-gdn-tree-build-r1/result.json").read_text())
    if prior['exit_code'] or len(prior['arms']) != 3 or any(x['exit_code'] for x in prior['arms']):
        raise RuntimeError('GDN candidate build gate differs')
    for name, expected in prior['candidate_artifacts_sha256'].items():
        if digest(CANDIDATE / name) != expected:
            raise RuntimeError('Candidate artifact changed: ' + name)
    record['candidate_artifacts_sha256'] = prior['candidate_artifacts_sha256']
    current = json.loads((CAP / 'source-manifest.json').read_text())
    old = json.loads((OLD_CAP / 'source-manifest.json').read_text())
    for name in ('include/lie/cuda_gdn_tree.h','src/cuda_gdn_tree_contract.c','kernels/cuda/gdn_tree.cu'):
        if current[name] != old[name]:
            raise RuntimeError('Candidate compilation source differs: ' + name)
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
    if record["free_disk_bytes_before"] < 2 * 1024**3:
        raise RuntimeError("Insufficient persistent build space")
    BUILD.mkdir(exist_ok=False)
    mounts = [(str(x), str(x), False) for x in (CAP, BASE, SOURCE, QUALIFIED, OLD_CAP, CANDIDATE)] + [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {"LC_ALL": "C", "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TENSORFOLD_NO_UPDATE_CHECK": "1",
           "TORCH_EXTENSIONS_DIR": str(BUILD / 'cache/torch'), "TRITON_CACHE_DIR": str(BUILD / 'cache/triton'),
           "MAX_JOBS": "2", "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1", "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"}
    body = """import json, subprocess, sys
from pathlib import Path
cap=Path(CAP_VALUE); source=Path(SOURCE_VALUE); build=Path(BUILD_VALUE); candidate=Path(CANDIDATE_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror',
        '-I'+str(cap/'include'),'-I'+str(source/'include'),'-I/usr/local/cuda/include']
for sanitized in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else []
 suffix='asan' if sanitized else 'ordinary'
 argv=['cc',*common,*flags,str(cap/'tests/cuda_gdn_tree_equal_input.c'),'-L'+str(candidate),'-lgdn-tree',
       '-L/usr/local/cuda/lib64','-lcudart','-Wl,-rpath,'+str(candidate),'-Wl,-rpath,/usr/local/cuda/lib64',
       '-o',str(build/('equal-input-'+suffix))]
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code: sys.exit(code)
""".replace('CAP_VALUE',repr(str(CAP))).replace('SOURCE_VALUE',repr(str(SOURCE))).replace('BUILD_VALUE',repr(str(BUILD))).replace('CANDIDATE_VALUE',repr(str(CANDIDATE)))

    def arm(name, argv, gpu, expected=0):
        proof = OUT / name
        proof.mkdir()
        record["arms"].append({"name": name, "argv": argv})
        save("result.json", record)
        code = r.run(ROOT, SOURCE, proof, argv, mounts=mounts, env=env if gpu else dict(env, CUDA_VISIBLE_DEVICES=""), gpu=gpu,
                     budget_mib=8192, timeout=1800, lease_fd=fd,
                     thermal_profile="fan-controller-firmware-margin-v1")
        record["arms"][-1]["exit_code"] = code
        save("result.json", record)
        if code != expected:
            raise RuntimeError("GDN qualification arm differs: " + name)

    arm('diagnostic-build', ['python3','-B','-c',body], False)
    record['diagnostic_artifacts_sha256'] = {x.name: digest(x) for x in BUILD.iterdir() if x.is_file()}
    fixtures = OUT / 'original-fixtures'
    native = OUT / 'native-fields'; native.mkdir()
    arm('unchanged-original', ['python3','-B',str(CAP/'tools/tensorfold-v061/probe-gdn-tree.py'),
        '--original-root',str(BASE),'--output',str(fixtures)], True)
    report = json.loads((fixtures/'result.json').read_text())
    if report['exit_code'] or report['case_count'] != 154 or len(report['cases']) != 154:
        raise RuntimeError('Original operator fixture coverage differs')
    record['fixture_report_sha256'] = digest(fixtures/'result.json')
    command = [str(BUILD/'equal-input-ordinary'),str(fixtures)]
    arm('comparison-negative', command+['--corrupt-expected'], True, expected=99)
    arm('equal-input-ordinary', command+[str(native)], True)
    arm('equal-input-asan', [str(BUILD/'equal-input-asan'),str(fixtures)], True)
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        arm('equal-input-'+tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99']+command,True)
    record['actual_controls'] = {}
    for suffix in ('ordinary','asan','memcheck','initcheck','racecheck','synccheck'):
        log=OUT/('equal-input-'+suffix)/'command.log'
        rows=[json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases=[x for x in rows if 'case' in x]; done=[x for x in rows if 'exit_code' in x]
        if len(cases)!=154 or {x['case'] for x in cases}!=set(range(154)) or any(not x['all_bytes_exact'] or x['passes']!=10 for x in cases):
            raise RuntimeError('Actual native comparison coverage differs: '+suffix)
        if len(done)!=1 or done[0]['exit_code'] or done[0]['cases']!=154 or done[0]['passes']!=1540:
            raise RuntimeError('Actual native completion differs: '+suffix)
        record['actual_controls'][suffix]=dict(done[0],command_log_sha256=digest(log))
    record['native_field_manifest'] = {}
    for item in report['cases']:
        name='case-'+str(item['index']).zfill(3)+'-native.bin'
        data=(native/name).read_bytes()
        expected=(fixtures/name.replace('-native.bin','-original.bin')).read_bytes()
        if data!=expected or len(data)!=item['expected_bytes'] or hashlib.sha256(data).hexdigest()!=item['original_sha256']:
            raise RuntimeError('Actual native byte witness differs: '+name)
        record['native_field_manifest'][name]={'bytes':len(data),'sha256':digest(native/name)}
    for name,item in report['fixture_manifest'].items():
        if digest(fixtures/name)!=item['sha256'] or (fixtures/name).stat().st_size!=item['bytes']:
            raise RuntimeError('Original fixture changed: '+name)
    record.update(fixture_files_verified=len(report['fixture_manifest']),operator_cases_exact=154,
                  operator_tree_cases_exact=114,operator_replay_cases_exact=40,
                  native_witnesses_verified=154,numerical_qualified=True,all_fields_exact=True,exit_code=0)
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
        for source in (CAP, BASE, SOURCE, OLD_CAP):
            for name, expected in json.loads((source / "source-manifest.json").read_text()).items():
                if digest(source / name) != expected:
                    raise RuntimeError("Immutable source changed after build: " + name)
        if gate:
            for name, expected in gate["artifacts_sha256"].items():
                if digest(QUALIFIED / name) != expected:
                    raise RuntimeError("Qualified artifact changed after build: " + name)
        for name, expected in record.get("candidate_artifacts_sha256", {}).items():
            if digest(CANDIDATE / name) != expected:
                raise RuntimeError("Candidate artifact changed after build: " + name)
        for name, expected in record.get('diagnostic_artifacts_sha256', {}).items():
            if digest(BUILD / name) != expected:
                raise RuntimeError('Diagnostic artifact changed: ' + name)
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
