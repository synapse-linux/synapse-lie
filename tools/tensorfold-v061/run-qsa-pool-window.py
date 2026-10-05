# SPDX-License-Identifier: MIT
"""Restore whole-piece prompt pooling and window-end launches; qualify SDK/contracts and synthetic GPU stages."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
if a.attempt != 'native-qsa-pool-window-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected owned prompt-pool attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
SOURCE = ROOT / 'builds/native-qsa-selector-model-build-r1/source'
ARCHIVE_BASE = ROOT / 'builds/native-qsa-selector-model-build-r1/cuda'
SDK = ROOT / 'builds/native-qwen-cycle-model-build-r2/cuda'
OUT = ROOT / 'evidence' / a.attempt
BUILD = ROOT / 'builds' / a.attempt
COMPILED = BUILD / 'source'
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('output_slices_observer', SOURCE / 'tools/spark-run.py')
r = module('output_slices_runner', SOURCE / 'tools/spark-container.py')
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'gpu_model_forward': False, 'gpu_devices_exposed': False,
          'operator_qualified': False, 'timings_usable': False,
          'algorithmic_parity_accepted': False, 'complete_model_qualified': False,
          'performance_accepted': False}
sources = [CAP, SOURCE]
artifacts = {}
before = None
acquired = False
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def preserved():
    for root in sources:
        manifest = json.loads((root / 'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(root / name) != expected:
                raise RuntimeError('Frozen source changed: ' + str(root / name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    for name, expected in artifacts.items():
        if digest(Path(name)) != expected:
            raise RuntimeError('Qualified artifact changed: ' + name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for attempt, expected in [
        ('native-qsa-selector-model-r1', '7fac6f8169e4d4db89e6674987c89336a48fe9c6109ae93ca2c8a11781ac2d10'),
        ('native-qsa-selector-model-build-r1', 'ee3decf65a167898068d2e38872170082c0b7178c551f0c3ab54421e091d7c4e')]:
        path = ROOT / 'evidence' / attempt / 'result.json'
        if digest(path) != expected: raise RuntimeError('Retained predecessor receipt changed')
        previous = json.loads(path.read_text())
        identity = o.identity(previous['supervisor']['pid'])
        if previous['exit_code'] or not previous.get('ended_ns') or (identity and identity['start_ticks'] == previous['supervisor']['start_ticks']):
            raise RuntimeError('Predecessor did not retire successfully')
        if not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
            raise RuntimeError('Predecessor postflight is incomplete')
        artifacts[str(path)] = expected
        artifacts.update(previous['retained_artifacts_sha256'])
        for source in previous['source_files_verified']:
            if Path(source) not in sources: sources.append(Path(source))
        if attempt == 'native-qsa-selector-model-r1':
            if not previous['complete_model_qualified'] or previous['fields_compared'] != 1944: raise RuntimeError('Integrated model gate missing')
    verify = json.loads((ROOT/'evidence/native-output-slices-verify-r1/result.json').read_text())
    artifacts.update(verify['artifacts_sha256'])
    if digest(SOURCE / 'source-manifest.json') != '9b38f0707a3dc05d5b4dee58d50c255921c426136d2d812ab19d9f9297f8a54c':
        raise RuntimeError('SDK source manifest differs')
    preserved()
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    BUILD.mkdir(exist_ok=False)
    shutil.copytree(SOURCE, COMPILED)
    baseline = json.loads((SOURCE / 'source-manifest.json').read_text())
    manifest = dict(baseline)
    delta = json.loads((CAP / 'source-manifest.json').read_text())
    for name, h in delta.items():
        target = COMPILED / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((CAP / name).read_bytes())
        manifest[name] = h
    expected_changes = ['include/lie/cuda_qsa_score.h', 'kernels/cuda/qsa_score.cu', 'src/cuda_attn_block.c', 'src/cuda_qsa_score_contract.c']
    changed = sorted(name for name in baseline if name.startswith(('src/', 'include/', 'kernels/'))
                     and manifest[name] != baseline[name])
    added = sorted(name for name in manifest if name not in baseline and name.startswith(('src/', 'include/', 'kernels/')))
    if changed != expected_changes or added: raise RuntimeError('Unexpected production source delta')
    (COMPILED / 'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    sources.append(COMPILED)
    record.update(production_changes=changed, production_additions=added,
                  compiled_source=str(COMPILED), compiled_source_manifest_sha256=digest(COMPILED / 'source-manifest.json'),
                  retained_artifacts_sha256=artifacts)
    targets = ['test-attn-block', 'test-qsa-score']
    pattern = '^(attn-block-contract-cpu|qsa-score-contract-cpu)$'
    arms = []
    for mode, sanitizer in [('release', 'OFF'), ('san', 'ON')]:
        b = BUILD / mode
        commands = [
            ['cmake', '-S', str(COMPILED), '-B', str(b), '-DLIE_CORE_ONLY=ON', '-DLIE_CUDA_KERNELS=OFF',
             '-DBUILD_TESTING=ON', '-DCMAKE_BUILD_TYPE=' + ('Debug' if sanitizer == 'ON' else 'Release'), '-DLIE_SANITIZERS=' + sanitizer],
            ['cmake', '--build', str(b), '--parallel', '2', '--target'] + targets,
            ['ctest', '--test-dir', str(b), '--output-on-failure', '-R', pattern]]
        body = ('import json,subprocess,sys\ncommands=' + repr(commands) +
                '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        arms.append(('cpu-' + mode, ['python3', '-B', '-c', body]))
    arms.append(('sdk-delta', ['python3', '-B', str(CAP / 'tools/tensorfold-v061/build-qsa-pool-sdk.py'),
                               '--source', str(COMPILED), '--sdk', str(SDK), '--archive-base', str(ARCHIVE_BASE), '--output', str(BUILD / 'cuda')]))
    mounts = [(str(x), str(x), False) for x in sources+[SDK, ARCHIVE_BASE]] + [(str(x), str(x), True) for x in (BUILD, OUT)]
    for name, argv in arms:
        dest = OUT / name
        dest.mkdir()
        record['arms'].append({'name': name, 'argv': argv, 'exit_code': None})
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts,
                     env={'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
                          'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1'},
                     gpu=False, budget_mib=8192, timeout=3600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned build/fixture arm failed: ' + name)
    record['candidate_artifacts_sha256'] = json.loads((BUILD / 'cuda/artifacts.json').read_text())
    save('build-commands.json', json.loads((BUILD / 'cuda/commands.json').read_text()))
    artifacts.update({str(BUILD / 'cuda' / name): h for name, h in record['candidate_artifacts_sha256'].items()})
    record['focused_arm64_tests_per_configuration'] = 2
    references = {
        'current-original-scores.cubin': (ROOT/'cache/tensorfold-v061-baseline-r1/triton/YTPEI2NE3PM63BXE55ABKMJ5MUNRJUZXG4SN6VBCYWE4OY3635OQ/_scores.cubin', '6319c27fd36505b2e82c4e314fffb389e742ca89a58e42e7e60b62006c417d6d'),
        'historical-mit-pool.cubin': (Path('/home/paperboy/.cache/tensorfold-qwen38/triton/ASAXBAFQAGGLYVY6HCFDNMNKKGOU7UQ4ZYR4FZZKNQQW4OSDUVOQ/_pool.cubin'), '28d8198f87f8d7ba0e3d2c4d691470de5c3e4d930e49c1e9fa3e87c8dcd6f91f'),
    }
    record['references'] = {}
    for name, (path, expected) in references.items():
        if digest(path) != expected: raise RuntimeError('Retained reference binary changed')
        artifacts[str(path)] = expected
        (OUT/name).write_bytes(path.read_bytes())
        artifacts[str(OUT/name)] = expected
        record['references'][name] = {'source':str(path), 'sha256':expected}
    record['reference_scope'] = 'Current v0.6.1 scores; unchanged historical MIT pool control only, not current pool ABI/vision qualification'
    golden = [str(OUT/'historical-mit-pool.cubin'),str(OUT/'current-original-scores.cubin')]
    cuda = BUILD/'cuda'
    controls = []
    record['gpu_devices_exposed'] = True
    for suffix, label in [('', 'release'), ('-asan', 'asan')]:
        for shape in ('small','long'):
            controls.append(('qsa-'+label+'-'+shape,[str(cuda/('test-cuda-qsa-score'+suffix)),shape]+golden))
        controls.append(('tiles-'+label,[str(cuda/('test-cuda-attn-tiles'+suffix))]))
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        prefix = ['compute-sanitizer','--tool',tool,'--error-exitcode','99']
        controls.append(('qsa-'+tool,prefix+[str(cuda/'test-cuda-qsa-score'),'stress']+golden))
        controls.append(('tiles-'+tool,prefix+[str(cuda/'test-cuda-attn-tiles'),'geometry']))
    summaries = {}
    for name, argv in controls:
        dest = OUT/name;dest.mkdir();record['arms'].append({'name':name,'argv':argv,'exit_code':None});save('result.json',record)
        code = r.run(ROOT,SOURCE,dest,argv,mounts=mounts,
                     env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'},
                     gpu=True,budget_mib=8192,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('Owned pool/window GPU control failed: '+name)
        rows = []
        for line in (dest/'command.log').read_text().splitlines():
            if line.startswith('{'):
                value=json.loads(line)
                if value.get('scope') in ('qsa-pool-score-synthetic','synthetic-full-vs-tiled-attention'):rows.append(value)
        expected = 8 if name.endswith('small') else 6 if name.endswith('long') else 12 if name in ('tiles-release','tiles-asan') else 3
        if len(rows)!=expected:raise RuntimeError('Whole fixture coverage differs: '+name)
        if name.startswith('qsa-'):
            if not all(x.get(k) is True for x in rows for k in ('reference_scores_exact','selection_exact','chunk_graph_exact','faults_checked','split_pool_windows_exact','retained_pool_status','rows_guard_checked','split_graph_replay_checked')):raise RuntimeError('Separate pool/rows proof incomplete')
        elif not all(x['output_cache_exact'] and x['sticky_fault_recovery'] for x in rows):raise RuntimeError('Tiled branch proof incomplete')
        summaries[name]=rows
    save('controls.json',summaries)
    record.update(operator_qualified=True,qsa_complete_cases=sum(len(v) for k,v in summaries.items() if k.startswith('qsa-')),
                  attention_complete_cases=sum(len(v) for k,v in summaries.items() if k.startswith('tiles-')),
                  controls_sha256=digest(OUT/'controls.json'),prefill_pool_policy='once-per-piece',prefill_context_policy='window-end',exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT / 'coordination/gpu.lock')
            preserved()
            after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
                raise RuntimeError('Reference state changed')
            if before:
                for key in ('Id', 'Image', 'Config', 'HostConfig'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed')
                canonical = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
                if canonical(before['Mounts']) != canonical(after['Mounts']): raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU occupied at postflight')
            record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                          reference_configuration_preserved=True, gpu_free=True)
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
