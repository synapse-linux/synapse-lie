# SPDX-License-Identifier: MIT
"""Uninstrumented, matched 128K original/native C1 performance after exact model qualification."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
if a.attempt not in ('native-qwen-cycle-performance-r1', 'native-qwen-cycle-performance-r2') or len(a.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the owned performance attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
COMPILED = ROOT / 'builds/native-qwen-cycle-model-build-r2/source'
CUDA = ROOT / 'builds/native-qwen-cycle-model-build-r2/cuda'
GATE = ROOT / 'evidence/native-qwen-cycle-model-parity-r2'
OUT = ROOT / 'evidence' / a.attempt
CACHE = ROOT / 'cache/tensorfold-v061-baseline-r1'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
OUT.mkdir(exist_ok=False)
RETAIN_NATIVE = a.attempt == 'native-qwen-cycle-performance-r2'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('cycle_performance_observer', COMPILED / 'tools/spark-run.py')
r = module('cycle_performance_runner', COMPILED / 'tools/spark-container.py')
timing = module('cycle_request_timing', Path(__file__).with_name('qwen-cycle-timing.py'))
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'complete_conversion_accepted': False, 'performance_accepted': False,
          'reactive_speedup_established': False, 'production_model_selection': False,
          'gpu_model_forward': False, 'diagnostic_capture_enabled': False,
          'warmups': 1, 'repetitions': 3, 'output_tokens': 256, 'drafts': False,
          'physical_prompt_tokens': 131072, 'context_capacity': 262144,
          'chunk_limit': 2048, 'kv_bits': 8, 'concurrency': 1, 'native_io_workers': 16,
          'temperature': 0, 'top_k': 20, 'top_p': .95, 'seed': 1234,
          'serial_arm_order': ['native', 'original-v061'],
          'history_control': 'Matched resident trials; filesystem and thermal history not randomized'}
sources = [CAP, BASE, COMPILED]
artifacts = {}
before = None
acquired = False
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def preserved():
    for root in sources:
        manifest = json.loads((root / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(root / name) != h:
                raise RuntimeError('Frozen source changed: ' + str(root / name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    for path, h in artifacts.items():
        if digest(Path(path)) != h:
            raise RuntimeError('Frozen artifact changed: ' + path)


def retired(result):
    identity = o.identity(result['supervisor']['pid'])
    if not result.get('ended_ns') or (identity and identity['start_ticks'] == result['supervisor']['start_ticks']):
        raise RuntimeError('Previous supervisor not retired')
    if not all(result.get(k) is True for k in (
            'sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
        raise RuntimeError('Previous postflight incomplete')


def series_summary(values):
    return {'minimum': min(values), 'median': statistics.median(values), 'maximum': max(values),
            'mean': statistics.mean(values), 'stdev': statistics.stdev(values)}


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease changed')
    gate = json.loads((GATE / 'result.json').read_text())
    retired(gate)
    if gate['exit_code'] or gate.get('complete_model_qualified') is not True or gate.get('fields_compared') != 984 or any(
            gate.get(k) is not True for k in ('all256_outputs_equal', 'all256_device_samples_equal',
                                            'final_pending_state_included', 'sdk_cycle_source_matches_numerical_qualification')):
        raise RuntimeError('Complete same-source model gate missing')
    if gate.get('full_vocab_logits_compared') != 256 or gate['compiled_source_manifest_sha256'] != digest(COMPILED / 'source-manifest.json'):
        raise RuntimeError('Complete logits/source binding differs')
    record.update(model_gate_sha256=digest(GATE / 'result.json'),
                  compiled_source_manifest_sha256=gate['compiled_source_manifest_sha256'])
    sources += [Path(x) for x in gate['source_files_verified'] if Path(x) not in sources]
    artifacts.update(gate['retained_artifacts_sha256'])
    executable = CUDA / 'synapse-lie-bench'
    if str(executable) not in artifacts or digest(executable) != artifacts[str(executable)]:
        raise RuntimeError('Uninstrumented qualified SDK binary missing')
    record['native_executable_sha256'] = digest(executable)
    preserved()
    record['retained_artifacts_sha256'] = artifacts
    if RETAIN_NATIVE:
        previous = ROOT / 'evidence/native-qwen-cycle-performance-r1'
        failed = json.loads((previous / 'result.json').read_text())
        retired(failed)
        native_arm = json.loads((previous / 'native/result.json').read_text())
        original_arm = json.loads((previous / 'original-v061/result.json').read_text())
        if failed['exit_code'] != 125 or [(x['name'], x['exit_code']) for x in failed['arms']] != [('native', 0), ('original-v061', 125)] or native_arm['exit_code'] != 0 or original_arm['container_exit_code'] != 137 or original_arm['errors'] != [{'type': 'RuntimeError', 'message': 'GPU firmware thermal margin reached or invalid reading'}]:
            raise RuntimeError('Retained thermal interruption differs')
        if any(failed[key] != record[key] for key in ('model_gate_sha256', 'compiled_source_manifest_sha256', 'native_executable_sha256')):
            raise RuntimeError('Retained native control source/model differs')
        sources += [Path(x) for x in failed['source_files_verified'] if Path(x) not in sources]
        artifacts.update(failed['retained_artifacts_sha256'])
        for name in ('result.json', 'native.jsonl', 'native/result.json', 'native/command.log',
                     'original.jsonl', 'original-v061/result.json', 'original-v061/command.log'):
            path = previous / name
            artifacts[str(path)] = digest(path)
        (OUT / 'native.jsonl').write_bytes((previous / 'native.jsonl').read_bytes())
        record.update(previous_thermal_failure_sha256=digest(previous / 'result.json'),
                      native_control_reused_from=str(previous / 'native'),
                      native_jsonl_sha256=digest(previous / 'native.jsonl'),
                      original_idle_between_trials_ms=30000,
                      serial_arm_order=['native-retained-r1', 'original-v061-fresh-r2'],
                      history_control='Native complete R1 retained; original fresh cold R2 with 30-second between-trial idle; thermal history differs')
        preserved()
        record['retained_artifacts_sha256'] = artifacts
    original = json.loads((GATE / 'original.json').read_text())
    expected_ids = original['requests'][0]['ids']
    if len(expected_ids) != 256:
        raise RuntimeError('Model-qualified output sequence missing')
    data = (GATE / 'prompt.tokens').read_bytes()
    if len(data.split()) != 131072 or hashlib.sha256(data).hexdigest() != gate['prompt_sha256']:
        raise RuntimeError('Physical model-qualified prompt differs')
    (OUT / 'prompt.tokens').write_bytes(data)
    record['prompt_sha256'] = hashlib.sha256(data).hexdigest()
    if o.reference_processes():
        raise RuntimeError('Reference active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU occupied')
    mounts = [(str(x), str(x), False) for x in sources]
    mounts += [(str(CUDA), str(CUDA), False), (str(MODEL.parents[1]), str(MODEL.parents[1]), False)]
    mounts += [(str(x), str(x), True) for x in (OUT, CACHE)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
           'TENSORFOLD_PREFILL_ROWS': '2048', 'TENSORFOLD_MTP_COPY': '1',
           'TENSORFOLD_NO_UPDATE_CHECK': '1', 'TENSORFOLD_MEMORY_RESERVE_GIB': '2',
           'TENSORFOLD_VISION_WORKSPACE_MIB': '0', 'TENSORFOLD_IMAGE_TOKENS': '16384',
           'TENSORFOLD_VIDEO_TOKENS': '16384', 'TORCH_EXTENSIONS_DIR': str(CACHE / 'torch'),
           'TRITON_CACHE_DIR': str(CACHE / 'triton'), 'MAX_JOBS': '2'}
    native = [str(executable), '--model', str(MODEL), '--tokens', str(OUT / 'prompt.tokens'),
              '--output', str(OUT / 'native.jsonl'), '--gdn-flow', 'original', '--context', '262144',
              '--chunk', '2048', '--output-tokens', '256', '--concurrency', '1', '--kv-bits', '8',
              '--io-workers', '16', '--memory-budget-mib', '112640', '--timeout', '1800',
              '--warmups', '1', '--repetitions', '3', '--temperature', '0', '--top-k', '20',
              '--top-p', '.95', '--seed', '1234', '--sampling', 'device']
    upstream = ['python3', '-B', str(COMPILED / 'tools/tensorfold-path-bench.py'),
                '--root', str(COMPILED), '--source-root', str(BASE), '--model', str(MODEL),
                '--tokens', str(OUT / 'prompt.tokens'), '--output', str(OUT / 'original.jsonl'),
                '--engine-version', 'v0.6.1', '--vision', 'on', '--context', '262144',
                '--slots', '5', '--depth', '6', '--drafts', 'off', '--concurrency', '1',
                '--output-tokens', '256', '--warmups', '1', '--repetitions', '3',
                '--temperature', '0', '--top-k', '20', '--top-p', '.95', '--seed', '1234']
    if RETAIN_NATIVE:
        upstream += ['--idle-ms', '30000']
        # Read-only admission cooling, outside requests; never change firmware,
        # fans, clocks, power limits, numerical parameters or model state.
        cooling = []
        for attempt in range(16):
            fields = [x.strip() for x in o.query(['nvidia-smi', '--query-gpu=uuid,temperature.gpu,temperature.gpu.tlimit', '--format=csv,noheader,nounits']).strip().split(',')]
            if len(fields) != 3 or fields[0] != o.GPU:
                raise RuntimeError('Cooling GPU identity differs')
            gpu, margin = float(fields[1]), float(fields[2])
            acpi = [int(Path(s['path']).read_text()) / 1000 for s in o.sensors() if s['name'] == 'acpitz']
            cooling.append({'time_ns': time.time_ns(), 'gpu_c': gpu, 'gpu_firmware_margin_c': margin, 'acpi_c': acpi})
            save('cooling.json', cooling)
            if acpi and 0 <= gpu <= 50 and margin >= 30 and all(-40 <= x <= 60 for x in acpi):
                break
            if attempt == 15:
                raise RuntimeError('Cold admission not reached')
            time.sleep(15)
    record['gpu_model_forward'] = True
    for name, argv in ((('original-v061', upstream),) if RETAIN_NATIVE else (('native', native), ('original-v061', upstream))):
        dest = OUT / name
        dest.mkdir()
        record['arms'].append({'name': name, 'argv': argv, 'exit_code': None})
        save('result.json', record)
        code = r.run(ROOT, COMPILED, dest, argv, mounts=mounts, env=env, gpu=True,
                     budget_mib=112640, timeout=7200, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned performance arm failed: ' + name)
    native_rows = [json.loads(line) for line in (OUT / 'native.jsonl').read_text().splitlines()]
    original_rows = [json.loads(line) for line in (OUT / 'original.jsonl').read_text().splitlines()]
    if native_rows[-1].get('exit_code') != 0 or original_rows[-1].get('exit_code') != 0:
        raise RuntimeError('Campaign completion missing')
    runs = [x for x in native_rows if x.get('event') == 'run']
    trials = [x for x in original_rows if x.get('event') == 'trial']
    native_trials = [x for x in native_rows if x.get('event') == 'trial']
    original_begins = [x for x in original_rows if x.get('event') == 'trial_begin']
    if len(runs) != 4 or any(x['status'] or x['mode'] != 'ar' or x['gdn_flow'] != 'original-pending' or
                            x['sampling_backend'] != 'device' or x['temperature'] != 0 or x['seed'] != 1234 for x in runs):
        raise RuntimeError('Native original-cycle metadata differs')
    if len(native_trials) != 4 or [x['warmup'] for x in native_trials] != [True, False, False, False]:
        raise RuntimeError('Native warmup metadata differs')
    if len(original_begins) != 4 or [x['warmup'] for x in original_begins] != [True, False, False, False]:
        raise RuntimeError('Original warmup metadata differs')
    if len(trials) != 4 or any(x['draft'] is not False or x['temperature'] != 0 or x['seed'] != 1234 or x['concurrency'] != 1 for x in trials):
        raise RuntimeError('Original AR metadata differs')
    summary = {}
    witnesses = []
    for backend, rows in (('native', [x for x in native_rows if x.get('event') == 'request']),
                          ('original-v061', [x['requests'][0] for x in trials])):
        if len(rows) != 4:
            raise RuntimeError('Complete trial count differs')
        values = []
        for i, row in enumerate(rows):
            if row['outputs'] != 256 or row['prompt_tokens'] != 131072 or row['ids'] != expected_ids or (backend == 'native' and row['outcome']):
                raise RuntimeError('Complete model-qualified sequence differs: ' + backend + '/' + str(i))
            values.append(dict(timing.request_timing(backend, row), trial=i, warmup=i == 0))
            witnesses.append({'backend': backend, 'trial': i, 'warmup': i == 0, 'all256_ids_equal': True})
        measured = values[1:]
        summary[backend] = {'values': values,
                            'prefill_token_s': series_summary([x['prefill_token_s'] for x in measured]),
                            'decode_token_s': series_summary([x['decode_token_s'] for x in measured]),
                            'ttft_ns': series_summary([x['ttft_ns'] for x in measured])}
    ratios = {name: summary['native'][name]['median'] / summary['original-v061'][name]['median']
              for name in ('prefill_token_s', 'decode_token_s')}
    save('output-comparison.json', {'authority': 'Exact full-model gate and fresh original AR controls',
                                     'ids': expected_ids, 'witnesses': witnesses})
    save('timing-summary.json', {'scope': __doc__, 'diagnostic_capture_enabled': False,
                                 'arms': summary, 'native_to_original_median_ratios': ratios,
                                 'reactive_speedup_established': False,
                                 'limitations': 'Three repetitions at C1/128K; fixed arm order and uncontrolled filesystem/thermal history' + ('; complete native R1 retained, original fresh cold R2 with 30-second between-trial idle' if RETAIN_NATIVE else '')})
    record.update(all256_outputs_equal=True, full_output_witnesses=len(witnesses),
                  timings_usable=True, native_to_original_median_ratios=ratios, exit_code=0)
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
                if canonical(before['Mounts']) != canonical(after['Mounts']):
                    raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU occupied after run')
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
