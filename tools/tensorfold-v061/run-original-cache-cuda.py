# SPDX-License-Identifier: MIT
"""Leased upstream CUDA cache-storage witness; no model forward or performance claim."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capsule', required=True)
parser.add_argument('--attempt', required=True)
args = parser.parse_args()
if args.attempt != 'original-cache-cuda-r1' or len(args.capsule) != 16 or any(c not in '0123456789abcdef' for c in args.capsule):
    parser.error('Expected owned original cache CUDA witness attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/args.capsule
BASE = ROOT/'capsules/801f56ba21ff5eba'
SOURCE = ROOT/'builds/native-qwen-prefill-build-r2/source'
OUT = ROOT/'evidence'/args.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    if not path.is_file() or path.is_symlink():
        raise RuntimeError('Expected owned frozen regular file')
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


observer = module('cache_cuda_observer', SOURCE/'tools/spark-run.py')
runner = module('cache_cuda_runner', SOURCE/'tools/spark-container.py')
record = dict(scope=__doc__, started_ns=time.time_ns(), supervisor=observer.identity(os.getpid()),
              capsule=str(CAP), exit_code=125, errors=[], arms=[], gpu_model_forward=False,
              algorithmic_parity_accepted=False, performance_accepted=False)
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
acquired, before = False, None


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


def sources():
    for folder in (CAP, BASE, SOURCE):
        manifest = json.loads((folder/'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if Path(name).is_absolute() or '..' in Path(name).parts or digest(folder/name) != expected:
                raise RuntimeError('Frozen source bytes differ: '+name)
        record.setdefault('source_files_verified', {})[str(folder)] = len(manifest)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = observer.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    if os.uname().machine != 'aarch64' or os.environ.get('SSH_CONNECTION', '').split()[2] != '192.168.5.158':
        raise RuntimeError('Expected dedicated .158 AArch64 host')
    if digest(SOURCE/'source-manifest.json') != '61397d63da84bdf0f123c4d56b40ca44db8866280afd24a145f4ead43093d862':
        raise RuntimeError('Frozen current SDK source differs')
    sources()
    if observer.reference_processes():
        raise RuntimeError('Reference active')
    before = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Frozen reference must remain stopped')
    if observer.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU occupied')
    if os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize < 1024**3:
        raise RuntimeError('Insufficient persistent witness space')
    cooling = []
    for attempt in range(16):
        fields = [v.strip() for v in observer.query(['nvidia-smi', '--query-gpu=uuid,temperature.gpu,temperature.gpu.tlimit', '--format=csv,noheader,nounits']).strip().split(',')]
        if len(fields) != 3 or fields[0] != observer.GPU:
            raise RuntimeError('GPU identity differs')
        gpu, margin = float(fields[1]), float(fields[2])
        acpi = [int(Path(v['path']).read_text())/1000 for v in observer.sensors() if v['name'] == 'acpitz']
        cooling.append(dict(time_ns=time.time_ns(), gpu_c=gpu, gpu_firmware_margin_c=margin, acpi_c=acpi))
        save('cooling.json', cooling)
        if acpi and 0 <= gpu <= 50 and margin >= 30 and all(-40 <= v <= 60 for v in acpi):
            break
        if attempt == 15:
            raise RuntimeError('Cold admission not reached')
        time.sleep(15)
    dest = OUT/'upstream-storage'
    dest.mkdir()
    argv = ['python3', '-B', str(CAP/'tools/tensorfold-v061/capture-original-cache-cuda.py'),
            '--source-root', str(BASE), '--output', str(OUT/'capture')]
    record['arms'].append(dict(name='upstream-storage', argv=argv, exit_code=None))
    save('result.json', record)
    code = runner.run(ROOT, SOURCE, dest, argv,
                      mounts=[(str(v), str(v), False) for v in (CAP, BASE, SOURCE)]+[(str(OUT), str(OUT), True)],
                      env=dict(LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TENSORFOLD_NO_UPDATE_CHECK='1'),
                      gpu=True, budget_mib=16384, timeout=900, lease_fd=fd,
                      thermal_profile='fan-controller-firmware-margin-v1')
    record['arms'][-1]['exit_code'] = code
    if code:
        raise RuntimeError('Owned original cache CUDA storage arm failed')
    capture = json.loads((OUT/'capture/storage.json').read_text())
    if capture.get('exit_code') != 0 or len(capture['cases']) != 2 or any(len(v['phases']) != 7 for v in capture['cases']):
        raise RuntimeError('Complete CUDA cache storage witness missing')
    record.update(exit_code=0, synthetic_cuda_storage_qualified=True,
                  capture_sha256=digest(OUT/'capture/storage.json'),
                  allocator_backend=capture['allocator_backend'], cases=14)
except BaseException as error:
    record['errors'].append(dict(type=type(error).__name__, message=str(error)))
finally:
    if acquired:
        try:
            observer.check_lease(fd, ROOT/'coordination/gpu.lock')
            sources()
            record['sources_and_artifacts_preserved'] = True
            after = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if after['State']['Running'] or after['State']['Pid'] or observer.reference_processes():
                raise RuntimeError('Frozen reference state changed')
            record['reference_stopped'] = True
            if before is None or any(before[k] != after[k] for k in ('Id', 'Image', 'Config', 'HostConfig')):
                raise RuntimeError('Frozen reference configuration changed')
            canonical = lambda values: sorted(json.dumps(v, sort_keys=True) for v in values)
            if canonical(before['Mounts']) != canonical(after['Mounts']):
                raise RuntimeError('Frozen reference mounts changed')
            record['reference_configuration_preserved'] = True
            if observer.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU not free at postflight')
            record['gpu_free'] = True
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append(dict(phase='postflight', type=type(error).__name__, message=str(error)))
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record, sort_keys=True), flush=True)
raise SystemExit(record['exit_code'])
