# SPDX-License-Identifier: MIT
"""Bounded CPU-only build keeper; no model/GPU forward or future reservation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tarfile
import time
import types

LABEL = 'lie-attention-tagged-normal-build-20261105-r718-r2'
STAGED = {'workspace.tar.gz', 'workspace-inputs.json', 'build-case.py', 'build-review.py',
          'build-controller.py', 'owned-build-helpers.py'}
INSTALLED = ['/usr/bin/cmake', '/usr/bin/ninja', '/usr/bin/c++', '/usr/bin/cc',
    '/usr/bin/ar', '/usr/bin/objcopy', '/usr/bin/nm', '/opt/rocm/llvm/bin/clang++',
    '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/lib/libamdhip64.so',
    '/opt/rocm/lib/libhsa-runtime64.so', '/opt/rocm/lib/libhipblas.so',
    '/opt/rocm/lib/libhipblaslt.so', '/opt/rocm/lib/librocblas.so',
    '/usr/lib/libcrypto.so', '/usr/lib/libcurl.so', '/usr/lib/libicui18n.so',
    '/usr/lib/libicuuc.so', '/usr/lib/libjpeg.so', '/usr/lib/libjson-c.so',
    '/usr/lib/libllhttp.so', '/usr/lib/libpng.so', '/usr/lib/libz.so', '/usr/lib/libzstd.so']


def helpers():
    module = types.ModuleType('qualified_owned_build_helpers')
    exec(compile(HELPER_SOURCE, 'qualified-owned-build-helpers.py', 'exec'), module.__dict__)
    return module


def validate(plan):
    fixed = dict(schema='synapse-lie.attention-tagged-masked-build.v1', label=LABEL,
        lease_policy='owner-waived-five-fds', leases=[], ports=[], GPU_masked=True,
        model_inference=False, model_payload_access=False, remote_installation=False,
        normal_artifact_promoted=False, future_grant=False, cpu_limit_mc=100000,
        build_seconds=1800, review_seconds=300, whole_seconds=2400,
        min_memory_available_kib=8 * 1024**2, runtime_min_memory_available_kib=4 * 1024**2,
        min_disk_free_bytes=8 * 1024**3)
    for key, value in fixed.items():
        assert type(plan.get(key)) is type(value) and plan[key] == value, key
    for field in ('local_inputs', 'staged_sha256', 'staged_sizes'):
        assert set(plan[field]) == STAGED, field
    for name in STAGED:
        digest = plan['staged_sha256'][name]
        assert isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest)
        assert type(plan['staged_sizes'][name]) is int and 0 < plan['staged_sizes'][name] <= 1024**3
    assert plan['staged_sha256']['owned-build-helpers.py'] == hashlib.sha256(HELPER_SOURCE.encode()).hexdigest()
    assert plan['boot_id'] == 'eb0ad9dd-3e32-48aa-9916-c7e71fc3a597'
    assert plan['registry_path'] == '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/gpu-coordination/epochs/' + plan['boot_id'] + '/runs.jsonl'
    installed = plan['installed_files']
    assert isinstance(installed, list) and len(installed) == len(INSTALLED)
    assert {row['path'] for row in installed} == set(INSTALLED)
    for row in installed:
        assert set(row) == {'path', 'bytes', 'sha256'} and type(row['bytes']) is int and 0 < row['bytes'] < 1024**3
        assert isinstance(row['sha256'], str) and len(row['sha256']) == 64 and all(c in '0123456789abcdef' for c in row['sha256'])
    assert plan['model_assets'] and plan['previous_registry_event']['event'] == 'window_release'
    assert plan['previous_registry_event']['future_grant'] is False


def stage(root, plan, stream):
    seen = set()
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            assert member.name in STAGED and member.name not in seen and member.isfile()
            assert member.size == plan['staged_sizes'][member.name]
            source = archive.extractfile(member)
            assert source is not None
            target = root / member.name
            digest = hashlib.sha256()
            with source, target.open('xb') as output:
                remaining = member.size
                while remaining:
                    raw = source.read(min(remaining, 1024**2))
                    assert raw
                    output.write(raw)
                    digest.update(raw)
                    remaining -= len(raw)
            assert digest.hexdigest() == plan['staged_sha256'][member.name]
            target.chmod(0o400)
            seen.add(member.name)
    assert seen == STAGED


def main():
    method = helpers()
    raw, plan = method.receive_plan()
    validate(plan)
    root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / LABEL
    assert not root.exists(), 'Scope already exists; no restart'
    before = method.precheck(plan)
    assert shutil.disk_usage(root.parent).free >= plan['min_disk_free_bytes']
    for item in plan['installed_files']:
        assert method.sha_file(item['path']) == item['sha256'], item['path']
    for number in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(number, method.abort_signal)
    for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'CC', 'CXX', 'HIPCXX', 'CFLAGS', 'CXXFLAGS',
                'CPPFLAGS', 'HIPFLAGS', 'LDFLAGS', 'CMAKE_TOOLCHAIN_FILE', 'PYTHONPATH'):
        os.environ.pop(key, None)
    os.environ.update(ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1',
                      LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    def no_gpu(group, known, expired):
        assert not method.kfd(), 'GPU client appeared during masked build'
        return []
    method.owned_kfd_snapshot = no_gpu
    owned, admitted = [], False
    result = dict(passed=False, label=LABEL, plan_sha256=sys.argv[1], GPU_masked=True,
                  model_inference=False, commands=[], future_grant=False)
    try:
        method.precheck(plan, before)
        root.mkdir(mode=0o700)
        (root / 'plan.json').write_bytes(raw)
        method.save(root / 'admission.json', dict(plan_sha256=sys.argv[1], at=method.now(),
            supervisor_pid=os.getpid(), supervisor_start_ticks=method.proc_start(os.getpid()),
            lease_policy=plan['lease_policy'], GPU_masked=True, model_inference=False))
        method.event(plan, 'window_admit', root / 'admission.json')
        admitted = True
        signal.alarm(plan['whole_seconds'])
        print(json.dumps(dict(event='admitted', label=LABEL, GPU_masked=True)), flush=True)
        deadline = time.monotonic() + plan['whole_seconds']
        stage(root, plan, sys.stdin.buffer)
        for role, script, seconds in [('build', 'build-case.py', plan['build_seconds']),
                                      ('review', 'build-review.py', plan['review_seconds'])]:
            assert not method.kfd()
            tail = json.loads(Path(plan['registry_path']).read_bytes().splitlines()[-1])
            assert tail['label'] == LABEL and tail['event'] == 'window_admit'
            remaining = min(seconds, int(deadline - time.monotonic()))
            assert remaining > 0
            argv = [sys.executable, '-B', str(root / script), str(root)]
            code = method.run_command(argv, root / (role + '.log'), remaining, plan, owned, gpu_masked=True)
            result['commands'].append(dict(role=role, actual_exit_code=code))
            print(json.dumps(dict(event=role + '_complete', actual_exit_code=code)), flush=True)
            assert code == 0, role + ' failed'
        review = json.loads((root / 'independent-review.json').read_bytes())
        assert review['passed'] and review['plan_sha256'] == sys.argv[1]
        result['passed'] = True
    except BaseException as error:
        result['error'] = repr(error)
    finally:
        signal.alarm(0)
        if root.exists():
            result['owned_identities'] = owned
            for item in owned:
                try:
                    method.retire_group(item['process_group'])
                except BaseException as error:
                    result['passed'] = False
                    result.setdefault('retirement_errors', []).append(repr(error))
            result['scans'] = []
            for _ in range(2):
                row = dict(groups={str(item['process_group']): method.group_members(item['process_group']) for item in owned}, kfd=method.kfd())
                result['scans'].append(row)
                if any(row['groups'].values()) or row['kfd']: result['passed'] = False
                time.sleep(0.2)
            if any(method.stat(item['path']) != item['stat'] for item in plan['model_assets'].values()): result['passed'] = False
            method.thermal(plan['cpu_limit_mc'])
            result['strong_at'] = method.now()
            result['artifact_hashes'] = {str(path.relative_to(root)): method.sha_file(path)
                for path in sorted(root.rglob('*')) if path.is_file() and not path.is_symlink()}
            method.save(root / 'strong-closure.json', result)
            if admitted:
                method.save(root / 'release.json', dict(passed=result['passed'], plan_sha256=sys.argv[1],
                    strong_closure_sha256=method.sha_file(root / 'strong-closure.json'),
                    released_at=method.now(), future_grant=False, lease_policy=plan['lease_policy']))
                method.event(plan, 'window_release', root / 'release.json',
                             {'strong_closure_sha256': method.sha_file(root / 'strong-closure.json')})
                print(json.dumps(dict(event='released', passed=result['passed'], future_grant=False)), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
