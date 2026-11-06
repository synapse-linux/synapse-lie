# SPDX-License-Identifier: MIT
"""Prepare a fresh Q8 build capsule; preserve the failed original attempt."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
OLD = H.parent / 'r800-q8-generic-cu-build-preparation/package-r2'
METHOD = H.parent / 'r801-q8-generic-cu-build-method'
OLD_LABEL = 'lie-q8-generic-cu-build-20261106-r801'
LABEL = 'lie-q8-generic-cu-build-20261106-r805'
CHANGED = 'tools/qualification/q8_generic_cu/CMakeLists.txt'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    old = json.loads((OLD / 'workspace-inputs.json').read_bytes())
    export = json.loads((OLD / 'workspace-export.json').read_bytes())
    assert sha((OLD / 'workspace.tar.gz').read_bytes()) == export['archive_sha256']
    assert sha((OLD / 'workspace-inputs.json').read_bytes()) == export['manifest_sha256']
    payloads = {}
    with tarfile.open(OLD / 'workspace.tar.gz', 'r:gz') as archive:
        for member in archive:
            assert member.isfile() and member.name in old and member.name not in payloads
            assert member.size == old[member.name]['bytes'] <= 128 * 1024**2
            source = archive.extractfile(member)
            assert source is not None
            raw = source.read()
            assert sha(raw) == old[member.name]['sha256']
            payloads[member.name] = raw
    assert set(payloads) == set(old)
    before = payloads[CHANGED]
    after = (ROOT / CHANGED).read_bytes()
    anchor = b'set(CMAKE_HIP_STANDARD_REQUIRED ON)\n'
    assert before.count(anchor) == 1
    assert after == before.replace(anchor, anchor + b'set(CMAKE_HIP_EXTENSIONS OFF)\n')
    payloads[CHANGED] = after
    source_inputs = json.loads(payloads['source-inputs.json'])
    assert source_inputs[CHANGED]['sha256'] == sha(before)
    source_inputs[CHANGED] = dict(bytes=len(after), sha256=sha(after))
    payloads['source-inputs.json'] = (json.dumps(source_inputs, indent=2) + '\n').encode()
    contract = json.loads(payloads['build-contract.json'])
    contract['source_manifest_sha256'] = sha(payloads['source-inputs.json'])
    payloads['build-contract.json'] = (json.dumps(contract, indent=2) + '\n').encode()
    changed = {name for name in old if sha(payloads[name]) != old[name]['sha256']}
    assert changed == {CHANGED, 'source-inputs.json', 'build-contract.json'}
    for name, raw in payloads.items():
        if name.startswith(('tools/', 'src/', 'include/', 'kernels/', 'third_party/')) or name == 'LICENSE':
            assert (ROOT / name).read_bytes() == raw, name
    package = H / 'package'
    package.mkdir(exist_ok=False)
    for name, raw in payloads.items():
        target = package / 'package-inputs' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
    inventory = {name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(payloads.items())}
    (package / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
    with (package / 'workspace.tar.gz').open('xb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w', format=tarfile.PAX_FORMAT) as archive:
                for name, raw in sorted(payloads.items()):
                    entry = tarfile.TarInfo(name)
                    entry.size = len(raw)
                    entry.mode = 0o644
                    archive.addfile(entry, io.BytesIO(raw))
    report = dict(passed=True, archive_sha256=sha((package / 'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package / 'workspace-inputs.json').read_bytes()),
        changed_paths_from_R800=sorted(changed), source_and_retained_input_files=len(payloads),
        source_and_retained_input_bytes=sum(len(raw) for raw in payloads.values()),
        numerical_source_and_native_objects_unchanged=True, compile_guard_unchanged=True,
        actual_compilation=False, remote_stage=False, GPU_used=False, future_grant=False)
    (package / 'workspace-export.json').write_text(json.dumps(report, indent=2) + '\n')
    unchanged = ['build-case.py', 'owned-build-helpers.py', 'build-review.py', 'launch-build.py',
        'drive-build.py', 'collect-build.py', 'safe-extraction.py', 'test-build-method.py',
        'helper-preservation.json']
    reused = {}
    for name in unchanged:
        raw = (METHOD / name).read_bytes()
        with (H / name).open('xb') as stream:
            stream.write(raw)
        reused[name] = sha(raw)
    for name in ['build-controller.py', 'external-build-check.py']:
        before_text = (METHOD / name).read_text()
        assert before_text.count(OLD_LABEL) == 1
        after_text = before_text.replace(OLD_LABEL, LABEL)
        with (H / name).open('x') as stream:
            stream.write(after_text)
    fixture = json.loads((METHOD / 'masked-build-plan.json').read_bytes())
    fixture['label'] = LABEL
    fixture['authorization'] = 'CPU validation fixture only; not an admission plan'
    fixture['test_fixture_only_not_admission'] = True
    for name in fixture['local_inputs']:
        path = package / name if name.startswith('workspace') else H / name
        fixture['local_inputs'][name] = str(path.relative_to(ROOT))
        fixture['staged_sha256'][name] = sha(path.read_bytes())
        fixture['staged_sizes'][name] = path.stat().st_size
    fixture['runner_source_sha256'] = fixture['staged_sha256']['build-controller.py']
    (H / 'validation-fixture.json').write_text(json.dumps(fixture, indent=2) + '\n')
    report['unchanged_method_sources'] = reused
    report['coordination_changes_only'] = ['controller label', 'external verifier label']
    (H / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
