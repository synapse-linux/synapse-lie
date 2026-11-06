# SPDX-License-Identifier: MIT
"""Verify actual CPU controls and the still-unused Q8 capsule without mutation."""
import hashlib
import json
from pathlib import Path
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    prep = json.loads((H / 'preparation.json').read_bytes())
    assert prep['passed'] and sha(H / 'check-local.py') == prep['source_sha256']
    for name, want in prep['input_sha256'].items():
        assert sha(ROOT / name) == want, name
    assert len(prep['commands']) == 4 and all(row['actual_exit_code'] == 0 for row in prep['commands'])
    for row in prep['commands']:
        stem = Path(row['argv'][-1]).stem
        assert sha(H / (stem + '.stdout')) == row['stdout_sha256']
        assert sha(H / (stem + '.stderr')) == row['stderr_sha256']
    thermal = json.loads((H / 'complete-reader-controls-thermal/result.json').read_bytes())
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert max(thermal['peak_c'].values()) < 98
    failure = json.loads((H / 'new-reader-thermal/result.json').read_bytes())
    assert failure['exit_code'] == failure['child_exit_code'] == 1
    assert "No module named 'numpy'" in (H / 'new-reader-thermal/command.log').read_text()
    capsule = H.parent / 'r800-q8-generic-cu-build-preparation/package-r2'
    archive = capsule / 'workspace.tar.gz'
    assert sha(archive) == 'db334769a75a8a2e2d75f0b32e1174cf7d056ed37c5eee3d230cd79f353aeed2'
    pins = json.loads((capsule / 'workspace-inputs.json').read_bytes())
    assert len(pins) == 78
    with tarfile.open(archive, 'r:gz') as stream:
        members = stream.getmembers()
        assert len(members) == 78 and {m.name for m in members} == set(pins)
        for member in members:
            assert member.isfile() and not member.issym() and not member.islnk()
            raw = stream.extractfile(member).read()
            assert len(raw) == member.size == pins[member.name]['bytes']
            assert hashlib.sha256(raw).hexdigest() == pins[member.name]['sha256']
        sources = json.loads(stream.extractfile('source-inputs.json').read())
    assert len(sources) == 76
    absent, matched = [], []
    for name, pin in sources.items():
        file = ROOT / name
        if not file.is_file():
            absent.append(name)
            continue
        assert file.stat().st_size == pin['bytes'] and sha(file) == pin['sha256'], name
        matched.append(name)
    assert set(absent) == {'build-normal.py', 'inputs/native-vector.hip.o', 'inputs/native-vector.hsaco'}
    assert len(matched) == 73 and 'tools/qualification/review-q2-code-reuse.py' not in pins
    out = dict(passed=True, CPU_only=True, source_sha256=sha(Path(__file__)),
        preparation_sha256=sha(H / 'preparation.json'), actual_commands=4,
        peak_C=max(thermal['peak_c'].values()), numpy_import_failure_retained=True,
        existing_numpy_used_without_install=True, Q8_capsule_sha256=sha(archive),
        Q8_all78_archive_entries_exact=True, Q8_all73_present_source_paths_exact=True,
        Q8_three_capsule_only_paths=absent, actual_CMake_or_CTest=False,
        actual_HIP_build_or_GPU_numerics=False, performance_measured=False,
        no_model_or_harness_change=True, future_grant=False)
    (H / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
