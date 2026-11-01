# SPDX-License-Identifier: MIT
"""Retain actual compiler/test/audit text, excluding all numerical binaries."""
import hashlib
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-tagged-model-r714/runtime'
read = lambda path: json.loads(path.read_bytes())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
audit = read(H / 'build-receipt.json')
publication = read(H / 'publication-check.json')
assert publication['passed'] and sha(H / 'build-receipt.json') == publication['build_receipt_sha256']
for name, digest in audit['source_sha256'].items():
    assert sha(R / name) == digest, name
copies = {'compile-commands.json': B / 'compile_commands.json',
          'actual-tagged-CTest.log': R/'build/attention-tagged-model-contract-r714/Testing/Temporary/LastTest.log',
          'actual-legacy-CTest.log': R/'build/attention-legacy-model-contract-r714/Testing/Temporary/LastTest.log',
          'selected-normal-executor.cpp': R/'build/attention-tagged-model-contract-r714/executor.cpp.native'}
for name, source in copies.items():
    (H / name).write_bytes(source.read_bytes())
commands = read(H / 'compile-commands.json')
for item in commands:
    command = item['command']
    if item['file'].endswith('.c'):
        assert '-std=c17' in command
    if item['file'].endswith('.cpp'):
        assert any(flag in command for flag in ('-std=c++20','-std=gnu++20'))
    if item['file'].endswith('.hip'):
        assert '--offload-arch=gfx1151' in command
        assert any(flag in command for flag in ('-std=c++20','-std=gnu++20'))
paths, omitted, wrappers = [], [], []
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink() or path.name in (
            'preparation-retention.json', 'preparation-commit-paths.json'):
        continue
    if path.name.endswith('.raw.json') or any('retention-thermal' in part for part in path.parts):
        continue
    raw = path.read_bytes()
    relative = str(path.relative_to(R))
    try:
        text = raw.decode('utf-8')
        assert '\0' not in text and path.suffix not in ('.o', '.hsaco', '.a', '.gz', '.so')
    except (UnicodeDecodeError, AssertionError):
        omitted.append(dict(path=relative, sha256=hashlib.sha256(raw).hexdigest(),
                            bytes=len(raw), retained_locally=True))
        continue
    check = subprocess.run(['git', 'diff', '--no-index', '--check', '/dev/null', str(path)],
                           capture_output=True, cwd=R)
    assert check.returncode in (0, 1, 2, 3) and not check.stderr
    if check.stdout:
        target = path.with_name(path.name + '.raw.json')
        target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',
            original_path=relative, sha256=hashlib.sha256(raw).hexdigest(),
            utf8=text, unchanged_frozen_source=True), indent=2) + '\n')
        assert read(target)['utf8'].encode() == raw
        wrappers.append(dict(original=relative, wrapper=str(target.relative_to(R)),
                             sha256=sha(path)))
        paths.append(str(target.relative_to(R)))
    else:
        paths.append(relative)
record = dict(passed=True, CPU_only=True, GPU_used=False,
    retained_compiler_and_test_sources={name: dict(source=str(source.relative_to(R)), sha256=sha(source))
                                      for name, source in copies.items()},
    numerical_binaries_excluded_from_Git=omitted, local_raw_deleted=False,
    lossless_frozen_text_wrappers=wrappers, original_bytes_unchanged=True,
    model_PP_TG_measured=False, operator_GPU_timing_measured=False, future_grant=False)
(H / 'preparation-retention.json').write_text(json.dumps(record, indent=2) + '\n')
paths.append(str((H / 'preparation-retention.json').relative_to(R)))
(H / 'preparation-commit-paths.json').write_text(json.dumps(paths, indent=2) + '\n')
print(json.dumps(dict(passed=True, text_files=len(paths), wrappers=len(wrappers),
    omitted_binary_files=len(omitted), GPU_used=False,
    retained_text_bytes=sum((R / path).stat().st_size for path in paths))))
