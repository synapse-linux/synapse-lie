# SPDX-License-Identifier: MIT
"""CPU-only bounded archive controls and pre-network collector refusal."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('collector', H / 'collect-build.py')
collector = importlib.util.module_from_spec(spec);spec.loader.exec_module(collector)
safe = collector.extract_module()
pins = json.loads((H / 'collector-helper-preservation.json').read_bytes())
source = (H / 'safe-extraction.py').read_text()
for name, digest in pins['exact_function_body_sha256'].items():
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest() == digest


def stream(rows):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w') as archive:
        for name, body, kind in rows:
            item = tarfile.TarInfo(name);item.size = len(body);item.type = kind
            archive.addfile(item, io.BytesIO(body))
    output.seek(0)
    return output


label = 'CPU-fixture-only'
rows = [(label, b'', tarfile.DIRTYPE), (label + '/input.txt', b'bounded', tarfile.REGTYPE)]
limits = dict(per_file_bytes=16, uncompressed_bytes=32)
refused = []
with tempfile.TemporaryDirectory(prefix='q8-archive-contract-CPU-') as temp:
    root = Path(temp)
    good = root / 'good';good.mkdir()
    result = safe.extract_archive(stream(rows), good, label, limits)
    assert result == dict(headers=2, file_bytes=7) and (good / label / 'input.txt').read_bytes() == b'bounded'
    variants = [
        ('absolute', [('/absolute', b'x', tarfile.REGTYPE)], limits),
        ('other-prefix', [('other/file', b'x', tarfile.REGTYPE)], limits),
        ('parent', [(label + '/../escape', b'x', tarfile.REGTYPE)], limits),
        ('duplicate', rows + rows[1:], limits),
        ('symlink', [(label + '/link', b'', tarfile.SYMTYPE)], limits),
        ('hardlink', [(label + '/link', b'', tarfile.LNKTYPE)], limits),
        ('fifo', [(label + '/pipe', b'', tarfile.FIFOTYPE)], limits),
        ('per-file', rows, dict(per_file_bytes=6, uncompressed_bytes=32)),
        ('total', rows, dict(per_file_bytes=16, uncompressed_bytes=6)),
        ('root-file', [(label, b'x', tarfile.REGTYPE)], limits),
        ('directory-payload', [(label, b'x', tarfile.DIRTYPE)], limits),
    ]
    for name, bad, bound in variants:
        target = root / name;target.mkdir()
        try:safe.extract_archive(stream(bad), target, label, bound)
        except (ValueError, AssertionError, tarfile.TarError):refused.append(name)
        else:raise AssertionError('Unsafe collection accepted: ' + name)

assert not (H / 'actual-masked-build-driver-result.json').exists()
process = subprocess.run([sys.executable, '-B', str(H / 'collect-build.py')], capture_output=True, text=True, timeout=15)
assert process.returncode == 1 and 'Keeper has not terminated; no evidence transfer' in process.stderr
assert not (H / 'collected.tar.zst').exists()
report = dict(passed=True, CPU_only=True, exact_reused_bounded_extraction_functions=2,
    actual_synthetic_archive_extraction=True, unsafe_archive_mutants_refused=len(refused),
    refusal_names=refused, actual_unstarted_scope_collector_CLI_exit=process.returncode,
    refusal_before_SSH=True, actual_remote_evidence_collected=False, GPU_used=False, future_grant=False)
with (H / 'collector-contract-checks.json').open('x') as output:
    json.dump(report, output, indent=2);output.write('\n')
print(json.dumps(report))
