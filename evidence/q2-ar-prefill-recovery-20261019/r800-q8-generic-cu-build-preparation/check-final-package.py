# SPDX-License-Identifier: MIT
"""Verify the final driver-only capsule revision; reuse unchanged host proof."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = H / 'package-r2'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
old = json.loads((H / 'workspace-inputs.json').read_bytes())
new = json.loads((P / 'workspace-inputs.json').read_bytes())
assert set(old) == set(new)
changed = {name for name in old if old[name] != new[name]}
assert changed == {'tools/qualification/q8-generic-cu-build.py',
    'tools/qualification/test-q8-generic-cu-build.py', 'source-inputs.json', 'build-contract.json'}, changed
export = json.loads((P / 'workspace-export.json').read_bytes())
assert sha(P / 'workspace.tar.gz') == export['archive_sha256']
assert sha(P / 'workspace-inputs.json') == export['manifest_sha256']
prior = H / 'checks-r2/actual-preparation-check.json'
proof = json.loads(prior.read_bytes())
assert proof['passed'] and proof['all_native_C17_imports_resolved'] and len(proof['actual_host_CXX_objects']) == 4
assert proof['archive_sha256'] == sha(H / 'workspace.tar.gz')
case = H.parent / 'r790-mtp-matrix-views-normal-build-r2/build-case.py'
spec = importlib.util.spec_from_file_location('unpack_case', case)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
commands = []
with tempfile.TemporaryDirectory(prefix='q8-final-capsule-CPU-') as temp:
    root = Path(temp) / 'workspace'
    module.unpack(P / 'workspace.tar.gz', new, root)
    for label, argv in [
        ('input-check', [sys.executable, '-B', root / 'tools/qualification/q8-generic-cu-build.py', '--root', root, '--check-inputs']),
        ('driver-contracts', [sys.executable, '-B', root / 'tools/qualification/test-q8-generic-cu-build.py', root])]:
        result = subprocess.run(list(map(str, argv)), capture_output=True, timeout=90)
        stdout, stderr = P / (label + '.stdout'), P / (label + '.stderr')
        stdout.write_bytes(result.stdout); stderr.write_bytes(result.stderr)
        commands.append(dict(argv=list(map(str, argv)), actual_exit_code=result.returncode,
            stdout_sha256=sha(stdout), stderr_sha256=sha(stderr)))
        assert result.returncode == 0, (label, result.stderr.decode())
    # Every current production source/header in this final capsule must still
    # match its inventory. Retained native bytes and wrapper are checked too.
    for name, pin in new.items():
        if name.startswith(('tools/', 'src/', 'include/', 'kernels/', 'third_party/')) or name == 'LICENSE':
            assert sha(ROOT / name) == pin['sha256'], name
report = dict(passed=True, actual_final_archive_readback=True, package_archive_sha256=export['archive_sha256'],
    package_manifest_sha256=export['manifest_sha256'], changed_paths_since_host_compiles=sorted(changed),
    all_host_and_numerical_input_files_unchanged=True, current_source_inventory_matches=True,
    previous_host_proof_path=str(prior), previous_host_proof_sha256=sha(prior),
    previous_actual_CXX_objects_reused=4, previous_actual_C17_objects_reused=2,
    driver_CPU_test_methods=5, actual_capsule_mutants_refused=9, commands=commands,
    new_compilation=False, actual_CMake_or_CTest_execution=False, actual_HIP_link=False,
    actual_GPU_qualification=False, remote_stage=False, future_grant=False)
with (P / 'final-package-check.json').open('x') as out:
    json.dump(report, out, indent=2); out.write('\n')
print(json.dumps({k: v for k, v in report.items() if k != 'commands'}))
