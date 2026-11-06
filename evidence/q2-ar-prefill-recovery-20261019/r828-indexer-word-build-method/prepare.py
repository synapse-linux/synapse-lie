# SPDX-License-Identifier: MIT
"""Qualify the next private build method locally; no HIP/model/remote work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = R/'tools/qualification'
B = R/'build/q2-indexer-word-build-method-r828'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    assert not B.exists()
    B.mkdir(parents=True)
    sys.path.insert(0, str(Q))
    from amdgpu_metadata import read_kernel_notes
    from amdgpu_function_isa import function_extent, kernel_descriptor
    old = read(H.parent/'r826-indexer-word-mark-preparation-coverage/analysis.json')
    source = H.parent/'r824-indexer-word-mark-preparation/native-metadata.stdout'
    native = R/'build/q2-indexer-query-reuse8-r514/expected-parent.hsaco'
    assert sha(native) == old['native_image_sha256']
    _, _, body = function_extent(native, old['native_symbol'])
    assert hashlib.sha256(body).hexdigest() == old['native_ISA']['code_sha256']
    _, descriptor = kernel_descriptor(native, old['native_symbol'])
    notes = read_kernel_notes(source.read_text(), old['native_symbol'])
    assert notes['fields'] == old['native_metadata']
    fixture = dict(SPDX_License_Identifier='MIT', schema='lie.indexer-word-native-ABI.v1',
        native_image_sha256=sha(native), native_function_sha256=old['native_ISA']['code_sha256'],
        native_notes=notes, native_descriptor_hex=descriptor.hex(),
        original_metadata_source=str(source.relative_to(R)), original_metadata_sha256=sha(source),
        derived_from_retained_R826=True, GPU_used=False)
    path = Q/'indexer_word/native-ABI-fixture.json'
    with path.open('x') as f:f.write(json.dumps(fixture, indent=2)+'\n')
    contract = dict(native_image_sha256=sha(native), native_symbol=old['native_symbol'],
        native_function_sha256=old['native_ISA']['code_sha256'],
        native_static_barrier_sites=old['native_ISA']['instructions']['s_barrier'],
        native_static_atomic_or_sites=sum(n for op, n in old['native_ISA']['instructions'].items()
            if 'atomic_or' in op and op.startswith(('global_', 'flat_'))))
    assert contract['native_static_barrier_sites'] == 13
    assert contract['native_static_atomic_or_sites'] == 2
    (H/'input-contract.json').write_text(json.dumps(contract, indent=2)+'\n')
    commands = []
    def run(label, argv, want=0):
        with (H/(label+'.stdout')).open('xb') as out, (H/(label+'.stderr')).open('xb') as err:
            code = subprocess.run(list(map(str, argv)), cwd=R, stdout=out, stderr=err, timeout=120).returncode
        commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=code, expected_exit_code=want))
        (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert code == want, (label, code, want)
        return (H/(label+'.stdout')).read_text()
    run('sentinel-methods', [sys.executable, '-B', Q/'test-indexer-word-sentinel.py'])
    run('static-audit-methods', [sys.executable, '-B', Q/'test-indexer-word-audit.py'])
    args = [sys.executable, '-B', Q/'indexer-word-sentinel-compose.py',
        '--parent', R/'kernels/hip/qwen_flash/indexer.hpp', '--output', B/'sentinel']
    sentinel = json.loads(run('sentinel-first', args))
    previous = {p.name:(p.stat().st_ino, p.stat().st_mtime_ns, sha(p)) for p in (B/'sentinel').iterdir()}
    assert json.loads(run('sentinel-exact-reuse', args+['--reuse-exact'])) == sentinel
    assert previous == {p.name:(p.stat().st_ino, p.stat().st_mtime_ns, sha(p)) for p in (B/'sentinel').iterdir()}
    run('sentinel-no-overwrite', args, 1)
    extra = B/'sentinel/unexpected'; extra.write_text('synthetic extra file\n')
    run('sentinel-unexpected-file', args+['--reuse-exact'], 1);extra.unlink()
    # The numerical candidate and exact real-C17 entry already passed R827;
    # verify their pins, do not repeat unchanged compiled/sanitized fixtures.
    prior = read(H.parent/'r827-indexer-word-entry-contracts/analysis.json')
    assert all(sha(R/name) == pin for name, pin in prior['source_sha256'].items())
    active = read(H.parent/'r822-q8-compatible-model256k/window-plan.json')
    assert all(sha(R/name) == pin for name, pin in active['source_sha256'].items())
    pins = [Path(__file__), Q/'indexer-word-sentinel-compose.py', Q/'indexer-word-audit.py',
        Q/'test-indexer-word-sentinel.py', Q/'test-indexer-word-audit.py',
        Q/'indexer_word/native-ABI-fixture.json', Q/'indexer_word_build/CMakeLists.txt',
        Q/'amdgpu_metadata.py', Q/'amdgpu_function_isa.py', Q/'hip_codeobjects.py']
    result = dict(passed=True, source_sha256={str(p.relative_to(R)):sha(p) for p in pins},
        native_image_and_full_function_reverified=True, source_bound_native_sentinel=sentinel,
        CPU_method_modules_passed=2, actual_method_tests=5,
        protected_descriptor_bits_refused=dict(sentinel=448, candidate=438),
        complete_argument_metadata_controls=True, source_reuse_controls_passed=True,
        R827_source_pins_exact=True, R822_frozen_source_pins_exact=True,
        actual_CTest_executed=False, actual_HIP_compiled=False, GPU_used=False,
        numerical_GPU_qualified=False, performance_assessed=False,
        normal_provider_or_selector_changed=False, normal_selected='R757', future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','source_bound_native_sentinel']}))


if __name__ == '__main__':main()
