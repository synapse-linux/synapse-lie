# SPDX-License-Identifier: MIT
"""Review saved HC build artifacts; preserve the original failed scope."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

H = Path(__file__).resolve().parent
PARENT = H.parent
LABEL = 'lie-hc-down-panel-pair-client-build-20261107-r856'
ROOT = PARENT/LABEL
WORKSPACE = ROOT/'workspace'
REMOTE = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL/'workspace'


def main():
    spec = importlib.util.spec_from_file_location('corrected_hc_build_reader', H/'corrected-build-reader.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    verification = reader.read(PARENT/'verification.json')
    external = reader.read(PARENT/'external-check.json')
    strong = reader.read(ROOT/'strong-closure.json')
    release = reader.read(ROOT/'release.json')
    assert not verification['passed'] and verification['external_passed'] and external['passed']
    assert not strong['passed'] and not release['passed']
    assert reader.sha(ROOT/'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
    assert reader.sha(ROOT/'release.json') == verification['release_sha256'] == external['release_sha256']
    for name, digest in strong['artifact_hashes'].items():
        assert reader.sha(ROOT/name) == digest, name
    contract = reader.inputs(WORKSPACE)
    journal = reader.read(WORKSPACE/'build/commands.json')
    assert [row['name'] for row in journal] == ['configure', 'compile', 'CTest']
    assert all(row['actual_exit_code'] == 0 and not row['timed_out'] for row in journal)
    assert reader.tests(WORKSPACE/'build/component-tests.xml') == 1
    command_file = WORKSPACE/'build/component/compile_commands.json'
    commands = reader.commands(command_file, REMOTE)
    rejected = 0
    with tempfile.TemporaryDirectory(prefix='lie-hc-compile-record-') as temporary:
        for index, transform in [(0, lambda text: text.replace('--offload-arch=gfx1151', '--offload-arch=gfx1100')),
                                 (0, lambda text: text.replace('-std=c++20', '-std=c++17')),
                                 (1, lambda text: text.replace('/usr/bin/c++', '/opt/rocm/llvm/bin/clang++')),
                                 (2, lambda text: text.replace('-std=c17', '-std=c11'))]:
            bad = copy.deepcopy(commands)
            bad[index]['command'] = transform(bad[index]['command'])
            assert bad[index]['command'] != commands[index]['command']
            path = Path(temporary)/('bad'+str(rejected)+'.json')
            path.write_text(json.dumps(bad))
            try:
                reader.commands(path, REMOTE)
            except AssertionError:
                rejected += 1
            else:
                raise AssertionError('Invalid actual-command mutation accepted')
    binary = WORKSPACE/'build/component/lie-hc-down-panel-pair-qualify'
    images = reader.linked_images(WORKSPACE, binary, H/'linked-images', contract)
    result = dict(passed=True, original_build_driver_exit_code=1,
        original_build_scope_passed=False, original_failure_preserved=True,
        diagnosis='The helper required a HIP offload flag on the CXX capture wrapper; actual CMake builds one HIP, one CXX and three C17 units.',
        configure_exit_code=0, compile_exit_code=0, actual_CTests=1, CTest_exit_code=0,
        numerical_translation_units_compiled=0, fixture_HIP_translation_units_compiled=1,
        host_CPP_translation_units_compiled=1, C17_translation_units_compiled=3,
        saved_artifact_hashes_verified=len(strong['artifact_hashes']),
        actual_command_faults_refused=rejected,
        recorded_source_root=str(REMOTE), collected_source_root=str(WORKSPACE),
        path_relocation_only_for_recorded_compile_source_validation=True,
        actual_complete_images_reverified=True, exact_linked_images=images,
        function_symbols=contract['function_symbols'],
        binary=dict(path=str(binary.relative_to(PARENT)), sha256=reader.sha(binary), bytes=binary.stat().st_size),
        masked_build_info_executed=False, numerical_GPU_qualified=False,
        performance_measured=False, new_build_or_CTest=False, GPU_used=False,
        source_sha256={name: reader.sha(H/name) for name in
                       ['corrected-build-reader.py', 'original-build-reader.py', 'reconcile-saved-link.py']},
        future_grant=False)
    with (H/'corrected-saved-CPU-artifact-review.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
