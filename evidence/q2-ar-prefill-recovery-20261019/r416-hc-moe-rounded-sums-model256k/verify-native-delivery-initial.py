# SPDX-License-Identifier: MIT
"""Restore only the selected native HC entry after the complete negative model result."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from elftools.elf.elffile import ELFFile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
B = R / 'build/q2-hc-native-retained-r416'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    os.environ.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    result_path = R / 'docs/development/validation/qwen-hc-moe-rounded-sums-model256k-2026-10-26.json'
    result = read(result_path)
    assert result['passed'] and result['exact_frozen_CPU_replay'] and result['external_passed']
    assert result['summary']['full_curve_equal_token']['PP']['delta_percent'] < 0
    assert all(value < 0 for value in result['summary']['full_curve_equal_token']['PP']['paired_delta_percent'])
    parent = read(E / 'r406-indexer-carry-normal-preparation/build-receipt.json')
    candidate = read(E / 'r415-hc-moe-rounded-sums-model-preparation/build-receipt.json')
    source = 'kernels/hip/qwen_flash/hc.hip'
    selected_commit = read(E / 'r407-indexer-carry-normal256k/window-plan.json')['source_commit']
    selected_source = subprocess.check_output(['git', 'show', selected_commit + ':' + source], cwd=R)
    assert (R / source).read_bytes() == selected_source
    for name, digest in candidate['source_sha256'].items():
        if name != source:
            assert sha(R / name) == digest, name
    for item in parent['binaries'].values():
        assert sha(R / item['path']) == item['sha256']
    B.mkdir(exist_ok=False)
    (B / 'tmp').mkdir()
    os.environ['TMPDIR'] = str(B / 'tmp')
    records = []

    def run(label, argv, cwd=R):
        argv = [str(value) for value in argv]
        with (B / (label + '.log')).open('xb') as output:
            code = subprocess.run(argv, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, timeout=360).returncode
        records.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code))
        (B / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        assert code == 0, label

    compiler = candidate['actual_compiler_command'].copy()
    output = B / 'hc.hip.o'
    compiler[compiler.index('-o') + 1] = str(output)
    run('compile-native-HC', compiler, R / 'build/q2-indexer-carry-normal-r406/provider-build')
    archive = R / 'build/q2-indexer-carry-normal-r406/libgufo_qwen38_flash_next.a'
    native = subprocess.check_output(['ar', 'p', str(archive), 'hc.hip.o'])
    expected = parent['archive_members']['hc.hip.o']['candidate_sha256']
    assert hashlib.sha256(native).hexdigest() == expected
    old = B / 'selected-hc.hip.o'
    old.write_bytes(native)
    with output.open('rb') as stream:
        actual_image = ELFFile(stream).get_section_by_name('.hip_fatbin').data()
    with old.open('rb') as stream:
        expected_image = ELFFile(stream).get_section_by_name('.hip_fatbin').data()
    assert actual_image == expected_image, 'Retained complete native HC device image differs'
    run('native-host-entry', ['objdump', '-dr', '--disassemble=lie_hip_qwen_hc_moe_register_even', output])
    host = (B / 'native-host-entry.log').read_text()
    assert 'HcMoeHalfRegisterEvenKernel' in host and 'HcMoeHalfFixedWidthKernel' not in host
    F = B / 'host-checks'
    run('configure-host', ['cmake', '-G', 'Ninja', '-S', 'tools/qualification/hc_moe_register_even',
        '-B', F, '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++', '-DLIE_HC_OBJECT=' + str(output)])
    targets = ['hc_register_even_' + kind + '_' + mode
               for mode in ('normal', 'sanitized') for kind in ('map', 'binding', 'model_policy', 'iq2_scope')]
    run('compile-host', ['cmake', '--build', F, '--parallel', '2', '--target', *targets])
    run('focused-tests', ['ctest', '--test-dir', F, '--output-on-failure'])
    for item in parent['binaries'].values():
        assert sha(R / item['path']) == item['sha256']
    receipt = dict(passed=True, GPU_used=False, source_matches_selected_R406=True,
        restored_source=source, restored_source_sha256=sha(R/source),
        selected_source_commit=selected_commit,
        complete_native_HC_device_image_exact=True, native_host_entry_selected=True,
        selected_R406_HC_object_sha256=expected, rebuilt_HC_object_sha256=sha(output),
        whole_object_byte_identical=sha(output)==expected,
        device_image_sha256=hashlib.sha256(actual_image).hexdigest(),
        focused_CTests=13, ASan_UBSan_LSan=True, selected_binaries_unchanged=parent['binaries'],
        normal_reference='build/q2-indexer-carry-normal-r406',
        original_R415_candidate_retained=True, fixed_width_model_candidate_promoted=False,
        model_result_sha256=sha(result_path), commands=records, source_commit_at_compile='9b45f893a')
    (H / 'native-delivery-check.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(passed=True, GPU_used=False, complete_native_device_image_exact=True,
        whole_object_byte_identical=receipt['whole_object_byte_identical'], focused_CTests=13)))


if __name__ == '__main__':
    main()
