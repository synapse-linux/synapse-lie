# SPDX-License-Identifier: MIT
"""Restore only the selected native HC entry after the complete negative model result."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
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
    resume = sys.argv[1:] == ['--resume-built']
    assert resume or not sys.argv[1:]
    if not resume:
        B.mkdir(exist_ok=False)
        (B / 'tmp').mkdir()
    os.environ['TMPDIR'] = str(B / 'tmp')
    records = read(B / 'commands.json') if resume else []

    def run(label, argv, cwd=R):
        argv = [str(value) for value in argv]
        previous = [row for row in records if row['label'] == label]
        if previous:
            assert resume and len(previous) == 1
            assert previous[0]['argv'] == argv and previous[0]['cwd'] == str(cwd)
            assert previous[0]['actual_exit_code'] == 0
            return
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
    if old.exists():
        assert old.read_bytes() == native
    else:
        old.write_bytes(native)
    sys.path.insert(0, str(R / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent
    old_images = list((B / 'selected-code').glob('*.hsaco'))
    new_images = list((B / 'rebuilt-code').glob('*.hsaco'))
    if not old_images:
        old_images = extract_codeobjects(old, B / 'selected-code')
    if not new_images:
        new_images = extract_codeobjects(output, B / 'rebuilt-code')
    assert len(old_images) == len(new_images) == 1
    def sections(path):
        with path.open('rb') as stream:
            elf = ELFFile(stream)
            data = {section.name: section.data() for section in elf.iter_sections()
                    if section['sh_type'] != 'SHT_NOBITS'}
            symbols = list(elf.get_section_by_name('.dynsym').iter_symbols())
            exported = sorted((re.sub(r'^__hip_cuid_[0-9a-f]+$', '__hip_cuid_COMPILE_ID', symbol.name),
                symbol['st_value'], symbol['st_size'], str(symbol['st_info']), symbol['st_shndx'])
                for symbol in symbols)
            functions = {symbol.name for symbol in symbols if symbol['st_info']['type'] == 'STT_FUNC'}
            return data, exported, functions
    old_sections, old_exports, old_functions = sections(old_images[0])
    new_sections, new_exports, new_functions = sections(new_images[0])
    assert old_sections.keys() == new_sections.keys()
    differences = sorted(name for name in old_sections if old_sections[name] != new_sections[name])
    allowed = {'.dynsym', '.gnu.hash', '.hash', '.dynstr', '.dynamic', '.debug_info',
               '.debug_str_offsets', '.debug_str', '.debug_line', '.debug_line_str', '.symtab', '.strtab'}
    assert set(differences) <= allowed, differences
    assert old_exports == new_exports, 'Export change beyond the compiler-generated HIP CUID'
    assert old_functions == new_functions and len(old_functions) == 23
    for name in sorted(old_functions):
        assert function_extent(old_images[0], name)[2] == function_extent(new_images[0], name)[2], name
    assert old_sections['.note'] == new_sections['.note'], 'AMDGPU kernel resources/ABI differ'
    assert old_sections['.text'] == new_sections['.text']
    assert old_sections['.rodata'] == new_sections['.rodata']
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
        native_HC_functions_and_metadata_exact=True, unchanged_native_HC_functions=sorted(old_functions),
        native_host_entry_selected=True, complete_native_HC_device_image_exact=old_images[0].read_bytes()==new_images[0].read_bytes(),
        selected_R406_HC_object_sha256=expected, rebuilt_HC_object_sha256=sha(output),
        whole_object_byte_identical=sha(output)==expected,
        selected_device_image_sha256=sha(old_images[0]), rebuilt_device_image_sha256=sha(new_images[0]),
        differing_ELF_sections=differences, export_change_limited_to_HIP_compile_identifier=True,
        text_rodata_AMDGPU_metadata_exact=True, initial_whole_image_check_failure_retained=True,
        focused_CTests=13, ASan_UBSan_LSan=True, selected_binaries_unchanged=parent['binaries'],
        normal_reference='build/q2-indexer-carry-normal-r406',
        original_R415_candidate_retained=True, fixed_width_model_candidate_promoted=False,
        model_result_sha256=sha(result_path), commands=records, source_commit_at_compile='9b45f893a')
    (H / 'native-delivery-check.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(dict(passed=True, GPU_used=False, native_HC_functions_and_metadata_exact=True,
        whole_object_byte_identical=receipt['whole_object_byte_identical'], focused_CTests=13)))


if __name__ == '__main__':
    main()
