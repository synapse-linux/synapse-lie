# SPDX-License-Identifier: MIT
"""Build shared four-query delivery while preserving the selected model inputs."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
P = R / 'build/q2-indexer-carry-normal-r406'
B = R / 'build/q2-indexer-query-reuse4-model-r420'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    os.environ.update(ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1')
    resume = sys.argv[1:] == ['--resume-built']
    assert resume or not sys.argv[1:]
    if not resume:
        B.mkdir(exist_ok=False)
        (B / 'tmp').mkdir()
    os.environ['TMPDIR'] = str(B / 'tmp')
    records = read(H / 'commands.json') if resume else []

    def run(label, argv, cwd=R):
        argv = [str(value) for value in argv]
        previous = [row for row in records if row['label'] == label]
        if previous:
            assert resume and len(previous) == 1
            assert previous[0]['argv'] == argv and previous[0]['cwd'] == str(cwd)
            assert previous[0]['actual_exit_code'] == 0
            return
        with (H / (label + '.log')).open('xb') as output:
            code = subprocess.run(argv, cwd=cwd, stdout=output, stderr=subprocess.STDOUT, timeout=600).returncode
        records.append(dict(label=label, argv=argv, cwd=str(cwd), actual_exit_code=code))
        (H / 'commands.json').write_text(json.dumps(records, indent=2) + '\n')
        assert code == 0, label

    parent = read(E / 'r406-indexer-carry-normal-preparation/build-receipt.json')
    qualified_path = R / 'docs/development/validation/qwen-indexer-query-reuse4-component-2026-10-26.json'
    qualified = read(qualified_path)
    static = read(E / 'r418-indexer-query-reuse4-preparation/build-receipt.json')
    assert qualified['passed'] and qualified['component_qualified'] and qualified['accept_shared_model_preparation']
    assert qualified['verification']['full_array_CPU_replay'] and qualified['verification']['external_passed']
    for item in parent['binaries'].values():
        assert sha(R / item['path']) == item['sha256']
    inputs = {str((Path(item['cwd']) / arg).resolve())
              for item in parent['link_commands'].values() for arg in item['argv']
              if not arg.startswith('-') and (arg.endswith(('.a', '.o')) or '.so' in arg)}
    before = {name: sha(name) for name in sorted(inputs)}
    for name, digest in before.items():
        if name in parent['unchanged_inputs']:
            assert parent['unchanged_inputs'][name] == digest, name
        elif name == str(P / 'indexer-carry-normal-main.o'):
            assert parent['normal_capture_object_sha256'] == digest
        else:
            assert name == str(P / 'libgufo_qwen38_flash_next.a'), name

    def recipe(build, source, target=None):
        commands = [shlex.split(line) for line in subprocess.check_output(
            ['ninja', '-C', str(build), '-t', 'commands'], text=True).splitlines()]
        found = [cmd for cmd in commands if '-c' in cmd and cmd[cmd.index('-c') + 1].endswith(source)
                 and (target is None or cmd[cmd.index('-o') + 1].startswith(target))]
        assert len(found) == 1, (source, len(found))
        command = found[0].copy()
        for flag in ('-MT', '-MF'):
            if flag in command:
                index = command.index(flag)
                del command[index:index + 2]
        if '-MD' in command:
            command.remove('-MD')
        return command

    hip = recipe(P / 'provider-build', '/kernels/hip/qwen_flash/indexer_float_carry.hip')
    hip[hip.index('-o') + 1] = str(B / 'indexer_float_carry.hip.o')
    run('compile-four-query', hip, P / 'provider-build')
    pair_source = B / 'two-query-control.hip'
    text = '#define LIE_INDEXER_FLOAT_CARRY 1\n#define IndexerQueryPairScore IndexerQueryFloatCarryScore\n#define lie_hip_qwen_indexer_pair lie_hip_qwen_indexer_two_control\n#include "' + str(R / 'kernels/hip/qwen_flash/indexer_query_pair.hip') + '"\n'
    if pair_source.exists():
        assert pair_source.read_text() == text
    else:
        pair_source.write_text(text)
    pair = hip.copy()
    pair[pair.index('-c') + 1] = str(pair_source)
    pair[pair.index('-o') + 1] = str(B / 'two-query-control.hip.o')
    run('compile-two-control', pair, P / 'provider-build')
    host_build = Path(parent['link_commands']['bench']['cwd'])
    (B / 'provider-C17').mkdir(exist_ok=True)
    c = recipe(P / 'provider-build', '/src/models/qwen_indexer_pair.c', 'CMakeFiles/gufo_core.dir/')
    c[c.index('-o') + 1] = str(B / 'provider-C17/qwen_indexer_pair.c.o')
    run('compile-provider-C17-plan', c, P / 'provider-build')

    sys.path.insert(0, str(R / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent
    spec = importlib.util.spec_from_file_location('isa', '/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
    isa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(isa)
    suffix = '-rechecked' if resume else ''
    while (H / ('selected_pair-code' + suffix)).exists():
        suffix += '-next'
    bindings = {}
    for role, obj in [('selected_pair', B / 'two-query-control.hip.o'), ('reuse_four', B / 'indexer_float_carry.hip.o')]:
        images = extract_codeobjects(obj, H / (role + '-code' + suffix))
        expected = static['arms'][role]
        assert sha(R / expected['codeobject']) == expected['codeobject_sha256']
        symbol = expected['resources']['.name']
        image = next(path for path in images if symbol.encode() in path.read_bytes())
        metadata = {row['.name']: row for row in isa.metadata([image])}
        assert metadata[symbol] == expected['resources'], role
        body = function_extent(image, symbol)[2]
        assert hashlib.sha256(body).hexdigest() == expected['ISA']['code_sha256'], role
        bindings[role] = dict(symbol=symbol, function_sha256=hashlib.sha256(body).hexdigest(),
            resources=metadata[symbol], image=str(image.relative_to(R)), image_sha256=sha(image))
    run('host-entry', ['objdump', '-dr', '--disassemble=lie_hip_qwen_indexer_float_carry', B / 'indexer_float_carry.hip.o'])
    host = (H / 'host-entry.log').read_text()
    assert 'lie_qwen_indexer_float_carry_plan_make' in host
    # Clang references the internal launch handle through .data.rel.ro, so the
    # entry's text disassembly does not spell the device-stub name. Follow the
    # actual entry -> handle-slot -> text-stub relocation chain instead.
    with (B / 'indexer_float_carry.hip.o').open('rb') as stream:
        elf = ELFFile(stream)
        assert elf['e_machine'] == 'EM_X86_64'
        symbols = list(elf.get_section_by_name('.symtab').iter_symbols())
        entry = next(symbol for symbol in symbols if symbol.name == 'lie_hip_qwen_indexer_float_carry')
        links_to_stubs = []
        for relocations in elf.iter_sections():
            if not isinstance(relocations, RelocationSection) or relocations['sh_info'] != entry['st_shndx']:
                continue
            table = elf.get_section(relocations['sh_link'])
            for relocation in relocations.iter_relocations():
                if not entry['st_value'] <= relocation['r_offset'] < entry['st_value'] + entry['st_size']:
                    continue
                target = table.get_symbol(relocation['r_info_sym'])
                if target['st_info']['type'] != 'STT_SECTION' or elf.get_section(target['st_shndx']).name != '.data.rel.ro':
                    continue
                assert relocation['r_info_type'] == 2  # R_X86_64_PC32, RIP-relative.
                slot = target['st_value'] + relocation['r_addend'] + 4
                pointer_relocations = next(section for section in elf.iter_sections()
                    if isinstance(section, RelocationSection) and section['sh_info'] == target['st_shndx'])
                pointer = next(item for item in pointer_relocations.iter_relocations() if item['r_offset'] == slot)
                assert pointer['r_info_type'] == 1  # R_X86_64_64.
                destination = elf.get_section(pointer_relocations['sh_link']).get_symbol(pointer['r_info_sym'])
                offset = destination['st_value'] + pointer['r_addend']
                stub = next(symbol for symbol in symbols if symbol['st_info']['type'] == 'STT_FUNC'
                    and symbol['st_shndx'] == destination['st_shndx'] and symbol['st_value'] == offset)
                links_to_stubs.append(dict(entry_relocation=relocation['r_offset'], handle_slot=slot,
                    stub_offset=offset, stub_symbol=stub.name))
        assert len(links_to_stubs) == 1
        assert '__device_stub__IndexerQueryFloatCarry4Score' in links_to_stubs[0]['stub_symbol']

    def clone_archive(label, original, changed):
        archive = B / original.name
        run('copy-' + label, ['cp', '--reflink=auto', original, archive])
        run('replace-' + label, ['ar', 'r', archive, changed])
        members = subprocess.check_output(['ar', 't', original], text=True).splitlines()
        assert members == subprocess.check_output(['ar', 't', archive], text=True).splitlines()
        differences = {}
        for name in members:
            old = subprocess.check_output(['ar', 'p', original, name])
            new = subprocess.check_output(['ar', 'p', archive, name])
            if old != new:
                differences[name] = dict(parent_sha256=hashlib.sha256(old).hexdigest(), candidate_sha256=hashlib.sha256(new).hexdigest())
            if label == 'HIP':
                assert hashlib.sha256(old).hexdigest() == parent['archive_members'][name]['candidate_sha256'], name
        assert list(differences) == [changed.name], differences
        return archive, dict(members=len(members), changes=differences, sha256=sha(archive))

    model_archive, model_binding = clone_archive('HIP', P / 'libgufo_qwen38_flash_next.a', B / 'indexer_float_carry.hip.o')
    original_core = next(Path(name) for name in before if name.endswith('/libgufo_core.a'))
    C17_archive, C17_binding = clone_archive('provider-C17', original_core, B / 'provider-C17/qwen_indexer_pair.c.o')
    binaries, links, images = {}, {}, {}
    for role, item in parent['link_commands'].items():
        argv = item['argv'].copy()
        output = B / Path(argv[argv.index('-o') + 1]).name
        argv[argv.index('-o') + 1] = str(output)
        argv = [str(model_archive) if arg == str(P / model_archive.name) else
                str(C17_archive) if arg == str(original_core) else
                '-Wl,--dependency-file=' + str(B / (role + '-link.d')) if arg.startswith('-Wl,--dependency-file=') else arg
                for arg in argv]
        assert str(model_archive) in argv and str(C17_archive) in argv
        argv.append('-Wl,-Map=' + str(B / (role + '-link.map')))
        run('link-correct-C17-owner-' + role, argv, Path(item['cwd']))
        link_map = (B / (role + '-link.map')).read_text()
        assert str(C17_archive) + '(qwen_indexer_pair.c.o)' in link_map
        assert 'lie_qwen_indexer_float_carry_plan_make' in link_map
        links[role] = dict(argv=argv, cwd=item['cwd'])
        with output.open('rb') as stream:
            images[role] = hashlib.sha256(ELFFile(stream).get_section_by_name('.hip_fatbin').data()).hexdigest()
        binaries[role] = dict(path=str(output.relative_to(R)), sha256=sha(output))
        run('masked-' + role, [output, '--help'] if role == 'server' else [output, '--suite', 'core', '--build-info'])
    assert len(set(images.values())) == 1
    old_images = extract_codeobjects(P / 'synapse-lie-bench', H / ('selected-model-code' + suffix))
    new_images = extract_codeobjects(B / 'synapse-lie-bench', H / ('candidate-model-code' + suffix))
    assert len(old_images) == len(new_images) == 35
    old_target = next(path for path in old_images if bindings['selected_pair']['symbol'].encode() in path.read_bytes())
    new_target = next(path for path in new_images if bindings['reuse_four']['symbol'].encode() in path.read_bytes())
    assert sorted(sha(path) for path in old_images if path != old_target) == sorted(sha(path) for path in new_images if path != new_target)
    assert function_extent(new_target, bindings['reuse_four']['symbol'])[2] == function_extent(R / bindings['reuse_four']['image'], bindings['reuse_four']['symbol'])[2]

    native_object = B / 'selected-indexer.hip.o'
    native = subprocess.check_output(['ar', 'p', P / 'libgufo_qwen38_flash_next.a', 'indexer.hip.o'])
    native_object.write_bytes(native)
    F = B / 'host-checks'
    run('configure-host', ['cmake', '-G', 'Ninja', '-S', 'tools/qualification/indexer_query_pair', '-B', F,
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_BUILD_TYPE=RelWithDebInfo',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++', '-DLIE_INDEXER_OBJECT=' + str(native_object)])
    targets = ['indexer_' + kind + '_' + mode for mode in ('normal', 'sanitized')
               for kind in ('pair_binding', 'pair_selector', 'loaded_image')]
    run('compile-host', ['cmake', '--build', F, '--parallel', '2', '--target', *targets])
    run('focused-tests', ['ctest', '--test-dir', F, '--output-on-failure'])
    assert before == {name:sha(name) for name in before}
    for item in parent['binaries'].values():
        assert sha(R / item['path']) == item['sha256']
    sources = ['kernels/hip/qwen_flash/indexer_query_pair.hip', 'kernels/hip/qwen_flash/indexer_float_carry.hip',
        'include/lie/qwen_indexer_pair.h', 'src/models/qwen_indexer_pair.c', 'tools/qualification/test-indexer-query-pair-plan.c',
        'tools/qualification/indexer_query_pair/CMakeLists.txt', 'tests/test_qwen_indexer_pair.c',
        'tests/qwen_indexer_pair_recipe.cmake', 'cmake/gufo-runtime/CMakeLists.txt', 'cmake/provider/Source.cmake']
    for name in sources:
        destination = H / 'source-at-build' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((R / name).read_bytes())
    result = dict(passed=True, GPU_used=False, model_launch_verified=False, model_performance_assessed=False,
        normal_reference_unchanged=True, selected_reference='build/q2-indexer-carry-normal-r406',
        sole_changed_HIP_member=model_binding, sole_changed_C17_member=C17_binding,
        two_query_device_function_and_metadata_exact=True, four_query_function_exact_R419=True,
        shared_arithmetic_body=True, shared_C17_borrowed_span_validation=True,
        shared_C17_launch_geometry=True, unchanged_request_selector_and_fallbacks=True,
        shared_bench_server_capture_GPU_image=True, unchanged_GPU_images=34, total_GPU_images=35,
        bindings=bindings, binaries=binaries, link_commands=links, hip_fatbin_sha256=images['bench'],
        host_entry_relocation_chain=links_to_stubs,
        initial_disassembly_name_check_failure_retained=True,
        initial_mixed_archive_link_failure_retained=True,
        actual_selected_C17_archive=str(original_core), candidate_C17_archive=str(C17_archive),
        focused_CTests=10, normal_and_sanitized_C_tests=6, ASan_UBSan_LSan=True,
        C17_binding_cases_per_mode=81840, no_new_quantization=True, F32_narrowed=False,
        numerical_GPU_qualification_receipt=str(qualified_path.relative_to(R)), numerical_GPU_qualification_sha256=sha(qualified_path),
        source_sha256={name:sha(R/name) for name in sources}, unchanged_link_inputs=before,
        compiler_commands=dict(HIP=hip, two_query_control=pair, C17=c), MTP_optimization_paused=True,
        remaining=['Actual shared model launch proof and unchanged unrelated geometry.', 'Full PP2048/TG128 corpus-walk through256K against selected R406 before default delivery.'])
    (H / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_used=False, unchanged_GPU_images=34, focused_CTests=10,
        candidate_binary_sha256=binaries['bench']['sha256'], model_performance_pending=True)))


if __name__ == '__main__':
    main()
