# SPDX-License-Identifier: MIT
"""Local masked source/ISA/C17 block; no remote build or GPU execution."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
E = H.parent
R = H.parents[2]
B = R/'build/q2-indexer-word-mark-r826'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    assert not B.exists(), 'Do not replace retained preparation evidence'
    B.mkdir(parents=True)
    commands = []

    def run(label, argv, *, env=None):
        with (H/(label+'.stdout')).open('xb') as out, (H/(label+'.stderr')).open('xb') as err:
            code = subprocess.run(list(map(str, argv)), cwd=R, stdout=out, stderr=err,
                                  env=env, timeout=120).returncode
        commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=code))
        (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert code == 0, (label, code)
        return (H/(label+'.stdout')).read_text()

    composer_path = R/'tools/qualification/indexer-word-mark-compose.py'
    composer = load(composer_path, 'word_mark_source_composer')
    parent = R/'kernels/hip/qwen_flash/indexer.hpp'
    generated, composition = composer.compose(parent.read_bytes())
    (B/'indexer-word-mark.hip').write_bytes(generated)
    (H/'composition.json').write_text(json.dumps(composition, indent=2)+'\n')
    refused = []
    for label, raw in [('empty', b''), ('truncated', parent.read_bytes()[:-1]),
                       ('changed-body', parent.read_bytes().replace(b'0xFFFFFFFFu', b'0xFFFFFFFEu', 1)),
                       ('already-composed', generated), ('duplicate-body', parent.read_bytes()*2)]:
        try:
            composer.compose(raw)
        except ValueError:
            refused.append(label)
        else:
            raise AssertionError('Accepted altered numerical parent: '+label)
    old = read(E/'r516-indexer-query-reuse8-component/window-plan.json')
    image = R/old['local_inputs']['expected-parent.hsaco']
    assert sha(image) == old['staged_sha256']['expected-parent.hsaco']
    current = read(E/'r821-q8-compatible-model-build/analysis.json')
    for arm in ('control', 'candidate'):
        q = current['binaries'][arm]['captured']
        assert sha(R/q['path']) == q['sha256']
        assert q['images']['sha256_counts'][sha(image)] == 1
    # Parse the actual tool result, requiring its successful exit, target and
    # exactly one reached mark function. Never infer absence from a search miss.
    prior = E/'r824-indexer-word-mark-preparation'
    records = read(prior/'commands.json')
    assert records == [dict(label='native-metadata', argv=['llvm-readelf','--notes',str(image)], actual_exit_code=0)]
    assert read(prior/'preparation-thermal/result.json')['child_exit_code'] == 1
    notes_file = prior/'native-metadata.stdout'
    notes = notes_file.read_text()
    metadata_reader = load(R/'tools/qualification/amdgpu_metadata.py', 'shared_llvm_note_reader')
    symbol = '_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj'
    parsed = metadata_reader.read_kernel_notes(notes, symbol)
    row = parsed['fields']
    note_refusals = []
    mutants = [notes.replace('gfx1151', 'gfx1100'), notes.replace(symbol, symbol+'wrong'),
               notes.replace('amdhsa.kernels:', 'missing:'),
               notes.replace('    .vgpr_count:     45', '    .vgpr_count:     true'),
               notes + '\namdhsa.kernels:\n',
               notes.replace('    .private_segment_fixed_size: 0', '    .private_segment_fixed_size: 0\n    .private_segment_fixed_size: 0')]
    for i, text in enumerate(mutants):
        assert text != notes
        try: metadata_reader.read_kernel_notes(text, symbol)
        except ValueError: note_refusals.append(i)
        else: raise AssertionError('Accepted malformed native metadata')
    (H/'retained-metadata.json').write_text(json.dumps(dict(passed=True,
        prior_actual_metadata_exit=0, original_preparation_failure_preserved=True,
        notes_sha256=sha(notes_file), source=str(notes_file.relative_to(R)),
        no_successful_tool_replay=True, metadata_negative_controls=note_refusals),indent=2)+'\n')
    assert row['.wavefront_size'] == 32 and row['.vgpr_count'] == 45
    assert row['.group_segment_fixed_size'] == 17456 and row['.private_segment_fixed_size'] == 0
    symbol = row['.name']
    ISA_prior = E/'r825-indexer-word-mark-preparation-retry'
    prior_commands = read(ISA_prior/'commands.json')
    assert prior_commands == [dict(label='native-mark-ISA', argv=['llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(image)],actual_exit_code=0)]
    assembly_file = ISA_prior/'native-mark-ISA.stdout'
    assembly = assembly_file.read_text()
    (H/'retained-ISA.json').write_text(json.dumps(dict(passed=True,source=str(assembly_file.relative_to(R)),sha256=sha(assembly_file),prior_actual_exit_code=0,no_successful_tool_replay=True),indent=2)+'\n')
    sys.path.insert(0, str(R/'tools/qualification'))
    from amdgpu_function_isa import count_function
    isa = count_function(image, symbol, assembly)
    assert isa['full_function_byte_coverage'] and isa['instruction_packets'] > 0
    assert any('atomic_or' in name for name in isa['instructions'])
    assert any(name.startswith('s_barrier') for name in isa['instructions'])
    # Removing only printed alignment is valid; removing a real return and
    # all following instruction bytes must fail complete ELF-extent coverage.
    padding_only = count_function(image, symbol, assembly[:-1000])
    assert padding_only['code_sha256'] == isa['code_sha256']
    assert padding_only['instruction_packets'] == isa['instruction_packets']
    ISA_refused = []
    for label, wrong_symbol, text in [('truncated-actual-function', symbol, assembly[:assembly.index('s_endpgm')]),
                                    ('wrong-symbol', symbol+'missing', assembly)]:
        try:
            count_function(image, wrong_symbol, text)
        except ValueError:
            ISA_refused.append(label)
        else:
            raise AssertionError('Accepted malformed ISA evidence: '+label)
    cc = ['cc', '-std=c17', '-O2', '-Wall', '-Wextra', '-Werror', '-I', R/'include', R/'tests/test_qwen_indexer_word.c']
    run('compile-C17-normal', cc+['-o', B/'word-normal'])
    normal = json.loads(run('run-C17-normal', [B/'word-normal']))
    run('compile-C17-sanitized', cc+['-O1', '-g', '-fno-omit-frame-pointer',
        '-fsanitize=address,undefined', '-o', B/'word-sanitized'])
    env = dict(os.environ, ASAN_OPTIONS='detect_leaks=1:abort_on_error=1', UBSAN_OPTIONS='halt_on_error=1')
    sanitized = json.loads(run('run-C17-sanitized', [B/'word-sanitized'], env=env))
    assert normal == sanitized and normal['passed'] and not normal['GPU_used']
    assert normal['row_cases'] == 512 and normal['mutation_controls'] == 3
    probe = B/'header-cxx20.cpp'
    probe.write_text('// SPDX-License-Identifier: MIT\n#include "lie/qwen_indexer_word.h"\nint main(){return lie_qwen_indexer_word_select(1,6,1)==3?0:1;}\n')
    run('compile-header-CXX20', ['c++', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror', '-I', R/'include', probe, '-o', B/'header-cxx20'])
    run('run-header-CXX20', [B/'header-cxx20'])
    context = read(E/'r823-selected-prefill-context-costs/analysis.json')
    sources = [Path(__file__), R/'tools/qualification/amdgpu_metadata.py', composer_path, parent, R/'include/lie/qwen_indexer_word.h',
               R/'tests/test_qwen_indexer_word.c', R/'src/models/qwen_indexer_pair.c',
               R/'include/lie/qwen_indexer_pair.h', R/'tools/qualification/amdgpu_function_isa.py']
    result = dict(passed=True, source_sha256={str(p.relative_to(R)): sha(p) for p in sources},
        generated_source_sha256=sha(B/'indexer-word-mark.hip'), composition=composition,
        numerical_parent_refusals=refused, ISA_negative_controls=ISA_refused,
        native_image_sha256=sha(image), native_symbol=symbol, native_metadata=row, native_ISA=isa,
        native_image_embedded_in_both_R821_clients=True,
        current_model_loaded_mark_image_observed=False,
        C17_normal_and_ASan_UBSan_LSan1=normal, CXX20_header_passed=True,
        actual_CTest_executed=False, actual_HIP_compiled=False,
        source_cost_context=262144, native_mark_ms=context['points'][-1]['kernel_ns'][next(n for n in context['points'][-1]['kernel_ns'] if '::SelectMarkKernel(' in n)]/1e6,
        normal_provider_or_selector_changed=False, normal_selected='R757', private_default_off=True,
        GPU_used=False, model_inference=False, numerical_GPU_qualified=False,
        performance_assessed=False, normal_artifact_promoted=False, future_grant=False,
        remaining=['Bounded actual HIP build and matched ABI/resource/image audit after R822 release',
                   'Full score/mask/rank/tie/tail/empty arrays, graph argument refresh and loaded image witnesses',
                   'Complete score-plus-mark timings and exact original-model phase/context qualification before selection'])
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ['source_sha256', 'composition', 'native_metadata', 'native_ISA', 'remaining']}))


if __name__ == '__main__':
    main()
