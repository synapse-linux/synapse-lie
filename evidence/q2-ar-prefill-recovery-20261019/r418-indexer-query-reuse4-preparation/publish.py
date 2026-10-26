# SPDX-License-Identifier: MIT
"""Record private preparation separately from all pending GPU measurements."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    Path(path).write_text(json.dumps(data, indent=2) + '\n')


def main():
    receipts = {name:read(H / (name + '.json')) for name in
                ('build-receipt', 'fixture-receipt', 'CPU-validation')}
    sources = {}
    for item in receipts.values():
        assert item['passed'] and not item['GPU_used']
        for name, digest in item.get('source_sha256', {}).items():
            assert sha(R / name) == digest, name
            sources[name] = digest
    thermal = {name:read(H / name / 'result.json') for name in
               ('build-thermal', 'fixture-thermal', 'validation-thermal')}
    assert all(row['exit_code'] == 0 for row in thermal.values())
    peak = max(value for item in thermal.values() for value in item['peak_c'].values())
    assert peak < 98
    build, fixture, checks = [receipts[name] for name in
                              ('build-receipt', 'fixture-receipt', 'CPU-validation')]
    assert sha(R / fixture['private_fixture']) == fixture['fixture_sha256']
    rows = []
    for role in ('native', 'selected_pair', 'rebuilt_pair', 'reuse_four'):
        arm = build['arms'][role]
        assert sha(R / arm['object']) == arm['object_sha256']
        assert sha(R / arm['codeobject']) == arm['codeobject_sha256']
        md, code = arm['resources'], arm['ISA']
        rows.append(dict(arm=role, function_bytes=code['byte_size'],
            static_instruction_packets=code['instruction_packets'],
            VGPR=md['.vgpr_count'], SGPR=md['.sgpr_count'],
            private_segment_bytes=md['.private_segment_fixed_size'],
            static_LDS_bytes=md['.group_segment_fixed_size'],
            wave_size=md['.wavefront_size'],
            global_load_packets=sum(v for k,v in code['instructions'].items() if k.startswith('global_load')),
            conversion_packets=sum(v for k,v in code['instructions'].items() if k.startswith('v_cvt')),
            function_sha256=code['code_sha256']))
    report = D / 'INDEXER-QUERY-REUSE4-PREPARATION.md'
    lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Four-query key reuse preparation — R418', '',
        'This is a private prefill candidate, not a selected model path or a GPU result.',
        'R417 attributes 96.575% of the selected profile\'s 128K-to-256K kernel-time',
        'increase to indexer score+mark. At 256K, score takes 152.738 ms and mark',
        '80.211 ms per 2048-token chunk. This experiment changes scoring reuse only.', '',
        'The original F32 queries, exactly widened F16 keys, ordered dot-product',
        'expressions and original rank/mark function are preserved. The candidate',
        'reuses each loaded key across four adjacent queries instead of two. One',
        'generated arithmetic body serves both widths; five explicit substitutions',
        'change only query ownership, its bound/unroll and the matching launch grid.',
        'Production source and all 94 active R416 source pins remain unchanged.', '',
        '## Actual compiled code', '',
        '| Arm | Function bytes | Static packets | VGPR | SGPR | Scratch bytes | LDS bytes |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append('| {} | {} | {} | {} | {} | {} | {} |'.format(row['arm'],
            row['function_bytes'], row['static_instruction_packets'], row['VGPR'], row['SGPR'],
            row['private_segment_bytes'], row['static_LDS_bytes']))
    lines += ['', 'The rebuilt two-query function and all its ABI/resource metadata match',
        'the selected R406 object exactly. Both reuse widths contain 16 global-load',
        'packets and 128 conversion packets in the static function inventory.',
        'The four-query function is larger and uses two more scalar registers;',
        'vector-register allocation and zero scratch remain unchanged. Instruction',
        'counts cover the exact ELF function extent, including return blocks and',
        'excluding alignment padding. These counts do not measure dynamic execution,',
        'occupancy, physical DRAM traffic or speed.', '',
        '## Qualification preparation', '',
        'The fixture links three distinct images: the exact current native score+mark,',
        'the exact selected two-query float-carry object, and the private four-query',
        'object. Static complete-image comparisons pass. Runtime loaded-image capture',
        'is required separately when the fixture runs; it has not run yet.', '',
        'The planned synthetic command covers 26 numerical cases, 41 full operand',
        'records, causal boundaries, empty rows, each tail residue, ties, cancellation,',
        'subnormal keys and three changed-input graph replays. Timings cover complete',
        'score+mark at 8K/32K/128K/256K, with two warmups and 12 measured rounds at',
        'each depth. All six three-arm orders are balanced. All 1008 timed full-array',
        'comparisons, slow samples and the unchanged independent F32/ranking oracle',
        'are mandatory; a favorable score-only time cannot qualify the operator.', '',
        'Five focused CPU tests pass, including ASan/UBSan/LeakSanitizer and deliberate',
        'array/ranking/log defects. Independent interval checks cover all row counts',
        '2..1024 in 18,414 additional four-query cases, and reject four malformed',
        'ownership rules. Local work was GPU-masked; peak CPU temperature was 91 C.', '',
        'These CPU checks do not establish GPU numerical parity or performance.',
        'The existing HC R416 model comparison remains active. Its terminal receipts',
        'and fresh live checks are needed before a new bounded component scope.',
        'Current selected R406 rates and all fallback paths remain unchanged.',
        'No additional quantization, F32 narrowing, model access, GPU admission,',
        'MTP resumption or performance-target completion is claimed.', '',
        '[Preparation receipt](../../../../../development/validation/qwen-indexer-query-reuse4-preparation-2026-10-26.json).']
    report.write_text('\n'.join(lines) + '\n')
    sources[str(Path(__file__).relative_to(R))] = sha(__file__)
    dest = R / 'docs/development/validation/qwen-indexer-query-reuse4-preparation-2026-10-26.json'
    result = dict(schema='synapse-lie.indexer-query-reuse4-preparation.v1', passed=True,
        GPU_used=False, numerical_GPU_qualified=False, performance_assessed=False,
        production_default_changed=False, selected_reference='build/q2-indexer-carry-normal-r406',
        axis='reuse per byte loaded; adjacent query ownership2 to4',
        stage_attribution=build['stage_attribution'], stage_attribution_sha256=build['attribution_sha256'],
        retained_pair_instructions_and_metadata_exact=True,
        original_arithmetic_source_preserved=True, arithmetic_F32_narrowed=False,
        prototype_source_substitutions=build['source_substitutions'], source_sha256=sources,
        static_resources=rows, fixture=fixture['private_fixture'], fixture_sha256=fixture['fixture_sha256'],
        registered_image_roles=fixture['loaded_image_roles'], fixture_build_info=fixture['build_info'],
        CPU_checks=checks, CPU_peak_C=peak, R416_source_pins_preserved=94,
        preparation_receipts={name:sha(H/(name+'.json')) for name in receipts},
        thermal_receipts={name:sha(H/name/'result.json') for name in thermal},
        report=str(report.relative_to(R)), report_sha256=sha(report),
        remaining=build['remaining'], future_grant=False)
    save(dest, result)
    keep_path = R / 'build/KEEP-CURRENT.json'
    keep = read(keep_path)
    root = 'build/q2-indexer-query-reuse4-r418'
    if root not in keep['retain_active_candidate_builds']:
        keep['retain_active_candidate_builds'].append(root)
    keep['active_indexer_query_reuse4_r418'] = dict(status='CPU/static preparation passed; GPU parity and timings pending',
        build_root=root, fixture=fixture['private_fixture'], fixture_sha256=fixture['fixture_sha256'],
        evidence=str(H.relative_to(R)), receipt=str(dest.relative_to(R)), receipt_sha256=sha(dest),
        normal_reference_changed=False, GPU_admission=False)
    save(keep_path, keep)
    print(json.dumps(dict(passed=True, GPU_used=False, fixture_sha256=fixture['fixture_sha256'],
        receipt=str(dest.relative_to(R)), CPU_peak_C=peak)))


if __name__ == '__main__':
    main()
