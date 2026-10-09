#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Join saved GLM Q8 decode roles to unique original-weight bytes offline."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy


ROLE_WEIGHTS = {
    'DSA_output': ('attn_output',),
    'KDA_output': ('kda_output',),
    'KDA_V': ('kda_v',),
    'vocabulary_head': ('output',),
    'shared_FFN_gate': ('ffn_gate_shexp',),
    'shared_FFN_up': ('ffn_up_shexp',),
    'shared_FFN_down': ('ffn_down_shexp',),
    'DSA_Q_B': ('attn_q_b',),
    'dense_FFN_gate': ('ffn_gate',),
    'dense_FFN_up': ('ffn_up',),
    'dense_FFN_down': ('ffn_down',),
    'DSA_K_B_heads': ('attn_k_b',),
    'KDA_F_A_G_A': ('kda_f_a', 'kda_g_a'),
    'KDA_F_B': ('kda_f_b',),
    'KDA_G_B': ('kda_g_b',),
    'DSA_V_B_heads': ('attn_v_b',),
    'DSA_Q_A': ('attn_q_a',),
    'KDA_beta': ('kda_beta',),
    'DSA_KV_A_MQA': ('attn_kv_a_mqa',),
}
FIXTURE_ROLE = {
    'kda_output': 'KDA_output',
    'kda_v': 'KDA_V',
    'attn_output': 'DSA_output',
    'ffn_gate_shexp': 'shared_FFN_gate',
    'ffn_up_shexp': 'shared_FFN_up',
    'ffn_down_shexp': 'shared_FFN_down',
    'output': 'vocabulary_head',
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite Q8 priority audit')
    root = Path(__file__).resolve().parents[1]
    placement_path = root / 'config/glm53-q8-placement-audit.json'
    trace_path = root / 'config/glm53-decode-q8-role-attribution.json'
    memory_path = root / 'config/glm53-long-context-memory-budget-audit.json'
    catalog_path = root / 'tests/data/glm53-tensors.json'
    fixture_path = root / 'tests/glm53_q8_placement_gpu.hip.cpp'
    report_path = root / 'tools/glm53-q8-placement-report.py'
    placement = json.loads(placement_path.read_text())
    trace = json.loads(trace_path.read_text())
    memory = json.loads(memory_path.read_text())
    catalog = json.loads(catalog_path.read_text())
    shapes = runpy.run_path(str(report_path))['SHAPES']
    require(set(ROLE_WEIGHTS) == set(trace['roles']), 'Q8 trace roles changed')
    require(set(FIXTURE_ROLE) == set(shapes), 'Q8 component role coverage changed')
    require(placement['catalog_sha256'] == catalog['catalog_sha256'] and
            placement['input_file_sha256'] == sha(catalog_path),
            'Original Q8 catalog pin changed')
    by_name = {entry['name']: entry for entry in catalog['tensors']}
    for role, (k, m, layers, global_weight) in shapes.items():
        for layer in layers:
            name = f'{role}.weight' if global_weight else f'blk.{layer}.{role}.weight'
            tensor = by_name[name]
            require(tensor['type'] == 8 and tensor['ne'] == [k, m] and
                    m * (k // 32) * 34 > 0,
                    'Component tensor shape changed: ' + name)
    role_table = {}
    unique_total = 0
    trace_total = 0
    dsa_outlier = trace['roles']['DSA_output']['maximum']['duration_ns']
    for role, weight_names in ROLE_WEIGHTS.items():
        encoded = sum(placement['roles'][name]['ar_bytes'] for name in weight_names)
        raw_ns = trace['roles'][role]['sum_ns']
        diagnostic_ns = raw_ns - (dsa_outlier if role == 'DSA_output' else 0)
        require(encoded > 0 and diagnostic_ns >= 0, 'Invalid Q8 role arithmetic')
        unique_total += encoded
        trace_total += raw_ns
        role_table[role] = {
            'catalog_roles': weight_names,
            'ar_unique_encoded_bytes': encoded,
            'trace_calls': trace['roles'][role]['calls'],
            'trace_gpu_ns_including_all_calls': raw_ns,
            'diagnostic_ns_excluding_one_dsa_outlier': diagnostic_ns,
            'zero_cost_diagnostic_limit_percent_of_executor_decode':
                100 * diagnostic_ns / trace['executor_decode_ns'],
        }
    expected = (placement['ar_q8_bytes'] -
                placement['roles']['token_embd']['ar_bytes'])
    require(unique_total == expected == 6_198_362_112,
            'Nonembedding Q8 weight coverage changed')
    require(trace_total == trace['q8_duration_ns'], 'Q8 trace time does not close')
    selected_roles = set(FIXTURE_ROLE.values())
    selected_bytes = sum(role_table[r]['ar_unique_encoded_bytes']
                         for r in selected_roles)
    selected_diagnostic_ns = sum(
        role_table[r]['diagnostic_ns_excluding_one_dsa_outlier']
        for r in selected_roles)
    all_diagnostic_ns = trace['q8_duration_ns'] - dsa_outlier
    require(selected_bytes == 5_005_705_216 and
            selected_diagnostic_ns == 3_229_002_135 and
            all_diagnostic_ns == 4_252_229_851,
            'Component priority contract changed')
    nominal = memory['one_milllion_context']['nominal_sum_below_memtotal_bytes']
    report = {
        'schema': 'synapse-lie.glm53-q8-placement-priority.v1',
        'scope': 'Saved .155 16K/TG128 original-model trace and catalog-only bytes; no new GPU run',
        'inputs_sha256': {str(p.relative_to(root)): sha(p) for p in
            (placement_path, trace_path, memory_path, catalog_path,
             fixture_path, report_path)},
        'identity': {
            'nonembedding_ar_q8_unique_bytes': unique_total,
            'logical_q8_bytes_addressed_per_decode_token': unique_total,
            'q8_trace_gpu_ns_including_outlier': trace_total,
            'one_dsa_output_outlier_ns': dsa_outlier,
            'q8_trace_gpu_ns_without_that_one_call_diagnostic_only': all_diagnostic_ns,
            'executor_decode_ns_unchanged': trace['executor_decode_ns'],
        },
        'roles': role_table,
        'prepared_component': {
            'trace_roles': sorted(selected_roles),
            'unique_encoded_bytes_if_all_selected_roles_copied': selected_bytes,
            'unique_encoded_gib': selected_bytes / (1024 ** 3),
            'diagnostic_gpu_ns_excluding_one_dsa_outlier': selected_diagnostic_ns,
            'diagnostic_fraction_of_q8_nonoutlier_percent':
                100 * selected_diagnostic_ns / all_diagnostic_ns,
            'zero_cost_diagnostic_limit_percent_of_executor_decode':
                100 * selected_diagnostic_ns / trace['executor_decode_ns'],
            'one_million_nominal_unproven_headroom_bytes_before_copies': nominal,
            'nominal_arithmetic_after_selected_copies_bytes': nominal - selected_bytes,
        },
        'limits': [
            'The one DSA-output outlier remains in all original PP/TG results; subtraction is diagnostic only.',
            'A role GPU time is not recoverable merely by moving its weight bytes.',
            'The component samples selected tensors; copying every tensor in those roles would cost the full unique-byte total.',
            'Nominal 1M memory arithmetic is not a fit test or available HIP allocation budget.',
        ],
    }
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'output': str(args.output),
                      'nonembedding_q8_bytes': unique_total,
                      'selected_copy_bytes': selected_bytes,
                      'selected_diagnostic_gpu_ns': selected_diagnostic_ns}))


if __name__ == '__main__':
    main()
