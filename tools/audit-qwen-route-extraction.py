#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit original routing policy, typed call limits and unchanged HIP numerics."""
import argparse, hashlib, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def function(s, name):
    pattern = r'(?:extern "C" )?(?:std::(?:size_t|uint32_t)|lie_qwen_route_limits|uint32_t|int|bool|void) '
    m = re.search(pattern + re.escape(name) + r'\(', s)
    if not m: raise ValueError(name)
    # A default argument may itself contain an aggregate initializer ({}).
    # Find the complete parameter list before looking for the function body.
    end = m.end(); depth = 1
    while depth:
        depth += (s[end] == '(') - (s[end] == ')'); end += 1
    b = s.index('{', end); i = b + 1; depth = 1
    while depth:
        depth += (s[i] == '{') - (s[i] == '}'); i += 1
    return s[m.start():i]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    p = json.loads((ROOT/'third_party/gufo/qwen-route-port.json').read_text())
    assert p['source_pin'] == 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e'
    ref = ROOT/p['reference_directory']; original = {}
    for n, digest in p['reference_files'].items():
        blob = (ref/n).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == digest, n
        original[n] = blob.decode()
    recipe = json.loads((ROOT/'adapters/gufo-state/route-owned-edits.json').read_text())
    texts = dict(original)
    for edit in recipe['edits']:
        n = edit['path'].split('/rocm/', 1)[1]
        assert texts[n].count(edit['old']) == 1, (n, edit['old'][:80])
        texts[n] = texts[n].replace(edit['old'], edit['new'])
    oracle = (ROOT/'tests/reference/qwen_route_original.hpp').read_text()
    typed = (ROOT/'tests/reference/qwen_route_adapter.hpp').read_text()
    for n, digest in p['reference_functions'].items():
        source = original['mmq/qfn_mmq.hip.cpp'] if n.startswith('qfn_') else original['executor.cpp']
        f = function(source, n)
        assert hashlib.sha256(f.encode()).hexdigest() == digest, n
        assert f.replace('extern "C" ', '') in oracle, n
    for n in ['RoutedTileCapacity', 'Executor::RoutedHints', 'Executor::RouteHints']:
        assert function(texts['executor.cpp'], n) in typed, n
    # The MMQ implementation differs only in where it obtains its two limits.
    before = function(original['mmq/qfn_mmq.hip.cpp'], 'qfn_mmq_moe_impl')
    expected = before.replace('int input_k = 0) {',
        'int input_k = 0, lie_qwen_route_limits limits = {}) {')
    expected = expected.replace('g_routed_max_expert_rows', 'limits.max_rows')
    expected = expected.replace('args.mmq_x_request = g_routed_tile_cols;',
        'args.mmq_x_request = limits.tile_cols > 0 ? limits.tile_cols : 0;')
    assert expected == function(texts['mmq/qfn_mmq.hip.cpp'], 'qfn_mmq_moe_impl')
    for name in ['qfn_mmq_dense_impl', 'qfn_mmq_sanitize_f32_kernel',
                 'qfn_mmq_sanitize_f32', 'moe_vector_projection']:
        # Direct extraction for global/template numerical declarations whose
        # qualifiers are outside this policy function parser.
        at = original['mmq/qfn_mmq.hip.cpp'].index(name+'(')
        b = original['mmq/qfn_mmq.hip.cpp'].index('{', at); i=b+1; d=1
        while d: d+=(original['mmq/qfn_mmq.hip.cpp'][i]=='{')-(original['mmq/qfn_mmq.hip.cpp'][i]=='}'); i+=1
        assert original['mmq/qfn_mmq.hip.cpp'][at:i] in texts['mmq/qfn_mmq.hip.cpp'], name
    wrappers = (ROOT/'tests/reference/qwen_route_mmq_adapter_legacy.hpp').read_text()
    names = ['qfn_mmq_q8_0_moe_raw','qfn_mmq_q4_K_moe_raw','qfn_mmq_q5_1_moe_raw',
             'qfn_mmq_q5_K_moe_raw','qfn_mmq_q4_K_moe_pair_unique',
             'qfn_mmq_q2_K_moe_raw','qfn_mmq_iq2_xxs_moe_raw']
    for name in names:
        assert function(texts['mmq/qfn_mmq.hip.cpp'], name).replace('extern "C" ', '') in wrappers
    assert all('g_routed_' not in s and 'qfn_mmq_set_routed_' not in s for s in texts.values())
    body = function(texts['executor.cpp'], 'Executor::RouteHints')
    assert body.count('hipEventSynchronize(') == 1 and body.count('hipMemcpyAsync(') == 1
    assert body.index('hipEventSynchronize(') < body.index('lie_qwen_route_prepare(') < body.index('hipMemcpyAsync(')
    assert 'lie_qwen_route_state route_' in texts['executor.hpp']
    owned = (ROOT/'src/models/qwen_route.c').read_text()
    assert 'hipEvent' not in owned and 'hipMemcpy' not in owned and 'malloc(' not in owned
    report = {'passed':True,'reference_functions':len(p['reference_functions']),
        'adapter_edits':len(recipe['edits']),'typed_mmq_wrappers':len(names),
        'process_global_route_hints':False,'original_event_and_upload_order_preserved':True,
        'mmq_numerical_body_and_original_launch_order_unchanged':True,
        'legacy_context_pool_retired':False,'gpu_execution':False,
        'numerical_parity_assessed':False,'performance_assessed':False}
    with a.output.open('x') as f: json.dump(report,f,indent=2); f.write('\n')
    print(json.dumps(report))
if __name__ == '__main__': main()
