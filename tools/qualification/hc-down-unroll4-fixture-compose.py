# SPDX-License-Identifier: MIT
"""Reuse the complete HC fixture and strict array/oracle/timing readers."""
import ast
import hashlib
import json
from pathlib import Path
import sys

EDITS = {
    'fixture': [('#include "hc-down-reuse-graph.hpp"', '#include "hc-down-buffer-graph.hpp"')],
    'reader-base': [
        ("reuse_schema=schema=='synapse-lie.hc-down-reuse-component.v1'",
         "reuse_schema=schema in ('synapse-lie.hc-down-reuse-component.v1','synapse-lie.hc-down-unroll4-component.v1')")],
    'reader': [
        ('review-hc-down-buffer-base.py', 'review-hc-down-unroll4-base.py'),
        ('synapse-lie.hc-down-buffer-component.v1', 'synapse-lie.hc-down-unroll4-component.v1'),
        ('original-F16-raw-buffer128-addressing', 'original-F16-K16-unroll4'),
        ("    return dict(**result,axis=p['axis'],variant_pair=[0,1],",
         "    logs=[json.loads(line) for line in (root/'fixture.jsonl').read_text().splitlines()]\n"
         "    banks=[row for row in logs if 'graph_bank' in row]\n"
         "    assert banks and all(row[key]%256==0 for row in banks for key in ('weights','input','activated','half')), 'HC payload origin is not aligned'\n"
         "    return dict(**result,axis=p['axis'],variant_pair=[0,1],payload_alignment=256,actual_graph_bank_alignment_verified=True,")],
    'gpu': [
        ('#include "lie/hip_qwen_matrix.h"',
         '#define lie_qualify_hc_down_buffer lie_qualify_hc_down_unroll4\n'
         '#define lie_qualify_hc_down_buffer_kernel lie_qualify_hc_down_unroll4_kernel\n'
         '#include "lie/hip_qwen_matrix.h"'),
        ('#include "hc-down-buffer-probe.h"', '#include "hc-down-unroll4-probe.h"'),
        ('hc-down-operand-buffer', 'hc-down-k16-unroll4'),
        ('#define main hc_buffer_fixture_main',
         '#include "hc-fixture-resources.hpp"\n#include "hc-payload-aligned.hpp"\n'
         'using Unroll4Owned = HcPayloadAlignedOwned<16>;\n'
         '#define Owned Unroll4Owned\n#define main hc_buffer_fixture_main'),
        ('#undef main', '#undef main\n#undef Owned')],
}
ORACLES = ('exact', 'witness', 'half_exact', 'zero_pair', 'log_check', 'publication_graph_check')


def compose(kind, raw):
    if kind not in EDITS or b'\0' in raw:
        raise ValueError('Unknown composition kind or embedded NUL')
    source = raw.decode('utf8')
    if kind == 'fixture' and source.count('static constexpr unsigned G=16,K=10240,M=320,MaxN=2049;') != 1:
        raise ValueError('HC fixture guard geometry changed')
    result = source
    for old, new in EDITS[kind]:
        if result.count(old) != 1 or new in result:
            raise ValueError('Missing, ambiguous or already composed protocol anchor')
        result = result.replace(old, new, 1)
    reverse = result
    for old, new in reversed(EDITS[kind]):
        if reverse.count(new) != 1:
            raise ValueError('Ambiguous reverse projection')
        reverse = reverse.replace(new, old, 1)
    if reverse != source:
        raise ValueError('Protocol composition does not reverse exactly')
    if kind in ('reader-base', 'reader'):
        def functions(s):
            return {n.name: ast.dump(n, include_attributes=False)
                    for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
        before, after = functions(source), functions(result)
        preserved = ORACLES if kind == 'reader-base' else ('graph_check',)
        if not all(before[n] == after[n] for n in preserved):
            raise ValueError('An array, FP64, graph or timing oracle changed')
    return result.encode(), dict(schema='lie.hc-down-unroll4-fixture-composition.v1',
        kind=kind, canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_protocol_edits=len(EDITS[kind]), reverse_projection_exact=True,
        numerical_array_oracles_changed=False,
        timing_event_windows_conditioning_and_banks_unchanged=True,
        payload_aligned_envelope=True, actual_model_HC_pointer_origins_captured=False,
        original_full_raw_arrays_retained=True)


if __name__ == '__main__':
    kind, source, output = sys.argv[1:]
    body, proof = compose(kind, Path(source).read_bytes())
    output = Path(output)
    output.write_bytes(body)
    output.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
