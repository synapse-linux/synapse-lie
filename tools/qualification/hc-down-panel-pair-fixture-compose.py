# SPDX-License-Identifier: MIT
"""Keep the existing full HC arrays, FP64 oracle and event timing protocol."""
import ast
import hashlib
import json
from pathlib import Path
import sys

EDITS = {
    'fixture': [('#include "hc-down-reuse-graph.hpp"',
                 '#include "hc-down-panel-pair-graph.hpp"')],
    'reader-base': [
        ("reuse_schema=schema=='synapse-lie.hc-down-reuse-component.v1'",
         "reuse_schema=schema in ('synapse-lie.hc-down-reuse-component.v1','synapse-lie.hc-down-panel-pair-component.v1')")],
    'entry-test': [
        ('hc-down-buffer-probe.h', 'hc-down-panel-pair-probe.h'),
        ('HcDownBufferKernel', 'HcDownPanelPairKernel'),
        ('hc-down-buffer-entry.inc', 'hc-down-panel-pair-entry.inc'),
        ('lie_qualify_hc_down_buffer', 'lie_qualify_hc_down_panel_pair'),
        ('l.grid.x==5&&l.grid.y==64', 'l.grid.x==(variant?3u:5u)&&l.grid.y==64')]
}
ORACLES = ('exact', 'witness', 'half_exact', 'zero_pair', 'log_check',
           'publication_graph_check')


def compose(kind, raw):
    if kind not in EDITS or b'\0' in raw:
        raise ValueError('Unknown HC panel protocol or embedded NUL')
    source = raw.decode('utf8')
    changed = source
    counts = []
    for old, new in EDITS[kind]:
        count = changed.count(old)
        expected = 3 if kind == 'entry-test' and old == 'lie_qualify_hc_down_buffer' else 1
        if count != expected or new in changed:
            raise ValueError('Missing, ambiguous or already-composed HC panel protocol')
        counts.append(count)
        changed = changed.replace(old, new)
    inverse = changed
    for (old, new), count in zip(reversed(EDITS[kind]), reversed(counts)):
        if inverse.count(new) != count:
            raise ValueError('HC panel protocol inverse is ambiguous')
        inverse = inverse.replace(new, old)
    if inverse != source:
        raise ValueError('HC panel protocol does not reverse exactly')
    if kind == 'reader-base':
        def functions(text):
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}
        before, after = functions(source), functions(changed)
        if not all(before[name] == after[name] for name in ORACLES):
            raise ValueError('The original HC array/FP64/graph/timing oracle changed')
    return changed.encode(), dict(
        schema='lie.hc-down-panel-pair-fixture-composition.v1', kind=kind,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        output_sha256=hashlib.sha256(changed.encode()).hexdigest(),
        inverse_native_exact=True, numerical_oracles_changed=False,
        timing_windows_and_conditioning_changed=False, GPU_used=False)


if __name__ == '__main__':
    kind, source, output = sys.argv[1:]
    output = Path(output)
    body, proof = compose(kind, Path(source).read_bytes())
    output.write_bytes(body)
    output.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
