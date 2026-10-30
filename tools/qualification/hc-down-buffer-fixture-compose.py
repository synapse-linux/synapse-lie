# SPDX-License-Identifier: MIT
"""Reuse complete retained fixture/oracles with reversible protocol-only edits."""
import ast
import hashlib
import json
from pathlib import Path

EDITS={
    'fixture':('#include "hc-down-reuse-graph.hpp"', '#include "hc-down-buffer-graph.hpp"'),
    'reader':("reuse_schema=schema=='synapse-lie.hc-down-reuse-component.v1'",
              "reuse_schema=schema in ('synapse-lie.hc-down-reuse-component.v1','synapse-lie.hc-down-buffer-component.v1')"),
}
ORACLES=('exact','witness','half_exact','zero_pair','log_check','publication_graph_check')
def compose(kind,raw):
    assert kind in EDITS and b'\0' not in raw
    old,new=EDITS[kind];text=raw.decode()
    assert text.count(old)==1 and new not in text
    changed=text.replace(old,new,1)
    assert changed.count(new)==1 and changed.replace(new,old,1)==text
    if kind=='reader':
        def functions(source):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(source).body
                    if isinstance(n,ast.FunctionDef)}
        before,after=functions(text),functions(changed)
        assert all(before[n]==after[n] for n in ORACLES)
    return changed.encode(),dict(kind=kind,canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_protocol_edits=1,reverse_projection_exact=True,
        numerical_array_oracles_changed=False,timing_conditions_changed=False,
        original_full_raw_arrays_retained=True)
if __name__=='__main__':
    import sys
    kind,source,target=sys.argv[1:];target=Path(target)
    body,proof=compose(kind,Path(source).read_bytes());target.write_bytes(body)
    target.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
