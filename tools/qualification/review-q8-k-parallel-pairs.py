# SPDX-License-Identifier: MIT
"""Original numerical oracle, explicitly bound to the parallel 128-thread CTA."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('q8_pairs_numerics',
    Path(__file__).with_name('review-q8-k-row-pairs.py'))
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
SCHEMA='synapse-lie.q8-k-parallel-pairs-component.v1'

def check(root,want):
    root=Path(root)
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    plan=json.loads(raw)
    assert plan['schema']==SCHEMA
    assert 'mul_mat_vec_q8_k_parallel_pairs' in plan['graph_symbols']['candidate']
    assert 'mul_mat_vec_q8_k_cooperative' in plan['graph_symbols']['native']
    for name,digest in plan['staged_sha256'].items():
        with (root/name).open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
    return original.check(root,want,component_schema=SCHEMA,candidate_threads=128)

if __name__=='__main__':
    import sys
    import traceback
    root=Path(sys.argv[1]);want=sys.argv[2]
    out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:
        out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))
    raise SystemExit(0 if out['passed'] else 1)
