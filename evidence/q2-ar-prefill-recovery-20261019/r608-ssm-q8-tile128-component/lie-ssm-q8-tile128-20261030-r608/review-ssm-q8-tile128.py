# SPDX-License-Identifier: MIT
"""Original full SSM oracle, exact buffer parent and candidate geometry binding."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_tile128_arrays',
    Path(__file__).with_name('review-ssm-register-b.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
SCHEMA='synapse-lie.ssm-q8-tile128-component.v1'

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA
    symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
    assert 'DenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1E'in symbols['parent']
    assert 'DenseF16SsmQ8Tile128KernelILi128ELi128ELi2ELi4ELi2E'in symbols['candidate']
    assert 'SsmConvBoundaryKernel'in symbols['boundary']
    return original.check(root,want,schema=SCHEMA)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
