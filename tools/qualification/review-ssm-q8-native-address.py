# SPDX-License-Identifier: MIT
"""Strict address-only identity using the unchanged complete SSM oracle."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_address_owner',Path(__file__).with_name('review-ssm-register-b.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
SCHEMA='synapse-lie.ssm-q8-native-address-component.v1'

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA
    mode=p['comparison_id'];assert type(mode)is int and mode in (1,2)
    symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
    prefix='DenseF16SsmQ8AddressKernelILi'
    assert prefix+'0ELi256ELi128ELi2ELi8ELi1E' in symbols['parent']
    assert prefix+str(mode)+'ELi256ELi128ELi2ELi8ELi1E' in symbols['candidate']
    assert 'SsmConvBoundaryKernel' in symbols['boundary']
    return original.check(root,want,schema=SCHEMA)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
