# SPDX-License-Identifier: MIT
"""Original SSM full-array oracles with exact q8-token-buffer dispatch binding."""
import hashlib
import importlib.util
import json
from pathlib import Path

def module(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
original=module('token_buffer_arrays','review-ssm-register-b.py')
coefficient_oracle=module('token_buffer_coefficients','review-ssm-q8-tap-cache.py')
SCHEMA='synapse-lie.ssm-q8-token-buffer-component.v1'

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA
    symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
    assert 'DenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1E'in symbols['parent']
    assert 'DenseF16SsmQ8TokenBufferKernelILi256ELi256ELi2ELi8ELi2E'in symbols['candidate']
    assert 'SsmConvBoundaryKernel'in symbols['boundary']
    coefficients=coefficient_oracle.coefficients_check((root/'arrays.bin.gz.coefficients.bin').read_bytes())
    result=original.check(root,want,schema=SCHEMA)
    result['changed_graph_coefficients_independently_checked']=coefficients
    result['original_values_token_buffer_graph_replay_checked']=True
    return result

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
