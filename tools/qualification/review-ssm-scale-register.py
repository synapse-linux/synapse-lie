# SPDX-License-Identifier: MIT
"""Strict scale-register identity over the original complete SSM numerical reader."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_original_owner',
    Path(__file__).with_name('review-ssm-register-b.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
SCHEMA='synapse-lie.ssm-scale-register-component.v1'


def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA
    mode=p['comparison_id'];assert type(mode)is int and mode in (1,2,3,4)
    symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
    private=lambda bk:f'DenseF16SsmScaleRegisterKernelILi256ELi128ELi{bk}ELi8ELi1E'
    assert private(2 if mode in (1,4) else 4)in symbols['candidate']
    if mode==3:assert private(2)in symbols['parent']
    elif mode==4:assert 'DenseF16SsmCompactScaleKernelILi256ELi128ELi2ELi8ELi1E'in symbols['parent']
    else:assert 'DenseF16GEMMKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'in symbols['parent']
    assert 'SsmConvBoundaryKernel'in symbols['boundary']
    return original.check(root,want,schema=SCHEMA)


if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
