# SPDX-License-Identifier: MIT
"""Original full SSM oracle, exact buffer parent and candidate geometry binding."""
import hashlib
import importlib.util
import json
import struct
from pathlib import Path

spec=importlib.util.spec_from_file_location('ssm_tap_cache_arrays',
    Path(__file__).with_name('review-ssm-register-b.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
SCHEMA='synapse-lie.ssm-q8-tap-cache-component.v1'

def coefficients_check(raw):
    assert len(raw)==3*40960*4,'Incomplete or trailing changed coefficients'
    hashes=[]
    for replay in range(3):
        expected=struct.pack('<40960f',*((((i*17+replay*7)%129)-64)/256.0 for i in range(40960)))
        actual=raw[replay*163840:(replay+1)*163840]
        assert actual==expected,'Changed replay coefficient bits differ'
        hashes.append(hashlib.sha256(actual).hexdigest())
    assert len(set(hashes))==3
    return dict(graph_replays=3,coefficient_values=122880,exact_bits=True,sha256=hashes)

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA
    symbols=p['function_symbols'];assert set(symbols)=={'parent','candidate','boundary'}
    assert 'DenseF16SsmQ8AddressKernelILi2ELi256ELi128ELi2ELi8ELi1E'in symbols['parent']
    assert 'DenseF16SsmTapCacheKernelILi256ELi128ELi2ELi8ELi1E'in symbols['candidate']
    assert 'SsmConvBoundaryKernel'in symbols['boundary']
    coefficients=coefficients_check((root/'arrays.bin.gz.coefficients.bin').read_bytes())
    result=original.check(root,want,schema=SCHEMA)
    result['changed_graph_coefficients_independently_checked']=coefficients
    return result

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
