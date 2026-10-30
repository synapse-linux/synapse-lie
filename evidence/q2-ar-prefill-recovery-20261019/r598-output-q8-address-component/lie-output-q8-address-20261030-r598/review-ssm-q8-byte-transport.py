# SPDX-License-Identifier: MIT
"""Check every original Q8 byte, including all half-scale bit patterns and guards."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

W=44564480
G=64
SCHEMA='synapse-lie.ssm-q8-byte-transport.v1'

def expected_payload():
    import numpy as np
    blocks=np.arange(W//34,dtype=np.uint32)
    out=np.empty((W//34,34),dtype=np.uint8)
    out[:,0]=blocks&255;out[:,1]=(blocks>>8)&255
    for code in range(32):out[:,code+2]=((blocks*37+code*19)^(blocks>>8))&255
    assert len(np.unique(out[:65536,:2].copy().view('<u2')))==65536
    return out.tobytes()

def check_archive(stream,payload,phases=range(0,16,2)):
    guard=bytes([0xa5])*G;expected=guard+payload+guard
    hashes=[]
    for phase in phases:
        for arm in range(2):
            header=stream.read(32)
            assert len(header)==32
            assert struct.unpack('<8I',header)==(0x51524238,1,phase,arm,len(payload),G,len(expected),0)
            observed=stream.read(len(expected));assert len(observed)==len(expected)
            assert observed==expected,'Q8 byte/alignment/guard mismatch'
            hashes.append(hashlib.sha256(observed).hexdigest())
    assert stream.read(1)==b'','Unexpected extra raw transport record'
    return hashes

def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']==SCHEMA and p['performance_assessed'] is False
    assert type(p['source_bytes']) is int and p['source_bytes']==W
    spec=importlib.util.spec_from_file_location('q8_transport_loaded',Path(__file__).with_name('review-ssm-register-b.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    loaded=module.loaded_check(root,p)
    logs=[json.loads(s) for s in (root/'fixture.jsonl').read_text().splitlines()]
    assert len(logs)==17
    for i,row in enumerate(logs[:-1]):
        assert type(row['phase']) is int and type(row['arm']) is int
        assert row==dict(q8_transport=True,phase=(i//2)*2,arm=i%2,bytes=W,mismatches=0,guards=True)
    assert logs[-1]==dict(complete=True,cases=16,closed=True,archive_closed=True,performance_assessed=False)
    assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
    payload=expected_payload()
    with gzip.open(root/'arrays.bin.gz','rb') as stream:hashes=check_archive(stream,payload)
    return dict(passed=True,model_inference=False,performance_assessed=False,original_Q8_bytes_exact=True,
        cases=16,alignment_phases=8,all_65536_half_scale_patterns=True,
        source_bytes=W,source_sha256=hashlib.sha256(payload).hexdigest(),full_observed_array_sha256=hashes,
        loaded_codeobjects=loaded)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
