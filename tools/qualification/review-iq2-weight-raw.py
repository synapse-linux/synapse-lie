# SPDX-License-Identifier: MIT
"""Independently compare all original IQ2 scale/code tuples and alignment guards."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

E=11
S=E*640*660
W=E*640*80*10
G=64
SCHEMA='synapse-lie.iq2-weight-byte-transport.v1'

def expected_tuples():
    import numpy as np
    # Original array-of-66-byte-block coordinates, independent of device helpers.
    rows=np.arange(E*640,dtype=np.uint32)[:,None]
    groups=np.arange(80,dtype=np.uint32)[None,:]
    blocks=rows*10+groups//8
    out=np.empty((E*640,80,10),dtype=np.uint8)
    out[:,:,0]=blocks&255
    out[:,:,1]=(blocks>>8)&255
    for code in range(8):
        source_code=(groups%8)*8+code
        out[:,:,2+code]=((blocks*37+source_code*19)^(blocks>>8))&255
    scales=out[:,::8,:2].copy().reshape(-1,2).view('<u2')
    assert len(np.unique(scales))==65536
    assert out.nbytes==W
    return out.tobytes()

def check_archive(stream,tuples,*,source_bytes=S,experts=E,phases=range(0,16,2)):
    expected=bytes([0xa5])*G+tuples+bytes([0xa5])*G
    hashes=[]
    for phase in phases:
        for arm in range(3):
            header=stream.read(32)
            assert len(header)==32,'Truncated IQ2 transport header'
            assert struct.unpack('<8I',header)==(0x49515241,1,phase,arm,source_bytes,len(tuples),G,experts),'IQ2 transport framing differs'
            observed=stream.read(len(expected))
            assert len(observed)==len(expected),'Truncated IQ2 transport tuple array'
            assert observed==expected,'IQ2 scale/code/alignment/guard bytes differ'
            hashes.append(hashlib.sha256(observed).hexdigest())
    assert stream.read(1)==b'','Extra IQ2 transport record'
    return hashes

def check_log(rows):
    assert len(rows)==25,'Missing or extra IQ2 transport records'
    for i,row in enumerate(rows[:-1]):
        for key in ('phase','arm','source_bytes','tuple_bytes','mismatches'):
            assert type(row[key])is int,'Integer transport field required'
        for key in ('iq2_transport','every_scale_group_observed','guards'):
            assert row[key]is True,'Transport guard missing'
        assert row==dict(iq2_transport=True,phase=(i//3)*2,arm=i%3,source_bytes=S,
            tuple_bytes=W,every_scale_group_observed=True,mismatches=0,guards=True)
    end=rows[-1]
    assert type(end['cases'])is int
    assert end==dict(complete=True,cases=24,closed=True,archive_closed=True,performance_assessed=False)
    assert all(end[k]is True for k in ('complete','closed','archive_closed'))
    assert end['performance_assessed']is False

def check(root,want):
    root=Path(root)
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==want,'Frozen IQ2 raw plan differs'
    p=json.loads(raw)
    assert p['schema']==SCHEMA and p['model_inference']is False and p['performance_assessed']is False
    for key,value in [('experts',E),('source_bytes',S),('tuple_bytes',W),('alignment_phases',8),('arms',3)]:
        assert type(p[key])is int and p[key]==value,key
    for name,digest in p['staged_sha256'].items():
        with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    spec=importlib.util.spec_from_file_location('iq2_raw_loaded',Path(__file__).with_name('review-ssm-register-b.py'))
    loaded=importlib.util.module_from_spec(spec);spec.loader.exec_module(loaded)
    modules=loaded.loaded_check(root,p)
    check_log([json.loads(s)for s in(root/'fixture.jsonl').read_text().splitlines()])
    actual=json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']
    assert type(actual)is int and actual==0,'Raw GPU client did not pass'
    tuples=expected_tuples()
    with gzip.open(root/'arrays.bin.gz','rb')as stream:hashes=check_archive(stream,tuples)
    return dict(passed=True,model_inference=False,performance_assessed=False,cases=24,
        alignment_phases=8,all_65536_half_scale_patterns=True,every_scale_group_observed=True,
        source_bytes=S,tuple_bytes=W,expected_tuple_sha256=hashlib.sha256(tuples).hexdigest(),
        full_observed_array_sha256=hashes,loaded_codeobjects=modules)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
