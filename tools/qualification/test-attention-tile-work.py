# SPDX-License-Identifier: MIT
"""Independent visibility/geometry controls; CPU masks only, not inference."""
import hashlib,json
import numpy as np
from attention_tile_work import price,scalar


def mask(n,start,kind):
    pitch=(start+n+127)//128+2
    out=np.zeros((n,pitch),dtype='<u4')
    if kind=='dense':out[:]=0xffffffff
    elif kind=='empty':pass
    else:
        for r in range(n):
            for b in range((start+r+1)//4):
                selected=(b%5 in (r%5,(r+1)%5)) if kind=='asymmetric' else b%7==0
                if selected:out[r,b//32]|=np.uint32(1<<(b%32))
            # Future/padding bits must be clipped from the native key sweep.
            visible=(start+n+127)//128
            out[r,visible:]=0xffffffff
    return out


def main():
    checks=0
    for n in (1,2,3,4,5,7,17):
        for start in (0,3,124,125,126,127):
            for kind in ('empty','dense','common','asymmetric'):
                data=mask(n,start,kind);before=hashlib.sha256(data.tobytes()).hexdigest()
                a,b=price(data,start),scalar(data,start)
                for key,value in b.items():assert a[key]==value,(n,start,kind,key)
                assert a['native_source_WMMA_calls']==64*a['native_row_tiles_per_KV']
                assert a['logical_KV_request_bytes']==8192*a['gathered_blocks_per_KV']
                assert a['candidate_logical_KV_request_ratio']==1
                assert sum(a['masked_row_tiles_by_rb'])==a['fully_masked_row_tiles_per_KV']
                assert sum(a['tiles_by_masked_row_tile_count'])==a['key_tiles_per_KV']
                assert hashlib.sha256(data.tobytes()).hexdigest()==before
                checks+=1
    # Same cardinalities and union, different key ordering/co-occurrence.
    start=262140
    contiguous=np.zeros((4,2050),dtype='<u4');interleaved=contiguous.copy()
    for r in range(4):
        for i in range(512):
            b=r*512+i;contiguous[r,b//32]|=np.uint32(1<<(b%32))
            b=i*4+r;interleaved[r,b//32]|=np.uint32(1<<(b%32))
    a,b=price(contiguous,start),price(interleaved,start)
    assert a['gathered_blocks_per_KV']==b['gathered_blocks_per_KV']==2049
    assert a['key_tiles_per_KV']==b['key_tiles_per_KV']==513
    assert a['fully_masked_row_tiles_per_KV']==768
    assert b['fully_masked_row_tiles_per_KV']==0
    assert a['native_source_WMMA_calls']==b['native_source_WMMA_calls']
    assert a['logical_KV_request_bytes']==b['logical_KV_request_bytes']
    assert a['ordered_union_blocks_sha256']==b['ordered_union_blocks_sha256']
    common=np.zeros((4,2050),dtype='<u4');common[:,:16]=0xffffffff
    assert price(common,start)['fully_masked_row_tiles_per_KV']==0
    deep=np.zeros((1,2050),dtype='<u4');deep[0,0]=1;deep[0,2047]=1<<30
    for key,value in scalar(deep,262143).items():assert price(deep,262143)[key]==value
    bad=[(np.zeros((0,2),dtype='<u4'),0),(np.zeros((1,0),dtype='<u4'),0),
         (np.zeros((1,2),dtype='<f4'),0),(np.zeros((1,2),dtype='<u4'),-1),
         (np.zeros((2049,2050),dtype='<u4'),0),(np.zeros((1,2050),dtype='<u4'),262144),
         (np.zeros((1,2),dtype='<u4'),65536),(np.zeros((1,2051),dtype='<u4'),0)]
    for data,start in bad:
        try:price(data,start)
        except AssertionError:pass
        else:raise AssertionError('Invalid geometry accepted')
    print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,synthetic_cases=checks,
        independent_same_union_counterexample=True,deep_tail_case=True,refusals=len(bad),
        candidate_implemented=False,performance_assessed=False)))
if __name__=='__main__':main()
