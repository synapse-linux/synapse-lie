#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Integer ownership proof for HC tiles; no numeric/GPU/performance claim."""
import argparse
import json
from pathlib import Path

ROWS = (96,97,127,128,1023,1024,2047,2048,2049,8192)


def tile(bm, bn, bk=256):
    threads, k, m, stride = 256, 10240, 320, bk+8
    assert bk>0 and bk%32==0 and k%bk==0
    chunks_per_row=bk//8
    wm_count = bm//16
    assert bm%16==bn%16==0 and 8//wm_count*16==bn
    assert m%bm==0 and bm*bn==2048
    operands=[]
    for rows, waves_are_features in [(bm,True),(bn,False)]:
        it=(rows*chunks_per_row+255)//256
        chunks=[tid+i*threads for tid in range(threads) for i in range(it)
                if tid+i*threads<rows*chunks_per_row]
        assert len(chunks)==len(set(chunks))==rows*chunks_per_row
        assert set(chunks)==set(range(rows*chunks_per_row))
        reads=set()
        for tid in range(threads):
            wave,lane=divmod(tid,32)
            row=(wave%wm_count if waves_are_features else wave//wm_count)*16+lane%16
            for kk in range(0,bk,16):
                for half in (0,1):
                    reads.add(row*chunks_per_row+kk//8+half)
        assert reads==set(chunks)
        for c in chunks:
            row,chunk=divmod(c,chunks_per_row)
            offset=row*stride+chunk*8
            assert offset%8==0 and offset+8<=rows*stride
        operands.append(dict(rows=rows,chunks=len(chunks),chunks_per_thread=it))
    outputs=set()
    for tid in range(threads):
        wave,lane=divmod(tid,32)
        for e in range(8):
            pos=((wave//wm_count)*16+2*e+lane//16,
                 (wave%wm_count)*16+lane%16)
            assert pos not in outputs
            outputs.add(pos)
    assert outputs=={(t,f)for t in range(bn)for f in range(bm)}
    checks=[]
    for rows in ROWS:
        grid=(m//bm,(rows+bn-1)//bn)
        last=(grid[1]-1)*bn
        live={(last+t,f)for t,f in outputs if last+t<rows}
        assert len(live)==(rows-last)*bm
        assert (grid[1]-1)*bn*m+len(live)*grid[0]==rows*m
        for base in (0,last):
            for operand,count in [('W',bm),('X',bn)]:
                total_rows=m if operand=='W'else rows
                row_base=(grid[0]-1)*bm if operand=='W'else base
                for row in range(count):
                    clamped=min(row_base+row,total_rows-1)
                    for ks in (0,k-bk):
                        start=clamped*k+ks
                        assert start%8==0 and 0<=start<start+bk<=total_rows*k
        checks.append(dict(rows=rows,grid=list(grid),unique_outputs=rows*m,
                           clamped_source_reads_in_bounds=True))
    return dict(BM_features=bm,BN_tokens=bn,BK=bk,LDS_buffers=1,
                threads=threads,waves=8,operands=operands,
                LDS_bytes=(bm+bn)*stride*2,outputs_per_CTA=len(outputs),
                stages=k//bk,barriers=1+2*(k//bk),ordered_K16_chains=[list(range(0,k,32)),list(range(16,k,32))],
                tails=checks)


def prove(stage128=False):
    native=tile(64,32)
    candidate=tile(64,32,128) if stage128 else tile(32,64)
    equal_keys=('outputs_per_CTA','ordered_K16_chains') if stage128 else ('LDS_bytes','outputs_per_CTA','stages','barriers','ordered_K16_chains')
    for key in equal_keys:
        assert native[key]==candidate[key]
    assert sum(v['chunks_per_thread']for v in native['operands'])==12
    assert sum(v['chunks_per_thread']for v in candidate['operands'])==(6 if stage128 else 12)
    if stage128:
        assert candidate['LDS_bytes']==26112 and candidate['barriers']==161
        for chain in range(2):
            ordered=[ks+kk for ks in range(0,10240,128)for kk in range(chain*16,128,32)]
            assert ordered==native['ordered_K16_chains'][chain]
    # Incorrect output geometries or a larger shared allocation must fail.
    rejected=0
    for bm,bn in [(64,64),(32,32),(16,128)]:
        try:
            result=tile(bm,bn)
            assert result['LDS_bytes']==50688
        except AssertionError:
            rejected+=1
    assert rejected==3
    return dict(passed=True,CPU_only=True,GPU_used=False,
                device_numerical_qualified=False,performance_assessed=False,
                native=native,candidate=candidate,negative_geometries_rejected=rejected)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--stage128',action='store_true')
    args=parser.parse_args()
    result=prove(args.stage128)
    if args.output:
        with args.output.open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('native','candidate')}))
