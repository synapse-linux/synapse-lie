#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exact tile/load/output/K-chain ownership and logical reuse;not GPU traffic."""
import json

def tile(bm,bn,wtm,wtn,bk):
    assert bm%wtm==0 and wtm%16==0 and wtn%16==0
    wm=bm//wtm;wn=8//wm
    assert wm*wn==8 and wn*wtn==bn and 320%bm==0 and 2048%bn==0
    assert bk%32==0 and 10240%bk==0
    lds=(bm+bn)*(bk+8)*2
    assert lds<=65536
    written=set()
    for tid in range(256):
        wave,lane=divmod(tid,32)
        for i in range(wtm//16):
            for j in range(wtn//16):
                for e in range(8):
                    pos=((wave//wm)*wtn+j*16+2*e+lane//16,
                         (wave%wm)*wtm+i*16+lane%16)
                    assert pos not in written
                    written.add(pos)
    assert written=={(t,f)for t in range(bn)for f in range(bm)}
    operands=[]
    for rows,feature in [(bm,True),(bn,False)]:
        cpr=bk//8;iterations=(rows*cpr+255)//256
        chunks=[tid+q*256 for tid in range(256)for q in range(iterations)if tid+q*256<rows*cpr]
        assert len(chunks)==len(set(chunks))==rows*cpr
        consumed=set()
        for tid in range(256):
            wave,lane=divmod(tid,32)
            start=(wave%wm)*wtm if feature else(wave//wm)*wtn
            for i in range((wtm if feature else wtn)//16):
                row=start+i*16+lane%16
                for kk in range(0,bk,16):
                    for h in range(2):consumed.add(row*cpr+kk//8+h)
        assert consumed==set(chunks)
        for c in chunks:
            row,k=divmod(c,cpr);off=row*(bk+8)+k*8
            assert off%8==0 and off+8<=rows*(bk+8)
        operands.append(dict(rows=rows,loaded_chunks_per_stage=len(chunks),max_chunks_per_thread=iterations))
    chains=[[ks+kk for ks in range(0,10240,bk)for kk in range(chain*16,bk,32)]for chain in range(2)]
    assert chains==[list(range(0,10240,32)),list(range(16,10240,32))]
    gx,gy=320//bm,2048//bn
    return dict(BM=bm,BN=bn,WTM=wtm,WTN=wtn,BK=bk,grid=[gx,gy],threads=256,
                output_values_per_CTA=bm*bn,LDS_bytes=lds,stages=10240//bk,
                barriers=1+2*(10240//bk),operands=operands,
                logical_weight_read_bytes=320*10240*2*gy,
                logical_activation_read_bytes=2048*10240*2*gx,
                logical_F32_output_bytes=2048*320*4,logical_F16_output_bytes=2048*320*2,
                ordered_K16_chains_identical=True,private_rows=2048)

def check():
    variants={'selected':tile(64,32,16,16,256),'matched':tile(64,32,16,16,128),
              'reuse':tile(160,64,80,16,128)}
    a,b,c=(variants[k]for k in ['selected','matched','reuse'])
    for name in ['logical_weight_read_bytes','logical_activation_read_bytes','grid','output_values_per_CTA']:
        assert a[name]==b[name]
    assert b['BK']==c['BK'] and b['barriers']==c['barriers']
    assert c['logical_weight_read_bytes']*2==a['logical_weight_read_bytes']
    assert c['logical_activation_read_bytes']*5==a['logical_activation_read_bytes']*2
    assert c['LDS_bytes']==60928 and c['output_values_per_CTA']==5*a['output_values_per_CTA']
    rejected=[]
    for shape in [(160,64,80,16,256),(160,64,16,16,128),(160,32,80,16,128),(128,64,64,16,128)]:
        try:tile(*shape)
        except AssertionError:rejected.append(shape)
        else:raise AssertionError('Invalid candidate accepted')
    assert len(rejected)==4
    return dict(passed=True,GPU_used=False,performance_measured=False,variants=variants,
                wrong_geometries_refused=rejected,physical_DRAM_traffic_measured=False,
                numerical_GPU_qualification_pending=True)

if __name__=='__main__':print(json.dumps(check()))
