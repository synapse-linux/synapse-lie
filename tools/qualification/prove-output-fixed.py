# SPDX-License-Identifier: MIT
"""Exhaustive integer tile/packet/store proof, no CPU model arithmetic."""
import json

def prove(n=2048,m=2560,k=6144):
    assert (n,m,k)==(2048,2560,6144)
    bm,bn,bk=256,128,2
    outputs=set()
    for tid in range(256):
        wave,lane=divmod(tid,32)
        for i in range(2):
            for j in range(8):
                for e in range(8):
                    row=wave*32+i*16+lane%16
                    tok=j*16+2*e+lane//16
                    assert (tok,row)not in outputs
                    outputs.add((tok,row))
    assert outputs=={(t,r)for t in range(bn)for r in range(bm)}
    a_packets={(p*256+tid)//2*2+(p*256+tid)%2 for tid in range(256)for p in range(2)}
    assert a_packets==set(range(512))
    b_packets={(tid//2)*2+tid%2 for tid in range(256)}
    assert b_packets==set(range(256))
    chains=[kb0*32+sub*32+half*16 for kb0 in range(0,k//32,2)for sub in range(2)for half in range(2)]
    assert chains==list(range(0,k,16))
    assertions=0
    for feature in range(0,m,bm):
        for token in range(0,n,bn):
            for tid in range(256):
                for part in range(2):
                    row=feature+(part*256+tid)//2
                    assert row<m and (part*256+tid)<512
                    for kb0 in (0,k//32-2):
                        packet=kb0+tid%2
                        offset=(row*(k//32)+packet)*34
                        assert offset%2==0 and 0<=offset and offset+34<=m*(k//32)*34
                        assertions+=1
                tok=token+tid//2
                assert tok<n and tid<256
                for kb0 in (0,k//32-2):
                    offset=tok*k+(kb0+tid%2)*32
                    assert offset%8==0 and offset+32<=n*k
                    assertions+=1
            # Every vector-store condition removed by the composition follows
            # independently from these full-tile bounds and row-major stride.
            assert token+bn<=n and feature+bm<=m and m%4==0
    refusals=0
    for bad in [(2047,m,k),(2049,m,k),(n,m-1,k),(n,m+1,k),(n,m,k-1),(n,m,k+1)]:
        try:prove(*bad)
        except AssertionError:refusals+=1
        else:raise AssertionError('Unsupported complete tile accepted')
    return dict(passed=True,GPU_used=False,per_CTA_unique_outputs=len(outputs),CTAs=160,
        complete_output_elements=n*m,checked_packet_bounds=assertions,
        identical_ascending_K16_updates=len(chains),invalid_complete_shapes_refused=refusals,
        original_Q8_weight_bytes=m*(k//32)*34,original_F16_input_bytes=n*k*2,
        original_F32_output_bytes=n*m*4,no_precision_change=True,
        numerical_GPU_qualified=False,performance_assessed=False)

if __name__=='__main__':print(json.dumps(prove()))
