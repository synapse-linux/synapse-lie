#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import copy
import importlib.util
import json
from pathlib import Path
import struct

path=Path(__file__).with_name('review-indexer-query-pair.py');spec=importlib.util.spec_from_file_location('review',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
refused=[]
def bad(name,fn):
    try:fn()
    except (ValueError,KeyError,OverflowError):refused.append(name)
    else:raise AssertionError('Accepted defect: '+name)

h=dict(rows=3,blocks=8,words=1,start=2,first=0,ratio=1,budget=2)
q=bytearray(m.QGUARD+bytes(3*512*4)+m.QGUARD)
k=bytearray(m.KGUARD+bytes(8*128*2)+m.KGUARD)
for t in range(3):
    for head in range(4):struct.pack_into('<f',q,(m.G+(t*4+head)*128+head+3)*4,(t+1)*(head+1)/16.)
for b in range(8):
    for d in range(128):struct.pack_into('<e',k,(m.G+b*128+d)*2,(b+1)*(d+1)/32.)
sa=bytearray(m.POISON*(3*8+2*m.G));ma=bytearray(m.POISON*(3+2*m.G))
for t in range(3):
    live=t+3
    for b in range(live):struct.pack_into('<f',sa,(m.G+t*8+b)*4,m.score(q,k,t,b)[0])
    struct.pack_into('<I',ma,(m.G+t)*4,sum(1<<b for b in range(live-2,live)))
m.validate(h,q,k,sa,sa,ma,ma)
wrong=bytearray(sa);wrong[m.G*4]^=1
bad('one-bit score',lambda:m.validate(h,q,k,sa,wrong,ma,ma))
wrong_mask=bytearray(ma);wrong_mask[m.G*4]^=1
bad('one-bit mask',lambda:m.validate(h,q,k,sa,sa,ma,wrong_mask))
bad('matching wrong mask',lambda:m.validate(h,q,k,sa,sa,wrong_mask,wrong_mask))
poison=m.POISON*(3*8+2*m.G)
bad('matching unwritten scores',lambda:m.validate(h,q,k,poison,poison,ma,ma))
for bits in (0x7fc00000,0x7f800000,0xbf800000):
    a=bytearray(sa);struct.pack_into('<I',a,m.G*4,bits)
    bad('matching nonfinite/negative '+str(bits),lambda:m.validate(h,q,k,a,a,ma,ma))
a=bytearray(sa);a[0]^=1
bad('matching guard change',lambda:m.validate(h,q,k,a,a,ma,ma))
bad('short full array',lambda:m.validate(h,q,k,sa[:-4],sa[:-4],ma,ma))
bad('wrong causal first_token',lambda:m.validate(dict(h,first=1),q,k,sa,sa,ma,ma))
a=bytearray(q);a[m.G*4:(m.G+512)*4],a[(m.G+512)*4:(m.G+1024)*4]=q[(m.G+512)*4:(m.G+1024)*4],q[m.G*4:(m.G+512)*4]
bad('swapped query rows',lambda:m.validate(h,a,k,sa,sa,ma,ma))
a=bytearray(k);a[m.G*2:(m.G+128)*2],a[(m.G+7*128)*2:(m.G+8*128)*2]=k[(m.G+7*128)*2:(m.G+8*128)*2],k[m.G*2:(m.G+128)*2]
bad('swapped key rows',lambda:m.validate(h,q,a,sa,sa,ma,ma))
# Lowest-index tie rule is independent from any GPU histogram implementation.
demanded=[3]
assert m.rank_words([0]*5,2,1)==demanded
qzero=m.QGUARD+bytes(3*512*4)+m.QGUARD
zero=bytearray(sa);ties=bytearray(ma)
for t in range(3):
    for b in range(t+3):struct.pack_into('<f',zero,(m.G+t*8+b)*4,0.)
    struct.pack_into('<I',ties,(m.G+t)*4,3)
m.validate(h,qzero,k,zero,zero,ties,ties)
bad('wrong lowest-index ties',lambda:m.validate(h,qzero,k,zero,zero,ma,ma))
# Distinguish a changed head-sum order and a changed lane butterfly even when
# both arms produce the same wrong arrays and the top-k set still looks right.
for kind in ('heads','lanes'):
    x=bytearray(m.QGUARD+bytes(3*512*4)+m.QGUARD)
    keys=bytearray(m.KGUARD+bytes(8*128*2)+m.KGUARD)
    for t in range(3):
        for j,val in enumerate((1e8,3.,3.,3.)):
            at=(t*4+j)*128 if kind=='heads'else t*512+j
            struct.pack_into('<f',x,(m.G+at)*4,val)
    for b in range(8):
        for d in range(128):struct.pack_into('<e',keys,(m.G+b*128+d)*2,float(b+1))
    values=bytearray(sa)
    for t in range(3):
        for b in range(t+3):struct.pack_into('<f',values,(m.G+t*8+b)*4,m.score(x,keys,t,b)[0])
    m.validate(h,x,keys,values,values,ma,ma)
    expected=m.score(x,keys,0,0)[0]
    wrong=m.f32(1e8+9.)if kind=='heads'else m.f32(m.f32(m.f32(1e8+3.)+3.)+3.)
    assert wrong!=expected
    broken=bytearray(values);struct.pack_into('<f',broken,m.G*4,wrong)
    bad('matching wrong '+kind+' reduction',lambda:m.validate(h,x,keys,broken,broken,ma,ma))
logs=[]
for i in range(28):logs.append(dict(record=i,kind='case',rows=3,exact=True,guards=True,immutable=True))
logs.append(dict(graph_contract=True,native_score_blocks=513,pair_score_blocks=257,mark_functions=1,nodes=4))
for depth in (8192,32768,131072):
    logs.append(dict(timing_graph_contract=True,depth=depth,nodes_per_arm=6,native_score_x=512,candidate_score_x=256,score_y=257,threads=256,same_mark=True))
    for i in range(14):logs.append(dict(depth=depth,timing_round=i,warmup=i<2,first=i%2,calls=12,control_ms=4.,candidate_ms=3.9))
logs.append(dict(complete=True,records=154,graph_replays=3,timing_pairs=42,timed_full_array_comparisons=504,retired=True,archive_closed=True,model_inference=False))
m.log_check(logs)
for i,field,val in [(28,'nodes',3),(28,'mark_functions',2),(29,'same_mark',False),(30,'calls',11),(30,'warmup',False),(30,'candidate_ms',float('nan')),(31,'first',0),(74,'records',153),(74,'retired',False)]:
    broken=copy.deepcopy(logs);broken[i][field]=val
    bad('log/'+field,lambda:m.log_check(broken))
print(json.dumps(dict(passed=True,GPU_used=False,full_score_mask_oracle_positive_cases=2,negative_controls_rejected=refused)))
