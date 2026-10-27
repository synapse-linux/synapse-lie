# SPDX-License-Identifier: MIT
"""Explicitly synthetic reader fixtures; never GPU or performance evidence."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location('attention_reader',Path(__file__).with_name('review-attention-fixed-shape.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference',required=True,type=Path)
parser.add_argument('--output',required=True,type=Path)
args = parser.parse_args()
reference = m.literal_reference(args.reference)
case = (3,2,1,2)
rows,position,bank,_ = case
padded,qcount,kcount = m.shape(case)
arrays = [np.full(qcount,m.Q_SENTINEL,dtype='<u4') for _ in range(2)] + [np.full(kcount,0x7e55,dtype='<u2') for _ in range(2)]
q,gate = [a[m.G:-m.G].view('<f4').reshape(24,padded,256) for a in arrays[:2]]
q[:,:rows,:] = m.normalized(reference,case,0,False).astype('<f4')
raw = reference[bank,bank][np.arange(rows)%3]
gate[:,:rows,:] = np.ldexp(raw[:,1:48:2,:].astype('<f4'),-19).transpose(1,0,2)
begin,end = m.G+position*512,m.G+(position+rows)*512
arrays[2][begin:end] = m.normalized(reference,case,0,True).transpose(1,0,2).reshape(rows,512).astype('<f2').view('<u2').ravel()
arrays[3][begin:end] = np.ldexp(raw[:,50:52,:].astype('<f4'),-19).reshape(rows,512).astype('<f2').view('<u2').ravel()
checked = m.check_arrays(arrays,arrays,reference,case,0)
assert checked['all_values_checked'] == 3*13312
refused = []


def reject(name, call):
    try:
        call()
    except (ValueError, EOFError):
        refused.append(name)
    else:
        raise AssertionError('Reader accepted '+name)


for role in range(4):
    indices = [m.G,m.G+(23*padded+rows-1)*256+255] if role<2 else [begin,end-1]
    for index in indices:
        wrong = [x.copy() for x in arrays]
        wrong[role][index] ^= 1
        reject('candidate role%d index%d'%(role,index),lambda: m.check_arrays(arrays,wrong,reference,case,0))
for role in [1,3]:
    wrong = [x.copy() for x in arrays]
    wrong[role][m.G if role==1 else end-1] ^= 1
    diagnostic=m.check_arrays(wrong,wrong,reference,case,0)
    key='gate_literal_different_values' if role==1 else 'v_literal_half_different_values'
    assert diagnostic[key]>0
for role in range(4):
    for index in [0,-1]:
        wrong = [x.copy() for x in arrays]
        wrong[role][index] ^= 1
        reject('both arms guard role%d index%d'%(role,index),lambda: m.check_arrays(wrong,wrong,reference,case,0))
wrong = [x.copy() for x in arrays]
wrong[0][m.G] = 0x7fc00001
reject('nonfinite query',lambda: m.check_arrays(wrong,wrong,reference,case,0))
wrong = [x.copy() for x in arrays]
wrong[2][begin] = 0x7e55
reject('nonfinite/unwritten key',lambda: m.check_arrays(wrong,wrong,reference,case,0))
for role in [1,3]:
    wrong=[x.copy() for x in arrays]
    wrong[role][m.G if role==1 else begin]=0x7fc00001 if role==1 else 0x7e55
    reject('nonfinite gate/V role%d'%role,lambda: m.check_arrays(wrong,wrong,reference,case,0))
m.changed_input(None,'a',None,'b',0)
m.changed_input('a','b','c','d',1)
reject('changed-input graph replay still old',lambda: m.changed_input('a','a','c','d',1))
reject('changed-input payload still old',lambda: m.changed_input('a','b','c','c',1))
m.numerical_contract(dict(exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True))
for field,value in [('exactness_class','scalar-exact'),('independent_raw_FP64_diagnostic_only',False)]:
    wrong=dict(exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True);wrong[field]=value
    reject('wrong numerical contract '+field,lambda:m.numerical_contract(wrong))
reject('archive short read',lambda: m.read_exact(io.BytesIO(b'a'),2))
reject('complete review without GPU records',lambda: m.timing([]))

records = []
for c in m.CASES:
    for rnd in range(6):
        for order in range(2):
            arm = (rnd%2+order)%2
            records.append(dict(timing=True,rows=c[0],round=rnd,order=order,arm=arm,
                warmup_round=rnd<2,replays=8,prewarm_replays=8,complete_operator_ms=1+arm*0.01+rnd*0.001))
assert len(m.timing(records)) == 7
for field,value in [('rows',1),('round',99),('order',1),('arm',1),
                    ('warmup_round',False),('replays',1),('prewarm_replays',0),
                    ('complete_operator_ms',0),('complete_operator_ms',float('nan'))]:
    wrong = [dict(x) for x in records]
    wrong[0][field] = value
    reject('timing '+field+' '+str(value),lambda: m.timing(wrong))
reject('timing missing sample',lambda: m.timing(records[:-1]))
result = dict(passed=True,synthetic_CPU_only=True,GPU_used=False,model_inference=False,
    actual_GPU_fixture_passed=False,full_small_frame_values=checked['all_values_checked'],
    timing_shapes_verified=7,wrong_records_rejected=refused,
    exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True,
    common_mode_literal_differences_reported_not_scalar_exact_qualified=True,
    partial_results_never_accepted=True)
with args.output.open('x') as stream:
    json.dump(result,stream,indent=2);stream.write('\n')
print(json.dumps(result))
