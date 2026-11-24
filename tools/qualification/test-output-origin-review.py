# SPDX-License-Identifier: MIT
import copy,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('origin_reader',P/'review-output-origin-window.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
refused=0
for aligned in [False,True]:
    residue=[0,0,0]if aligned else[32,32,64]
    graphs=[dict(bindings=[[4096+v for v in residue]+[2048]for _ in range(n)])for n in[2,3,3]]
    assert len(m.origin_check(graphs,aligned)['actual_payload_residues'])==8
    for g in range(3):
        for b in range(len(graphs[g]['bindings'])):
            for slot in range(3):
                bad=copy.deepcopy(graphs);bad[g]['bindings'][b][slot]+=16
                try:m.origin_check(bad,aligned)
                except AssertionError:refused+=1
                else:raise AssertionError('Origin reader accepted a wrong pointer')
    for bad in [graphs[:2],graphs+[graphs[0]],graphs[:2]+[dict(bindings=[])]]:
        try:m.origin_check(bad,aligned)
        except AssertionError:refused+=1
        else:raise AssertionError('Origin reader accepted missing/extra graph loans')
assert refused==54
print('Origin reader PASS: two origins,54 wrong-loan refusals; CPU only')
