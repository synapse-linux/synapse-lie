# SPDX-License-Identifier: MIT
"""Synthetic error-statistic controls; no original model arithmetic."""
from pathlib import Path
import array
import json
import math
import os
import struct
import sys
import tempfile
os.umask(0o077)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/qualification'))
from moe_input_fp64_review import review, RC, UC, HC
cases=[]
with tempfile.TemporaryDirectory(prefix='lie-moe-review-') as tmp:
    root=Path(tmp);source=root/'inputs';output=root/'output';source.mkdir();output.mkdir()
    vectors={n:[(i*7%31-15)*.125 for i in range(n)] for n in [RC,UC,HC]}
    for name,size in [('router-logits-last16.f32',RC),('shared-output-last16.f32',HC)]:
        (source/name).write_bytes(array.array('f',vectors[size]).tobytes())
    (source/'shared-pair-last16.f16').write_bytes(b''.join(struct.pack('<e',v)for v in vectors[UC]))
    data=array.array('d')
    for index,size in enumerate([RC]*2+[UC]*6+[HC]*5):
        data.extend([1e-4]*size if index in [1,5,9] else vectors[size])
    p=output/'moe-reference.f64';p.write_bytes(data.tobytes())
    assert review(source,output)['passed'];cases.append('exact-positive')
    for index in [0,2*RC+2*UC,2*RC+6*UC]:
        changed=data[:];changed[index]+=1;p.write_bytes(changed.tobytes())
        assert not review(source,output)['passed'];cases.append('single-stage-corruption')
    for index in [RC,2*RC+3*UC,2*RC+6*UC+HC]:
        changed=data[:];changed[index]=-1;p.write_bytes(changed.tobytes())
        try:review(source,output)
        except ValueError:pass
        else:raise AssertionError('Negative bound accepted')
        cases.append('negative-bound')
    for raw in [data.tobytes()[:-8],array.array('d',[math.nan]+list(data[1:])).tobytes()]:
        p.write_bytes(raw)
        try:review(source,output)
        except ValueError:pass
        else:raise AssertionError('Invalid reference accepted')
        cases.append('invalid-reference')
    p.write_bytes(data.tobytes());pair=source/'shared-pair-last16.f16';valid=pair.read_bytes()
    for raw in [valid[:-2],b'\x00\x7e'+valid[2:]]:
        pair.write_bytes(raw)
        try:review(source,output)
        except ValueError:pass
        else:raise AssertionError('Invalid native half accepted')
        cases.append('invalid-native-half')
print(json.dumps(dict(passed=True,cases=cases,GPU_used=False,CPU_model_forward=False)))
