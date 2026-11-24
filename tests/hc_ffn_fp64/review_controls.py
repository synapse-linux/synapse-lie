# SPDX-License-Identifier: MIT
"""Synthetic error-statistic controls; no original model arithmetic."""
from pathlib import Path
import array
import json
import math
import os
import sys
import tempfile

os.umask(0o077)
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/qualification'))
from hc_ffn_fp64_review import review, compare, DC, MC, IC
cases=[]
with tempfile.TemporaryDirectory(prefix='lie-ffn-review-') as tmp:
    root=Path(tmp);source=root/'inputs';output=root/'output';source.mkdir();output.mkdir()
    native={}
    for name,size in [('ffn-down-last16.f32',DC),('ffn-silu-last16.f32',DC),
                      ('ffn-mixed-last16.f32',MC),('ffn-inject-last16.f32',IC)]:
        native[name]=array.array('f',((i*7%31-15)*.125 for i in range(size)))
        (source/name).write_bytes(native[name].tobytes())
    data=array.array('d')
    for name in ['ffn-down-last16.f32','ffn-silu-last16.f32','ffn-mixed-last16.f32',
                 'ffn-inject-last16.f32','ffn-mixed-last16.f32']:
        values=native[name];data.extend(list(values));data.extend([1e-4]*len(values))
    data.extend([0.]*MC);data.extend([1e-4]*MC)
    p=output/'ffn-reference.f64';p.write_bytes(data.tobytes())
    assert review(source,output)['passed'];cases.append('exact-synthetic-positive')
    for index in [0,DC*4,DC*4+MC*2,DC*4+MC*2+IC*2]:
        changed=data[:];changed[index]+=1;p.write_bytes(changed.tobytes())
        assert not review(source,output)['passed'];cases.append('reject-single-output-corruption')
    for index in [DC,3*DC,4*DC+MC]:
        changed=data[:];changed[index]=-1;p.write_bytes(changed.tobytes())
        try:review(source,output)
        except ValueError:pass
        else:raise AssertionError('Negative error bound accepted')
        cases.append('reject-negative-bound')
    p.write_bytes(data.tobytes()[:-8])
    try:review(source,output)
    except ValueError:pass
    else:raise AssertionError('Truncated reference accepted')
    cases.append('reject-truncation')
    p.write_bytes(data.tobytes());changed=data[:];changed[0]=math.nan;p.write_bytes(changed.tobytes())
    try:review(source,output)
    except ValueError:pass
    else:raise AssertionError('Nonfinite reference accepted')
    cases.append('reject-nonfinite')
    assert not compare([0.]*16,[0.]*16,[1.]*16,4)['passed'];cases.append('unobservable-negatives-not-qualification')
print(json.dumps(dict(passed=True,cases=cases,GPU_used=False,CPU_model_forward=False)))
