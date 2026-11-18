# SPDX-License-Identifier: MIT
"""Synthetic review discrimination, no model/forward/GPU work."""
import array, json, math, os, struct, sys, tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/qualification'))
from moe_routed_fp64_review import review
os.umask(0o077)
cases=[]
def put(p,fmt,values):
    if fmt=='e':p.write_bytes(b''.join(struct.pack('<e',v)for v in values))
    else:p.write_bytes(array.array(fmt,values).tobytes())
def values(n):return [((i*13)%127+1)/1024 for i in range(n)]
with tempfile.TemporaryDirectory(prefix='lie-routed-review-') as name:
    p=Path(name);o=p/'output';o.mkdir()
    ids=list(range(10))*4;w=values(40);pair=values(25600);scaled=values(25600);inv=[1.]*40;down=values(102400);final=values(10240)
    chunks=[ids,w,[1e-9]*40,pair,pair,pair,[1e-9]*25600,pair,scaled,inv,down,[1e-9]*102400,down,final,[1e-9]*10240]
    raw=[v for c in chunks for v in c];put(o/'moe-routed-reference.f64','d',raw)
    files=[('moe-selected-last4.i32','i',ids),('moe-combine-weights-last4.f32','f',w),('routed-pair-last4.f32','f',pair),('routed-output-last4.f16','e',down),('moe-output-last4.f32','f',final),('routed-scaled-last4.f16','e',scaled),('routed-inverse-last4.f32','f',inv)]
    for n,f,v in files:put(p/n,f,v)
    assert review(p,o)['passed'];cases.append('valid')
    for n,f,v in files:
        bad=list(v);bad[0]+=1;put(p/n,f,bad);assert not review(p,o)['passed'];put(p/n,f,v);cases.append('wrong-'+n)
    bad=list(raw);bad[-1]=math.nan;put(o/'moe-routed-reference.f64','d',bad)
    try:review(p,o)
    except ValueError:cases.append('nonfinite')
    else:raise AssertionError('Nonfinite reference accepted')
    (o/'moe-routed-reference.f64').write_bytes(b'bad')
    try:review(p,o)
    except ValueError:cases.append('size')
    else:raise AssertionError('Truncated reference accepted')
result=dict(passed=True,synthetic_cases=len(cases),cases=cases,CPU_model_forward=False,GPU_used=False)
if len(sys.argv)==2:Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
