# SPDX-License-Identifier: MIT
"""Preserve the zero/cancellation and F16 midpoint diagnostics separately."""
import gzip,importlib.util,json,struct
from pathlib import Path
import numpy as np
h=Path(__file__).resolve().parent;p=json.loads((h/'window-plan.json').read_text());r=h/p['label']
spec=importlib.util.spec_from_file_location('reader',r/'review-attention-fixed-shape.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
case=m.CASES[0]
with gzip.open(r/'arrays.bin.gz','rb')as f:
 assert m.read_exact(f,8)==b'LIEAQF02';head=struct.unpack('<8Q',m.read_exact(f,64));assert head==(*case,0,*m.shape(case)[1:],32)
 a,b=m.read_arrays(f,case),m.read_arrays(f,case);assert not f.read(1)
assert all(np.array_equal(x,y)for x,y in zip(a,b,strict=True))
ref=m.literal_reference(r/'literal-reference.bin');raw=ref[0,0][np.arange(1024)%3]
gate=a[1][32:-32].view('<f4').reshape(24,1025,256)[:,:1024,:]
want=np.ldexp(raw[:,1:48:2,:].astype('<f4'),-19).transpose(1,0,2)
zero=want==0
expected_v=np.ldexp(raw[:,50:52,:].astype(np.float64),-19).reshape(1024,512)
v=a[3][32:32+1024*512].view('<f2').reshape(1024,512)
nearest=expected_v.astype('<f2');different=v.view('<u2')!=nearest.view('<u2')
midpoint=(v.astype(np.float64)+nearest.astype(np.float64))/2
gate_delta=gate.astype(np.float64)-want.astype(np.float64)
idx=tuple(np.unravel_index(np.argmax(np.abs(gate_delta)),gate.shape))
out=dict(passed=True,CPU_only=True,GPU_used=False,numerical_qualification_claimed=False,
 gate_expected_zero_values=int(np.count_nonzero(zero)),
 gate_zero_nonzero_residual_values=int(np.count_nonzero(zero&(gate!=0))),
 gate_expected_zero_max_abs_residual=float(np.max(np.abs(gate_delta[zero]))),
 gate_worst_abs_error=dict(index=list(map(int,idx)),actual=float(gate[idx]),expected=float(want[idx]),error=float(gate_delta[idx])),
 V_different_bits=int(np.count_nonzero(different)),
 V_differences_at_exact_half_midpoints=int(np.count_nonzero(different&(expected_v==midpoint))),
 V_differences_away_from_half_midpoints=int(np.count_nonzero(different&(expected_v!=midpoint))),
 V_max_abs_output_difference=float(np.max(np.abs(v.astype(np.float64)-nearest.astype(np.float64)))),
 raw_arithmetic_cause_established=False,normal_default_changed=False)
with(h/'rounding-analysis.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out))
