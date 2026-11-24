# SPDX-License-Identifier: MIT
"""CPU reader controls; this file never invokes a GPU or a model."""
import importlib.util
import json
from pathlib import Path
import struct
import sys

import numpy as np

source=Path(__file__).with_name('review-attention-wmma-arithmetic.py')
spec=importlib.util.spec_from_file_location('reader',source)
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)

# Asymmetric synthetic bytes, independently known integer arithmetic.
row=np.arange(16)[:,None]
block=np.arange(80)[None,:]
scales=((2+(row+block)%4)<<10).astype('<u2')
scales[(row*3+block)%13 == 0]=0
scales[((row+block)%3 == 1)&(scales != 0)] |= 0x8000
codes=(((row[:,:,None]*29+block[:,:,None]*13+np.arange(32))%256)-128).astype('i1')
weights=np.empty((16,80,34),dtype='u1')
weights[:,:,:2]=scales.view('u1').reshape(16,80,2);weights[:,:,2:]=codes.view('u1')
input_integer=((np.arange(16)[:,None]*7+np.arange(2560)[None,:]*3)%11)-5
inputs=np.ldexp(input_integer.astype(np.float64),-6).astype('<f2')
decoded=(codes.astype(np.float64)*scales.view('<f2').astype(np.float64)[:,:,None]).reshape(16,2560).astype('<f2')
products=inputs.astype(np.float64)[:,None,:]*decoded.astype(np.float64)[None,:,:]
prefix=np.cumsum(products,axis=2)[:,:,15::16].transpose(2,0,1).astype('<f4')
valid=b'LIEAQW01'+struct.pack('<8Q',0,0,256,16,16,2560,160,1)+b''.join(
    x.tobytes() for x in [weights,inputs,decoded,prefix,prefix[-1]])
result=reader.analyze(valid)
assert result['WMMA_different_bits']==0 and result['scalar_GPU_control_exact']

def corrupt(offset,word):
    out=bytearray(valid);out[offset:offset+len(word)]=word;return bytes(out)

weights_at=72;input_at=weights_at+16*80*34
decoded_at=input_at+16*2560*2
wmma_at=decoded_at+16*2560*2
scalar_at=wmma_at+160*16*16*4
bad={
 'magic':b'X'+valid[1:],
 'shape':corrupt(8,struct.pack('<Q',1)),
 'truncated':valid[:-1],
 'trailing':valid+b'X',
 'scale':corrupt(weights_at,struct.pack('<H',0x3c00)),
 'decoded_weight':corrupt(decoded_at,struct.pack('<H',0x3c00)),
 'input_grid':corrupt(input_at,struct.pack('<H',0x3555)),
 'WMMA_NaN':corrupt(wmma_at,struct.pack('<I',0x7fc00000)),
 'scalar_control':corrupt(scalar_at,struct.pack('<f',123.0)),
}
for name,data in bad.items():
    try:reader.analyze(data)
    except ValueError:pass
    else:raise AssertionError('Reader accepted '+name)
# A finite WMMA error must remain a reported diagnostic, never an exact gate.
changed=reader.analyze(corrupt(wmma_at,struct.pack('<f',123.0)))
assert changed['WMMA_different_bits']==1
assert changed['numerical_qualification_claimed'] is False
out=dict(passed=True,CPU_fixture_only=True,GPU_used=False,model_inference=False,
         malformed_payloads_rejected=list(bad),finite_WMMA_error_reported_not_qualified=True,
         positive_values_checked=40960,source=str(source))
Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
