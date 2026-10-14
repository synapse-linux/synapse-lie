#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Diagnose FP32 HC reduction order using retained GPU captures, without a forward."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--captures', required=True, type=Path)
    p.add_argument('--compiler-artifacts', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    original = a.captures/'native-forward-diagnostic-r2'
    native = a.captures/'native-forward-diagnostic-r1'
    original_receipt = json.loads((original/'result.json').read_text())
    native_receipt = json.loads((native/'result.json').read_text())
    if original_receipt['exit_code'] or native_receipt['exit_code'] != 125:
        raise ValueError('Unexpected retained diagnostic exit codes')
    om = json.loads((original/'activation-manifest.json').read_text())
    nm = json.loads((original/'native-activation-manifest.json').read_text())
    inputs = {}

    def read(directory, group, name, dtype):
        path = directory/group/name
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != (om if group == 'original-activations' else nm)[group+'/'+name]:
            raise ValueError('GPU capture changed: '+str(path))
        inputs[str(path)] = digest
        return np.frombuffer(data, dtype=dtype)

    def floats(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def butterfly(values, offsets):
        for offset in offsets:
            values = np.add(values, values[:,np.arange(values.shape[1]) ^ offset], dtype=np.float32)
        return values

    # Shape is the retained 64-row original-weight prefill capture, not an
    # arbitrary invocation or synthetic CPU model forward.
    h = read(original,'original-activations','hc-000-h.bf16','<u2')
    nh = read(native,'native-activations','hc-000-h.bf16','<u2')
    if h.size != 64*4*2560 or not np.array_equal(h,nh):
        raise ValueError('Original/native first HC inputs differ')
    x = floats(h).reshape(64,4,10,256).transpose(0,2,1,3).reshape(-1,64,4)
    squared = np.multiply(x,x,dtype=np.float32)
    lanes = squared[:,:,1].copy()
    for k in (0,2,3):
        lanes = np.add(lanes,squared[:,:,k],dtype=np.float32)
    lanes = butterfly(lanes,(16,8,4,2,1))
    projected = np.add(lanes[:,0],lanes[:,32],dtype=np.float32)
    expected = read(original,'original-activations','hc-000-pss.f32','<f4')
    previous = read(native,'native-activations','hc-000-pss.f32','<f4')
    stages = [{'stage':'partial-squares','elements':expected.size,
               'original_order_exact':int(np.count_nonzero(projected==expected)),
               'previous_native_exact':int(np.count_nonzero(previous==expected)),
               'max_original_order_abs':float(np.max(np.abs(projected-expected)))}]
    for field,stage in (('normed','norm'),('act','act'),('mixed','mix')):
        values = floats(read(original,'original-activations','hc-000-'+field+'.bf16','<u2')).reshape(-1,32)
        expected = read(original,'original-activations','hc-000-'+stage+'_sums.f32','<f4')
        old = butterfly(values.copy(),(16,8,4,2,1))[:,0]
        v = values.reshape(-1,8,4)
        lanes = v[:,:,1].copy()
        for k in (0,2,3):
            lanes = np.add(lanes,v[:,:,k],dtype=np.float32)
        projected = butterfly(lanes,(4,2,1))[:,0]
        stages.append({'stage':stage+'-group32','elements':expected.size,
                       'original_order_exact':int(np.count_nonzero(projected==expected)),
                       'previous_native_order_on_original_inputs_exact':int(np.count_nonzero(old==expected)),
                       'max_original_order_abs':float(np.max(np.abs(projected-expected)))})
    artifacts = json.loads(a.compiler_artifacts.read_text())
    compiler_files = []
    for row in artifacts['files']:
        if hashlib.sha256(row['contents'].encode()).hexdigest() != row['sha256']:
            raise ValueError('Retained compiler artifact changed')
        compiler_files.append({'path':row['path'],'sha256':row['sha256']})
    result = {'schema':'synapse-lie.tensorfold-hc-order-diagnostic.v1',
              'scope':'Read-only offline arithmetic on immutable original GPU captures; no CPU model forward, new GPU run, numerical-port qualification or performance evidence',
              'capture_source_pin':json.loads((original/'original-header.json').read_text())['source_pin'],
              'retained_native_failure':original_receipt['retained_native_failure'],
              'partial_squares_order':'Four adjacent squared BF16 values per lane, sequential FP32 accumulation; xor16/8/4/2/1; sum two warps',
              'group32_order':'Four adjacent values sequentially per lane; xor4/2/1 of eight lanes',
              'stages':stages,'inputs':inputs,'compiler_files':compiler_files,
              'all_conditional_reductions_exact':all(v['original_order_exact']==v['elements'] for v in stages)}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'all_conditional_reductions_exact':result['all_conditional_reductions_exact'],'stages':stages}))
    raise SystemExit(0 if result['all_conditional_reductions_exact'] else 1)


if __name__ == '__main__':
    main()
