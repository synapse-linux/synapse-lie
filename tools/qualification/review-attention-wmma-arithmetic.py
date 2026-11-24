# SPDX-License-Identifier: MIT
"""Independent payload/prefix reader. Arithmetic differences are diagnostics."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(data):
    need(data[:8] == b'LIEAQW01' and len(data) >= 72, 'Archive magic/header')
    header = struct.unpack_from('<8Q', data, 8)
    need(header == (0,0,256,16,16,2560,160,1), 'Frozen arithmetic shape/banks')
    cursor = 72
    arrays = []
    for dtype, count, shape in [('<u1',16*80*34,(16,80,34)),
            ('<u2',16*2560,(16,2560)), ('<u2',16*2560,(16,2560)),
            ('<f4',160*16*16,(160,16,16)), ('<f4',16*16,(16,16))]:
        size = np.dtype(dtype).itemsize*count
        need(cursor+size <= len(data), 'Truncated arithmetic payload')
        arrays.append(np.frombuffer(data, dtype=dtype, count=count, offset=cursor).reshape(shape))
        cursor += size
    need(cursor == len(data), 'Trailing arithmetic payload')
    return arrays


def analyze(data):
    weights, inputs, decoded, wmma, scalar = read(data)
    scales = weights[:,:,0].astype(np.uint16) | (weights[:,:,1].astype(np.uint16)<<8)
    exponent = (scales>>10)&31
    need(np.all((scales == 0) | ((exponent>=2)&(exponent<=5)&((scales&1023)==0))),
         'Original power-of-two Q8 scales')
    codes = weights[:,:,2:].copy().view(np.int8).astype(np.int64)
    factors = np.where(scales == 0,0,
                       np.where(scales&0x8000,-1,1)*(1 << np.maximum(exponent.astype(np.int64)-2,0)))
    weight_integer = (codes*factors[:,:,None]).reshape(16,2560)
    expected_decoded = np.ldexp(weight_integer.astype(np.float64),-13).astype('<f2')
    actual_decoded = decoded.view('<f2')
    need(np.isfinite(actual_decoded).all() and
         np.array_equal(actual_decoded,expected_decoded), 'Original reconstruction values differ')
    # Preserve the sign-of-zero inventory rather than treating it as weight loss.
    zero_sign_differences = int(np.count_nonzero((expected_decoded == 0) &
        (expected_decoded.view('<u2') != decoded)))
    input_values = inputs.view('<f2').astype(np.float64)
    integers = np.ldexp(input_values,6)
    need(np.isfinite(integers).all() and np.equal(integers,np.rint(integers)).all()
         and np.all(np.abs(integers)<=5), 'Original exact F16 input grid')
    # Actual payload decoding, independently of the C index-derived dot helper.
    products = integers.astype(np.int64)[:,None,:]*weight_integer[None,:,:]
    need(np.all(np.sum(np.abs(products),axis=2) <= 13107200), 'Exact-sum integer bound')
    prefix = np.cumsum(products,axis=2)[:,:,15::16].transpose(2,0,1)
    expected = np.ldexp(prefix.astype(np.float64),-19).astype('<f4')
    need(np.isfinite(wmma).all() and np.isfinite(scalar).all(), 'Finite GPU arrays')
    need(np.array_equal(scalar.view('<u4'),expected[-1].view('<u4')), 'Scalar GPU exact control')
    different = wmma.view('<u4') != expected.view('<u4')
    positions = np.argwhere(different)
    first = None
    if len(positions):
        index = tuple(positions[0])
        first = dict(step=int(index[0]),k_prefix=(int(index[0])+1)*16,
            token=int(index[1]),projection_row=256+int(index[2]),
            integer_numerator=int(prefix[index]),actual=float(wmma[index]),
            expected=float(expected[index]),actual_bits=int(wmma[index].view('<u4')),
            expected_bits=int(expected[index].view('<u4')))
    return dict(payload_analysis_completed=True, numerical_qualification_claimed=False,
        model_inference=False, performance_assessed=False, original_decoded_values_checked=40960,
        decoded_zero_sign_differences=zero_sign_differences,
        scalar_GPU_control_values=256, scalar_GPU_control_exact=True,
        WMMA_checkpoint_values=40960,WMMA_different_bits=int(np.count_nonzero(different)),
        WMMA_max_abs_error=float(np.max(np.abs(wmma.astype(np.float64)-expected.astype(np.float64)))),
        first_WMMA_difference=first,
        different_values_per_K16_checkpoint=np.count_nonzero(different,axis=(1,2)).tolist(),
        final_WMMA_bits=wmma[-1].view('<u4').tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=analyze(args.archive.read_bytes())
    with args.output.open('x') as stream:
        json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))
