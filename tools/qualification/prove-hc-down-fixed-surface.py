#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reuse the native integer ownership proof; no numerical/device claim."""
import importlib.util
import json
from pathlib import Path

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('hc_native_tile',here/'prove-hc-down-tile.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
native=module.tile(64,32,256)
assert native['LDS_buffers']==1 and native['LDS_bytes']==50688
assert native['stages']==40 and native['barriers']==81
assert native['threads']==256 and native['waves']==8
shape=next(v for v in native['tails']if v['rows']==2048)
assert shape['grid']==[5,64]and shape['unique_outputs']==2048*320
source=(here.parents[1]/'kernels/hip/qwen_flash/hc_down_fixed_surface.hip').read_text()
assert source.count('#include "hc_down_f16_body.inc"')==2
assert '#define LIE_HC_DOWN_INPUT_PANEL 1\n#include "hc_down_f16_body.inc"' in source
assert 'constexpr int BM=64,BN=32,WTM=16,WTN=16,BK=256,NBUF=1;'in source
assert 'constexpr int M=320,K=10240,T=2048,ldw=10240,ldx=10240;'in source
assert 'constexpr float scale=0.25f;'in source
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,
    candidate_numerically_qualified=False,performance_assessed=False,
    grid=shape['grid'],unique_outputs=shape['unique_outputs'],
    LDS_bytes=native['LDS_bytes'],stages=40,barriers=81,
    shared_original_numerical_body=True)))
