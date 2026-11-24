#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Complete selected-register-even/candidate arrays, FP64 and graph binding."""
import importlib.util
import json
from pathlib import Path

path=Path(__file__).with_name('review-hc-moe-register-even.py')
spec=importlib.util.spec_from_file_location('hc_register_even_arrays',path)
parent=importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)

def protocol(records):
    cases,timing=parent.protocol(records,timing_field='wave_scale')
    expected=[dict(graph_binding=v,argument_values_checked=16,
        pointer_values_checked=11,grid=[2048,1,1],block=[256,1,1],
        gate_stride=513,used=10,parts=3,hidden=2560,eps_bits=897988541,
        in_place_next=True,distinct_function=True)for v in range(2)]
    assert [r for r in records if 'graph_binding' in r]==expected
    return cases,timing

def check(root,expected):
    result=parent.check(root,expected,protocol_reader=protocol,
        scope='Selected HC MoE register-even versus private shared wave-owned scale fold')
    return dict(**result,graph_argument_values_checked=32,
        graph_pointer_values_checked=22,graph_block_threads=256,
        original_gate_stride=513)
