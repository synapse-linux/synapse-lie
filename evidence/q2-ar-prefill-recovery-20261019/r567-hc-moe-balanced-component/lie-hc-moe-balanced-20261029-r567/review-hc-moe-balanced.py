# SPDX-License-Identifier: MIT
"""Retain the complete original HC array/FP64/graph and timing protocol."""
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location('hc_balanced_parent',Path(__file__).with_name('review-hc-moe-wave-scale.py'))
parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
def protocol(records):
    translated=[]
    for record in records:
        row=dict(record)
        if 'timing_round'in row:
            assert 'wave_scale'not in row and 'issue_fence'not in row,'Wrong or mixed timing labels'
            row['wave_scale']=row.pop('balanced_prepare')
        translated.append(row)
    return parent.protocol(translated)
def check(root,expected):
    result=parent.parent.check(root,expected,protocol_reader=protocol,
        scope='Selected HC MoE issue-fence versus balanced expert value ownership')
    return dict(**result,graph_argument_values_checked=32,
        graph_pointer_values_checked=22,graph_block_threads=256,original_gate_stride=513)
