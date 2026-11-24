#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject corrupted mixer-only graph/steady/full-array CPU evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import struct

spec=importlib.util.spec_from_file_location('legacy_hc_contract_fixture',
    Path(__file__).with_name('test-hc-q8-register-even-review.py'))
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
m=fixture.m
symbols=dict(producer='_ZselectedProducer',down='_ZselectedDown',
    native='_ZselectedMixer',candidate='_ZprivateMixer')
logs=copy.deepcopy(fixture.logs)
for node in logs:
    if 'graph_node' in node:
        arm,stage=divmod(node['node'],3)
        node['name']=[symbols['producer'],symbols['down'],symbols['candidate' if arm else 'native']][stage]
assert m.graph_contract(logs,symbols,mixer_only=True)['raw_argument_values_checked']==186
refused=[]
def bad(name,call):
    try:call()
    except (ValueError,KeyError,IndexError):refused.append(name)
    else:raise AssertionError('Bad current-view evidence accepted: '+name)
for index,node in enumerate(logs):
    if 'graph_node' not in node:continue
    for arg in range(len(node['args'])):
        wrong=copy.deepcopy(logs);wrong[index]['args'][arg]='ff'*len(bytes.fromhex(node['args'][arg]))
        bad('argument-'+str((index,arg)),lambda:m.graph_contract(wrong,symbols,mixer_only=True))
    for field,value in [('name','_Zwrong'),('grid',[1,1,1]),('block',[32,1,1]),('dynamic_lds',16)]:
        wrong=copy.deepcopy(logs);wrong[index][field]=value
        bad('node-'+str((index,field)),lambda:m.graph_contract(wrong,symbols,mixer_only=True))
bad('old-producer-contract',lambda:m.graph_contract(logs,symbols))
for role in symbols:
    wrong=dict(symbols);wrong[role]='_Zwrong'
    bad('symbol-'+role,lambda:m.graph_contract(logs,wrong,mixer_only=True))
records=copy.deepcopy(fixture.records)
for row in records:
    if 'timing_trial' in row:
        row.update(calls=32,conditioning_calls=8,parent_ms=96.,candidate_ms=95.)
assert m.transcript(records,steady=True)['parent_ms']==3.
bad('old-timing-contract',lambda:m.transcript(records))
for pos,row in enumerate(records):
    if 'timing_trial' not in row:continue
    for field,value in [('calls',4),('conditioning_calls',0),('first',1-row['first']),
        ('warmup',0),('candidate_ms',float('nan')),('matches_retained_reference',False)]:
        wrong=copy.deepcopy(records);wrong[pos][field]=value
        bad('timing-'+str((pos,field)),lambda:m.transcript(wrong,steady=True))
# Deliberately unequal bytes/non-finite values/guards must fail the shared
# complete-array checker; checksums or a green transcript cannot bypass it.
for width in (1,2,4):
    count=(32+2*m.G)*width
    good=b'\xa5'*(m.G*width)+b'\x00'*(32*width)+b'\xa5'*(m.G*width)
    m.base.check_chunk(good,good,0,count,width)
    for at in (0,m.G*width,count-1):
        wrong=bytearray(good);wrong[at]^=1
        bad('full-array-'+str((width,at)),lambda:m.base.check_chunk(good,bytes(wrong),0,count,width))
    if width>1:
        wrong=bytearray(good)
        struct.pack_into('<I' if width==4 else '<H',wrong,m.G*width,
                         0x7fc00000 if width==4 else 0x7e00)
        bad('nonfinite-'+str(width),lambda:m.base.check_chunk(bytes(wrong),bytes(wrong),0,count,width))
print(json.dumps(dict(passed=True,negative_controls=len(refused),GPU_used=False,
    raw_arguments_checked=186,legacy_contract_retained=True)))
