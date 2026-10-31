# SPDX-License-Identifier: MIT
"""All native numerical reader controls plus wrong actual compact ABI refusals."""
import copy
import importlib.util
import json
import struct
from pathlib import Path


def load(name):
    s=importlib.util.spec_from_file_location(name.replace('-','_'),Path(__file__).with_name(name+'.py'))
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m


r=load('review-output-fixed');old=load('test-output-q8-address-review')
old.main();refused=0


def reject(fn,*args):
    global refused
    try:fn(*args)
    except (AssertionError,ValueError,KeyError,TypeError,IndexError,StopIteration):refused+=1
    else:raise AssertionError('Invalid compact evidence accepted')


for pair in ([0,2],[1,2],[0,1]):
    symbols=dict(parent='_Znative',candidate='_Zcandidate')
    for arm in (-1,0,1):
        count=2 if arm==-1 else 3
        bindings=[[0x100000000+i*0x10000000,0x200000000+i*0x10000000,0x300000000+i*0x10000000,2048] for i in range(count)]
        nodes=[]
        for i,b in enumerate(bindings):
            a=i if arm==-1 else arm;values=b[:3]
            words=[struct.pack('<Q',v).hex() for v in values]
            if not pair[a]:words += [struct.pack('<Q',v).hex() for v in [2048,r.base.M,r.base.K,0,0,0,0,0]]+[bytes(72).hex()]
            nodes.append(dict(id=i,name=symbols['candidate' if a else 'parent'],grid=[16,10,1],block=[256,1,1],dynamic_lds=0,argument_hex=words))
        graph=dict(output_graph=True,timing_arm=arm,bindings=bindings,nodes=nodes,edges=[[i,i+1] for i in range(count-1)])
        assert r.graph_check(graph,symbols,arm,pair)['argument_values']==sum(len(n['argument_hex']) for n in nodes)
        for i,node in enumerate(nodes):
            for slot in range(len(node['argument_hex'])):
                bad=copy.deepcopy(graph);bad['nodes'][i]['argument_hex'][slot]='00'
                reject(r.graph_check,bad,symbols,arm,pair)
            for key,value in [('name','_Zwrong'),('grid',[16,11,1]),('block',[128,1,1]),('dynamic_lds',4),('id',99)]:
                bad=copy.deepcopy(graph);bad['nodes'][i][key]=value
                reject(r.graph_check,bad,symbols,arm,pair)
            bad=copy.deepcopy(graph);bad['nodes'][i]['argument_hex'] += ['00']
            reject(r.graph_check,bad,symbols,arm,pair)
times=[dict(timing_round=i,warmup=i<2,first=i%2,calls=48,conditioning_calls=192,native_ms=144.,candidate_ms=140.) for i in range(14)]
assert r.timing_check(times)['faster_pairs']==12
bad=copy.deepcopy(times);bad[0]['conditioning_calls']=24;reject(r.timing_check,bad)
reject(r.timing_check,times[:-1])
print(json.dumps(dict(passed=True,GPU_used=False,additional_reader_refusals=refused,inherited_numerical_reader_refusals=old.refused)))
