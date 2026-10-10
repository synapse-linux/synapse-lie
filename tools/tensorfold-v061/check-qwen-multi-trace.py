# SPDX-License-Identifier: MIT
"""GPU diagnostic controls: real eager driver launches on default/owned streams, main/worker threads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as c
import importlib.util
import json
from pathlib import Path

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--library',type=Path,required=True)
a=p.parse_args()
import torch
import triton
import triton.language as tl

spec=importlib.util.spec_from_file_location('control_trace_abi',Path(__file__).with_name('attn-multi-ctypes.py'))
abi=importlib.util.module_from_spec(spec);spec.loader.exec_module(abi)
lib=c.CDLL(str(a.library))
lib.lie_test_qwen_multi_trace_begin.argtypes=[c.c_void_p]
lib.lie_test_qwen_multi_trace_begin.restype=c.c_int
lib.lie_test_qwen_multi_trace_end.argtypes=[c.c_void_p,c.POINTER(abi.Trace),c.c_void_p]
lib.lie_test_qwen_multi_trace_end.restype=c.c_int
lib.lie_test_qwen_multi_trace_size.restype=c.c_uint64
assert lib.lie_test_qwen_multi_trace_size()==c.sizeof(abi.Trace)

@triton.jit
def _lie_trace_increment(X):
    i=tl.arange(0,32)
    tl.store(X+i,tl.load(X+i)+1)

def case(thread,owned):
    stream=torch.cuda.Stream() if owned else torch.cuda.default_stream()
    with torch.cuda.stream(stream):
        x=torch.zeros(32,dtype=torch.int32,device='cuda')
        _lie_trace_increment[(1,)](x,num_warps=4)
        stream.synchronize()
        code=lib.lie_test_qwen_multi_trace_begin(stream.cuda_stream)
        assert code==0,('Trace begin',code)
        assert lib.lie_test_qwen_multi_trace_begin(stream.cuda_stream)==125
        t=abi.Trace();error=c.create_string_buffer(256)
        try:
            _lie_trace_increment[(1,)](x,num_warps=4)
            _lie_trace_increment[(1,)](x,num_warps=4)
        finally:
            code=lib.lie_test_qwen_multi_trace_end(stream.cuda_stream,c.byref(t),error)
        assert code==0,(code,error.value.decode())
        stream.synchronize()
        assert x.cpu().tolist()==[3]*32
        assert t.count==2,t.count
        nodes=[]
        for n in list(t.nodes)[:t.count]:
            name=bytes(n.name).decode()
            assert n.kind==0 and '_lie_trace_increment' in name
            assert [n.grid_x,n.grid_y,n.grid_z]==[1,1,1]
            assert [n.block_x,n.block_y,n.block_z]==[128,1,1]
            nodes.append(dict(name=name,grid=[1,1,1],block=[128,1,1]))
        return dict(thread=thread,stream='owned' if owned else 'default',stream_handle=stream.cuda_stream,
                    nodes=nodes,eager=True,executions=2,observed_launches=2,
                    cuda_graph_replay=False,stream_reassigned=False,exit_code=0)

results=[case('main',owned) for owned in (False,True)]
with ThreadPoolExecutor(max_workers=1) as worker:
    for owned in (False,True):results.append(worker.submit(case,'worker',owned).result())
print(json.dumps(dict(scope=__doc__,controls=results,exit_code=0,timings_usable=False)),flush=True)
