# SPDX-License-Identifier: MIT
"""Compare C resource decisions with unchanged original MultiDecoder methods; HOST metadata only."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import time

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--binary',type=Path,required=True)
parser.add_argument('--source-root',type=Path,required=True)
args=parser.parse_args()
upstream=args.source_root/'third_party/tensorfold-v061-path'
names=('src/tensorfold/families/qwen4_exp/cuda/multi.py','src/tensorfold/cuda/memory_gate.py')
manifest=json.loads((upstream/'manifest.json').read_text())
assert manifest['source_pin']=='17c73e189f5e6a5304cda7ea37f086f9c49b4788'
hashes={n:hashlib.sha256((upstream/n).read_bytes()).hexdigest() for n in names}
assert all(manifest['files'][n]==h for n,h in hashes.items())
spec=importlib.util.spec_from_file_location('original_cache_policy_gate',upstream/names[1])
memory=importlib.util.module_from_spec(spec)
spec.loader.exec_module(memory)
tree=ast.parse((upstream/names[0]).read_text())
original_class=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MultiDecoder')
methods=('_busy','_drop_kept','_grow','_shrink','_evict_kept','_make_room','finish','admit')
nodes=[n for n in original_class.body if isinstance(n,ast.FunctionDef) and n.name in methods]
assert len(nodes)==len(methods)
method_hashes={n.name:hashlib.sha256(ast.get_source_segment((upstream/names[0]).read_text(),n).encode()).hexdigest() for n in nodes}
extracted=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),
    ast.ClassDef(name='OriginalMultiDecoder',bases=[],keywords=[],body=nodes,decorator_list=[])],type_ignores=[])
ast.fix_missing_locations(extracted)


class CallbackFault(RuntimeError):
    pass


class ClipStop(RuntimeError):
    """Stop unchanged admit after its count decision, before slot/model work."""


def stop_slot(*args):
    raise ClipStop()


class State:
    """Explicit linear byte geometry; no Torch, tensors or CPU model evaluation."""
    def __init__(self,index,limit):
        self.index=index;self.capacity=min(256,limit);self.limit=limit
        self.pos=self.mtp_len=self.version=0
        self.accounted=self.cache_bytes(self.capacity)
        self.meta=SimpleNamespace(phase=0,drafts=[],done=False,waiting=False,sid=0)

    def cache_bytes(self,rows=None):
        return self.accounted if rows is None else rows*(12+4*self.index)+64

    def layer_bytes(self,rows):
        return rows*(3+self.index)+16

    def reset(self,w):
        events.append([2,self.index,0])
        if faults[1]:
            raise CallbackFault()
        self.pos=self.mtp_len=0

    def resize(self,rows):
        events.append([3,self.index,rows])
        if faults[0]==1:
            raise CallbackFault()
        before=self.accounted
        self.capacity=rows;self.accounted=self.cache_bytes(rows);self.version+=1
        if faults[0]==2:
            raise CallbackFault()
        return self.accounted-before


class FreeSlots(list):
    def append(self,st):
        st.meta.phase=0
        super().append(st)

    def pop(self):
        st=super().pop()
        st.meta=SimpleNamespace(phase=1,drafts=[],done=False,waiting=False,sid=0)
        return st


class Streams(dict):
    def pop(self,sid,default=None):
        s=super().pop(sid,default)
        if operation=='room' and s is not None:
            s.phase=4
            events.append([5,s.st.index,sid])
        return s


def live():
    events.append([1,0,available])
    if faults[3]:
        raise CallbackFault()
    return available


def empty():
    events.append([6,0,0])
    if faults[2]:
        raise CallbackFault()


namespace={'State':State,'Stream':object,'FIRST':256,'STEP':8192,
    'MemoryGate':memory.MemoryGate,'NoRoom':memory.NoRoom,'time':time,
    'torch':SimpleNamespace(no_grad=lambda:lambda f:f,cuda=SimpleNamespace(is_available=lambda:cuda,empty_cache=empty))}
exec(compile(extracted,str(upstream/names[0]),'exec'),namespace)
Original=namespace['OriginalMultiDecoder']
unchanged_drop=Original._drop_kept


def observed_drop(self,st):
    events.append([4,st.index,0])
    return unchanged_drop(self,st)


Original._drop_kept=observed_drop
process=subprocess.run([str(args.binary.resolve()),'--trace'],capture_output=True,text=True)
if process.returncode:
    print(process.stdout,end='');print(process.stderr,end='')
    raise SystemExit(process.returncode)
records=json.loads(process.stdout)
current=-1;cases=set();events=[];faults=[0,0,0,0];available=2**64-1;cuda=True
operation_counts={};end_orders=[];expected_count=0
for record in records:
    operation=record['operation'];operation_counts[operation]=operation_counts.get(operation,0)+1
    status=value=0;terminated=[]
    if operation=='init':
        assert record['case']==current+1
        current=record['case'];cases.add(current);faults=[0,0,0,0];available=2**64-1;cuda=bool(record['cuda'])
        states=[State(i,record['limit']) for i in range(5)]
        engine=object.__new__(Original);engine.w=object();engine.depth=6;engine.capacity=record['limit']
        engine.free=FreeSlots(states);engine.kept=[];engine.streams=Streams();engine.filling=[];engine.held={}
        engine.memory_gate=memory.MemoryGate(record['room'],record['reserve'],live if record['querying'] else None)
    else:
        assert record['case']==current
        st=states[record['index']] if 'index' in record else None
        try:
            if operation=='slot':
                engine.streams.pop(st.meta.sid,None)
                engine.filling=[s for s in engine.filling if s.st is not st]
                if record['phase']==0:
                    if st not in engine.free:engine.free.append(st)
                elif st in engine.free:
                    engine.free.remove(st)
                st.meta=SimpleNamespace(phase=record['phase'],sid=record['sid'],drafts=[0]*record['drafts'],
                    done=bool(record['done']),waiting=False,st=st,out=[],error=None)
                if st.meta.phase==3:engine.streams[st.meta.sid]=st.meta;engine.held[st.meta.sid]=[]
                if st.meta.phase==2:engine.filling.append(st.meta)
            elif operation=='kept':
                engine.kept=[([],states[i],{},None) for i in record['indices']]
            elif operation=='position':
                st.pos=record['position'];st.mtp_len=record['mtp']
            elif operation=='available':
                available=record['available']
            elif operation=='fault':
                faults=record['faults']
            elif operation=='grow':
                value=399
                value=int(engine._grow(st,record['needed'],alone=bool(record['alone']),
                    protect=None if record['protect']==2**32-1 else states[record['protect']]))
            elif operation=='shrink':
                engine._shrink(st,force=bool(record['force']))
            elif operation=='finish':
                if st.meta.phase!=0:st.meta.phase=4
                # Reserved fixtures have no stream, but original finish still
                # drops its SID and returns the state if it is not kept/free.
                s=st.meta
                if not hasattr(s,'st'):s=SimpleNamespace(sid=s.sid,st=st)
                engine.finish([s])
            elif operation=='acquire':
                value=engine.free.pop().index if engine.free else 399
                if value==399:status=7
            elif operation=='room':
                value=399
                stopped=engine._make_room()
                terminated=[s.st.index for s in stopped];value=len(stopped)
                for s in stopped:assert s.error is not None
                end_orders.extend(terminated)
            elif operation=='clip':
                value=399
                clipping=object.__new__(Original);clipping.capacity=record['capacity'];clipping.depth=record['depth']
                clipping.streams={};clipping._slot_for=stop_slot
                stream=SimpleNamespace(prompt=range(record['prompt']),count=record['requested'],draft=False)
                try:
                    clipping.admit(stream)
                except ClipStop:
                    value=stream.count
                except ValueError:
                    status=1
                else:
                    raise AssertionError('Unchanged admit must stop before allocating a slot')
            else:
                raise AssertionError(record)
        except CallbackFault:
            status=5
    gate=engine.memory_gate
    expected={'status':status,'value':value,'held':gate.held,'waits':int(gate.waits),'ends':gate.ends,
        'free':len(engine.free),'kept':len(engine.kept),'events':events,'terminated':terminated,
        'states':[[s.capacity,s.limit,s.pos,s.mtp_len,s.accounted,s.version,s.meta.phase,
            len(s.meta.drafts),int(s.meta.done),int(s.meta.waiting),s.meta.sid] for s in states]}
    actual={k:record[k] for k in expected}
    assert actual==expected,dict(case=current,operation=operation,record_number=expected_count,actual=actual,expected=expected)
    expected_count+=1;events=[]
assert cases==set(range(17)) and operation_counts['room']==6
assert end_orders==[1,2,1,2,2] and engine.memory_gate.held==95232
assert all(hashlib.sha256((upstream/n).read_bytes()).hexdigest()==h for n,h in hashes.items())
print(json.dumps(dict(exit_code=0,original_source_sha256=hashes,original_method_sha256=method_hashes,
    original_methods_compiled_with_body_and_decorators_unchanged=True,
    original_gate_module_loaded_unchanged=True,resource_records_compared=expected_count,cases=len(cases),
    operation_counts=operation_counts,termination_order=end_orders,
    fixture_scope='Explicit linear cache byte geometry and fault callbacks, not real State buffers or model tensors',
    gpu_forward=False,cpu_model_forward=False,global_cuda_allocator_or_slot_integration_accepted=False,
    whole_algorithm_accepted=False,matched_performance=False)))
