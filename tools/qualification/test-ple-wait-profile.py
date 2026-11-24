# SPDX-License-Identifier: MIT
"""Synthetic CPU controls for the saved-trace correlation reader; no GPU work."""
import copy
import importlib.util
import json
from pathlib import Path

path = Path(__file__).with_name('review-ple-wait-profile.py')
spec = importlib.util.spec_from_file_location('ple_profile_gate', path)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
w = dict(id=1, rows=2048, elements=256, submitted_ns=1, ready_ns=20,
         begin_ns=100, end_ns=200, cpu_begin_ns=40, cpu_end_ns=80)
u = dict(begin_ns=210, end_ns=240, bytes=1024, dst=1024, src=2048, stream=4096)
marker = dict(Function='LIE_PLE_UPLOAD:1', Thread_Id='12', Start_Timestamp=200, End_Timestamp=250)
hip_csv = dict(Function='hipMemcpyAsync', Thread_Id='12', Correlation_Id='7', Start_Timestamp=215, End_Timestamp=235)
hip = dict(thread_id=12, start_timestamp=215, end_timestamp=235,
           correlation_id=dict(internal=7), retval=dict(uint64_t_retval=0),
           args=[dict(name=k, value=str(v)) for k, v in dict(dst=1024,src=2048,stream=4096,sizeBytes=1024).items()])
c = dict(Kind='MEMORY_COPY', Direction='MEMORY_COPY_HOST_TO_DEVICE', Stream_Id='18',
         Correlation_Id='9', Start_Timestamp=400, End_Timestamp=450)
cj = dict(correlation_id=dict(internal=9), start_timestamp=400, end_timestamp=450,
          bytes=1024, stream_id=dict(handle=18))
previous = dict(Queue_Id='3', Stream_Id='18', Kernel_Name='void test::HcCombineVec4Kernel<float>()', Start_Timestamp=300, End_Timestamp=390)
narrow = dict(Queue_Id='3', Stream_Id='18', Kernel_Name='void test::NarrowKernel<__half>()', Start_Timestamp=460, End_Timestamp=470)
args = [w,u,marker,hip_csv,hip,c,cj,previous,narrow]
result = m.check_event(*args)
assert result['gap_ns']==70 and result['copy_in_gap_ns']==50 and result['gap_outside_copy_ns']==20
assert result['owner_wait_in_gap_ns']==result['H2D_enqueue_in_gap_ns']==result['signed_gap_closure_ns']==0
assert m.ancestry(cj,7,{7:hip},{9:dict(thread_id=12,correlation_id=dict(ancestor=7))})==[9]
rejected=[]
def reject(name,call):
    try: call()
    except (AssertionError,KeyError,ValueError): rejected.append(name)
    else: raise AssertionError('Accepted '+name)
for name,index,key,value in [
    ('marker identity',2,'Function','LIE_PLE_UPLOAD:2'),
    ('API thread',3,'Thread_Id','13'),('API function',3,'Function','other'),
    ('HIP correlation',3,'Correlation_Id','8'),('API outside wrapper',3,'End_Timestamp',260),
    ('copy direction',5,'Direction','MEMORY_COPY_DEVICE_TO_HOST'),
    ('HSA CSV correlation',5,'Correlation_Id','10'),('copy timestamp',5,'End_Timestamp',451),
    ('copy bytes',6,'bytes',1028),('other GPU queue',8,'Queue_Id','4'),
    ('other GPU stream',8,'Stream_Id','19'),('wrong predecessor',7,'Kernel_Name','other'),
    ('wrong consumer',8,'Kernel_Name','other'),('copy after consumer',8,'Start_Timestamp',420),
    ('overlapping predecessor',7,'End_Timestamp',465),('read ready after return',0,'ready_ns',201)]:
    x=copy.deepcopy(args); x[index][key]=value
    reject(name,lambda x=x:m.check_event(*x))
for name,key,value in [('dst', 'dst', 1028),('src','src',2052),('stream','stream',4100),('byte count','sizeBytes',1028)]:
    x=copy.deepcopy(args)
    next(a for a in x[4]['args'] if a['name']==key)['value']=str(value)
    reject('wrong HIP '+name,lambda x=x:m.check_event(*x))
x=copy.deepcopy(args);x[4]['retval']['uint64_t_retval']=1
reject('failed HIP return',lambda:m.check_event(*x))
reject('missing HSA ancestor',lambda:m.ancestry(cj,7,{7:hip},{}))
reject('cyclic HSA ancestry',lambda:m.ancestry(cj,7,{7:hip},{9:dict(thread_id=12,correlation_id=dict(ancestor=9))}))
reject('unrelated HSA ancestry',lambda:m.ancestry(cj,7,{7:hip},{9:dict(thread_id=12,correlation_id=dict(ancestor=99))}))
reject('wrong HSA thread',lambda:m.ancestry(cj,7,{7:hip},{9:dict(thread_id=13,correlation_id=dict(ancestor=7))}))
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=rejected,
    interval_partition_exact=True,ancestry_gate=True,fixture='synthetic, not hardware qualification')))
