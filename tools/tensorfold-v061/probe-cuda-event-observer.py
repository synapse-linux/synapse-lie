# SPDX-License-Identifier: MIT
"""Diagnose sanitizer synchronization of CUDA callbacks/copies; no model math."""
import argparse
import ctypes as c
import json
from pathlib import Path
import threading
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--library',required=True,type=Path)
p.add_argument('--control',required=True,choices=('ordinary','initcheck'))
p.add_argument('--output',required=True,type=Path)
a=p.parse_args();a.output.mkdir(exist_ok=False)
lib=c.CDLL(str(a.library))
signatures={
    'cudaStreamCreateWithFlags':[c.POINTER(c.c_void_p),c.c_uint],
    'cudaEventCreateWithFlags':[c.POINTER(c.c_void_p),c.c_uint],
    'cudaMalloc':[c.POINTER(c.c_void_p),c.c_size_t],
    'cudaMallocHost':[c.POINTER(c.c_void_p),c.c_size_t],
    'cudaMemsetAsync':[c.c_void_p,c.c_int,c.c_size_t,c.c_void_p],
    'cudaMemcpyAsync':[c.c_void_p,c.c_void_p,c.c_size_t,c.c_int,c.c_void_p],
    'cudaStreamSynchronize':[c.c_void_p], 'cudaEventRecord':[c.c_void_p,c.c_void_p],
    'cudaEventQuery':[c.c_void_p], 'cudaEventDestroy':[c.c_void_p],
    'cudaFree':[c.c_void_p], 'cudaFreeHost':[c.c_void_p], 'cudaStreamDestroy':[c.c_void_p],
}
for name,types in signatures.items():
    fn=getattr(lib,name);fn.argtypes=types;fn.restype=c.c_int
callback_type=c.CFUNCTYPE(None,c.c_void_p)
lib.cudaLaunchHostFunc.argtypes=[c.c_void_p,callback_type,c.c_void_p];lib.cudaLaunchHostFunc.restype=c.c_int
record={'scope':__doc__,'started_ns':time.time_ns(),'control':a.control,'exit_code':125,
        'errors':[],'calls':[],'gpu_model_forward':False,'performance_accepted':False,
        'production_callbacks_changed':False,'diagnostic_timer_thread':True}
stream,event,device,host=(c.c_void_p() for _ in range(4))
release=threading.Event();entered=threading.Event();expired=threading.Event();timer=None
def call(name,*args,allowed=(0,)):
    before=release.is_set();start=time.monotonic_ns();code=getattr(lib,name)(*args)
    record['calls'].append({'name':name,'exit_code':code,'elapsed_ns':time.monotonic_ns()-start,
                            'release_before':before,'release_after':release.is_set()})
    if code not in allowed:raise RuntimeError(name+' returned '+str(code))
    return code
def gate(_):
    entered.set()
    if not release.wait(5):expired.set()
callback=callback_type(gate)
try:
    call('cudaStreamCreateWithFlags',c.byref(stream),1)
    call('cudaEventCreateWithFlags',c.byref(event),2)
    call('cudaMalloc',c.byref(device),4);call('cudaMallocHost',c.byref(host),4)
    call('cudaMemsetAsync',device,0,4,stream);call('cudaStreamSynchronize',stream)
    timer=threading.Timer(.6,release.set);timer.start()
    call('cudaLaunchHostFunc',stream,callback,None)
    call('cudaMemcpyAsync',host,device,4,2,stream)
    call('cudaEventRecord',event,stream)
    code=call('cudaEventQuery',event,allowed=(0,600)) # actual cudaErrorNotReady
    record['actual_not_ready']=code==600
    stages=[x for x in record['calls'] if x['name'] in ('cudaLaunchHostFunc','cudaMemcpyAsync','cudaEventRecord')]
    record['synchronized_api']=[x['name'] for x in stages if not x['release_before'] and x['release_after'] and x['elapsed_ns']>=400_000_000]
    release.set();call('cudaStreamSynchronize',stream)
    if expired.is_set() or not entered.is_set() or c.cast(host,c.POINTER(c.c_uint32))[0]:
        raise RuntimeError('Callback/copy observation failed')
    if a.control=='ordinary' and (not record['actual_not_ready'] or record['synchronized_api']):
        raise RuntimeError('Ordinary pinned copy did not preserve asynchronous observation')
    if a.control=='initcheck' and (record['actual_not_ready'] or not record['synchronized_api']):
        raise RuntimeError('Expected initcheck API synchronization was not reproduced')
    record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    release.set()
    if timer is not None:timer.cancel();timer.join()
    try:
        if stream:call('cudaStreamSynchronize',stream)
        if host:call('cudaFreeHost',host)
        if device:call('cudaFree',device)
        if event:call('cudaEventDestroy',event)
        if stream:call('cudaStreamDestroy',stream)
    except BaseException as error:
        record['exit_code']=125;record['errors'].append({'phase':'retirement','type':type(error).__name__,'message':str(error)})
    record['ended_ns']=time.time_ns();(a.output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
