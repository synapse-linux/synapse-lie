# SPDX-License-Identifier: MIT
"""Complete numerical rounds with shared C17 credit and lifetime ownership."""
import concurrent.futures
import ctypes as c
import hashlib
from pathlib import Path
import select
import threading
import time

OK, BLOCK, BUSY, CLOSED, INVALID, NOMEM = range(6)
ACTIVE, COMPLETE, ERROR, CANCELLED = range(4)


class Ticket(c.Structure):
    _fields_ = [('owner',c.c_void_p),('generation',c.c_uint64)]


class Options(c.Structure):
    _fields_ = [('slots',c.c_size_t),('chunk_bytes',c.c_size_t),('memory_budget_bytes',c.c_size_t)]


class RoundOptions(c.Structure):
    _fields_ = [('flow',c.c_void_p),('quantum',c.c_uint32),('vocabulary',c.c_uint32),('memory_budget_bytes',c.c_size_t)]


class Event(c.Structure):
    _fields_ = [('end',c.c_int),('error',c.c_int),('ticket',Ticket),('data',c.c_void_p),
                ('bytes',c.c_size_t),('tokens',c.c_uint64),('offset',c.c_uint64)]


class State(c.Structure):
    _fields_ = [('demand',c.c_uint64),('published',c.c_uint64),('queued',c.c_size_t),
                ('in_flight',c.c_size_t),('borrowed',c.c_size_t),('storage',c.c_size_t),
                ('chunk_bytes',c.c_size_t),('dispatch_started',c.c_size_t),('end',c.c_int),
                ('terminal_observed',c.c_int),('device_in_flight',c.c_size_t)]


class Info(c.Structure):
    _fields_ = [('dispatched_steps',c.c_uint64),('empty_steps',c.c_uint64),('confirmed_tokens',c.c_uint64),
                ('published_tokens',c.c_uint64),('staged_tokens',c.c_uint32),('in_flight',c.c_uint32),
                ('finishing',c.c_uint32),('storage_bytes',c.c_size_t)]


class Binding:
    def __init__(self, library):
        path=Path(library)
        if not path.is_absolute():raise ValueError('Reactive core library must be absolute')
        path=path.resolve(strict=True)
        self.identity={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        self.lib=c.CDLL(str(path))
        pointer=c.c_void_p;u32=c.c_uint32;i32=c.c_int32
        signatures={
            'lie_flow_create':[c.POINTER(Options),c.POINTER(pointer)],
            'lie_flow_destroy':[c.POINTER(pointer)],'lie_flow_request':[pointer,c.c_uint64],
            'lie_flow_cancel':[pointer],'lie_flow_fail':[pointer,c.c_int],
            'lie_flow_next':[pointer,c.POINTER(Event)],'lie_flow_release':[pointer,Ticket],
            'lie_flow_snapshot':[pointer,c.POINTER(State)],'lie_flow_fd':[pointer,c.c_int],
            'lie_flow_drain':[pointer,c.c_int],'lie_round_storage':[],
            'lie_round_create':[c.POINTER(RoundOptions),c.POINTER(pointer)],
            'lie_round_begin':[pointer],'lie_round_emit':[pointer,c.POINTER(i32),u32],
            'lie_round_complete':[pointer,c.c_int],'lie_round_pump':[pointer],
            'lie_round_fail':[pointer,c.c_int],'lie_round_snapshot':[pointer,c.POINTER(Info)],
            'lie_round_destroy':[c.POINTER(pointer)]}
        for name,args in signatures.items():
            function=getattr(self.lib,name);function.argtypes=args
            function.restype=c.c_size_t if name=='lie_round_storage' else c.c_int

    @staticmethod
    def check(status, allowed=(OK,)):
        if status not in allowed:raise RuntimeError('Reactive C core operation failed: '+str(status))
        return status


class Job:
    def __init__(self, binding, quantum, vocabulary, credit):
        self.binding=binding;self.lib=binding.lib;self.quantum=quantum;self.vocabulary=vocabulary
        self.flow=c.c_void_p();self.round=c.c_void_p();self.terminal=None
        binding.check(self.lib.lie_flow_create(c.byref(Options(8,quantum*4,262144)),c.byref(self.flow)))
        if credit:self.request(credit)
        self.start=0;self.tokens=[];self.notices=[];self.stats=None;self.pregrant_dispatches=None

    def bind(self):
        if not self.round:
            self.binding.check(self.lib.lie_round_create(c.byref(RoundOptions(self.flow,self.quantum,self.vocabulary,
                                      self.lib.lie_round_storage())),c.byref(self.round)))

    def info(self):
        value=Info()
        if self.round:self.binding.check(self.lib.lie_round_snapshot(self.round,c.byref(value)))
        return {name:getattr(value,name) for name,_ in Info._fields_}

    def state(self):
        value=State();self.binding.check(self.lib.lie_flow_snapshot(self.flow,c.byref(value)));return value

    def request(self, credit):
        return self.binding.check(self.lib.lie_flow_request(self.flow,credit),(OK,CLOSED))

    def fd(self, output):
        return self.lib.lie_flow_fd(self.flow,int(output))

    def drain(self, output):
        self.binding.check(self.lib.lie_flow_drain(self.flow,int(output)))

    def wait(self, operation):
        while True:
            self.drain(False)
            status=operation(self.round)
            if status in (OK,CLOSED):return status
            self.binding.check(status,(BLOCK,))
            select.select([self.fd(False)],[],[])

    def emit(self, ids):
        values=[int(token) for token in ids]
        if len(values)>self.quantum or any(i<0 or i>=self.vocabulary for i in values):
            raise RuntimeError('Invalid confirmed numerical output')
        array=(c.c_int32*len(values))(*values)
        status=self.lib.lie_round_emit(self.round,array,len(values))
        self.binding.check(status,(OK,CLOSED));return status==CLOSED

    def consume(self):
        self.drain(True)
        while True:
            event=Event();status=self.lib.lie_flow_next(self.flow,c.byref(event))
            if status in (BLOCK,CLOSED):return
            self.binding.check(status)
            if event.end!=ACTIVE:
                self.terminal=event.end
                if event.end!=COMPLETE:raise RuntimeError('Reactive numerical request terminated: '+str(event.end))
                return
            try:
                if event.tokens>self.quantum or event.bytes!=event.tokens*4 or event.offset!=len(self.tokens):
                    raise RuntimeError('Invalid C output frame geometry')
                ids=list(c.cast(event.data,c.POINTER(c.c_int32))[:event.tokens])
                now=time.monotonic_ns()-self.start
                self.tokens.extend(ids);self.notices.extend([now]*len(ids))
            finally:
                self.binding.check(self.lib.lie_flow_release(self.flow,event.ticket))
            self.request(event.tokens)

    def cancel(self):
        self.binding.check(self.lib.lie_flow_cancel(self.flow),(OK,CLOSED))

    def close(self):
        # Every source request/future and numerical callback is quiescent first.
        if self.round:self.binding.check(self.lib.lie_round_destroy(c.byref(self.round)))
        self.binding.check(self.lib.lie_flow_destroy(c.byref(self.flow)))


class Decoder:
    """Preserve complete upstream numerical/memory methods; gate their dispatch.

    This initial adapter gates the whole batch. Independent ready-row selection
    is a separate port; a blocked row can currently delay its batch peers.
    """
    def __init__(self, original, owner):self.original=original;self.owner=owner
    def __getattr__(self,name):return getattr(self.original,name)

    def admit(self, stream):
        job=self.owner.jobs[id(stream)];job.bind()
        if job.wait(job.lib.lie_round_begin)==CLOSED:raise RuntimeError('Reactive request cancelled before admission')
        try:
            self.original.admit(stream)
        except BaseException:
            job.binding.check(job.lib.lie_round_complete(job.round,0),(OK,BLOCK,CLOSED))
            raise
        job.binding.check(job.lib.lie_round_complete(job.round,0),(OK,BLOCK,CLOSED))

    def round(self):
        original=self.original
        active=[s for s in [*original.streams.values(),*original.filling] if not s.done]
        begun=[];cancelled=[]
        try:
            for stream in active:
                job=self.owner.jobs[id(stream)]
                if job.wait(job.lib.lie_round_begin)==CLOSED:
                    stream.done=True;stream.finished=time.perf_counter();cancelled.append(stream)
                    if stream in original.filling:
                        original.filling.remove(stream);original.fills.pop(stream.sid,None)
                else:begun.append((stream,job))
            done=original.round()
            for stream,job in begun:
                if stream.done:job.stats=stream.stats() # Metadata before terminal visibility.
                if stream.done and stream.error is not None:
                    job.binding.check(job.lib.lie_round_fail(job.round,1),(OK,CLOSED))
                    continue
                status=job.lib.lie_round_complete(job.round,int(stream.done))
                job.binding.check(status,(OK,BLOCK,CLOSED))
                if stream.done and status==BLOCK:job.wait(job.lib.lie_round_pump)
            return done+cancelled
        except BaseException:
            for _,job in begun:
                info=job.info()
                if info['in_flight'] or info['staged_tokens']:
                    job.binding.check(job.lib.lie_round_fail(job.round,1),(OK,CLOSED))
            raise

    def finish(self, streams):
        self.original.finish(streams)
        for stream in streams:
            self.owner.jobs.pop(id(stream),None)

    def drop(self):
        streams=self.original.drop()
        for stream in streams:self.owner.jobs.pop(id(stream),None)
        return streams


class Reactive:
    def __init__(self, engine, library, credit=8, hold_ms=0):
        if not engine.scheduler or not 0<=credit<=64 or not 0<=hold_ms<=60000 or (not credit and not hold_ms):
            raise ValueError('Invalid complete-path reactive profile')
        self.engine=engine;self.binding=Binding(library);self.credit=credit;self.hold_ms=hold_ms
        self.jobs={};self.local=threading.local();self.emit_jobs={}
        scheduler=engine.scheduler;put=scheduler.waiting.put
        def register(item,block=True,timeout=None):
            stream=item[0];job=getattr(self.local,'job',None) or self.emit_jobs.get(id(stream.emit))
            if job is None:raise RuntimeError('Unmanaged request on reactive numerical scheduler')
            self.jobs[id(stream)]=job
            def emit(ids):return job.emit(ids)
            stream.emit=emit;self.emit_jobs[id(emit)]=job
            put(item,block,timeout)
        scheduler.waiting.put=register
        scheduler.decoder=Decoder(scheduler.decoder,self)

    def run(self,prompt,count,concurrency,sampling,draft):
        start=time.monotonic_ns();quantum=self.engine.depth+2
        jobs=[Job(self.binding,quantum,self.engine.w.cfg.vocab,self.credit) for _ in range(concurrency)]
        barrier=threading.Barrier(concurrency)
        def request(index):
            job=jobs[index];self.local.job=job;barrier.wait();job.start=time.monotonic_ns()
            try:
                stats=self.engine.generate(list(prompt),count,sampling,lambda _:False,draft=bool(draft))
                return stats,time.monotonic_ns()-job.start
            except BaseException:
                job.cancel();raise
            finally:self.local.job=None
        futures=[]
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            try:
                futures=[pool.submit(request,i) for i in range(concurrency)]
                deadline=time.monotonic()+self.hold_ms/1000 if self.hold_ms else None
                while any(job.terminal is None for job in jobs):
                    for future in futures:
                        if future.done() and future.exception() is not None:raise future.exception()
                    if deadline is not None and time.monotonic()>=deadline:
                        for job in jobs:
                            job.pregrant_dispatches=job.info()['dispatched_steps']
                            if not self.credit:job.request(8)
                        deadline=None
                    for job in jobs:
                        if job.terminal is None:job.consume()
                    if any(job.terminal is None for job in jobs):
                        timeout=max(0,deadline-time.monotonic()) if deadline is not None else None
                        select.select([job.fd(True) for job in jobs if job.terminal is None],[],[],timeout)
                results=[future.result() for future in futures]
                rows=[]
                for index,(job,(stats,elapsed)) in enumerate(zip(jobs,results)):
                    if not job.tokens or len(job.tokens)>count:raise RuntimeError('Invalid completed C output sequence')
                    inter=job.notices[-1]-job.notices[0]
                    rows.append({'request':index,'prompt_tokens':len(prompt),'outputs':len(job.tokens),'ids':job.tokens,
                                 'token_ns':job.notices,'wall_ns':elapsed,'prefill_to_sample_ns':job.notices[0],
                                 'prefill_to_sample_tps':len(prompt)*1e9/job.notices[0],'inter_output_ns':inter,
                                 'inter_output_tps':(len(job.tokens)-1)*1e9/inter if inter else None,
                                 'upstream_stats':stats,'reactive_core':dict(job.info(),quantum=quantum,
                                      initial_credit=self.credit,hold_ms=self.hold_ms,pregrant_dispatches=job.pregrant_dispatches)})
            except BaseException:
                for job in jobs:job.cancel()
                for future in futures:
                    try:future.result()
                    except BaseException:pass
                raise
            finally:
                for job in jobs:
                    # A cancelled or refused admission never enters the
                    # decoder's live/drop lists. Its future has replied before
                    # this cleanup, so these remaining registrations are also
                    # quiescent and must retire before their C flow is freed.
                    for key,value in list(self.jobs.items()):
                        if value is job:self.jobs.pop(key)
                    for key,value in list(self.emit_jobs.items()):
                        if value is job:self.emit_jobs.pop(key)
                    job.close()
        return rows,time.monotonic_ns()-start
