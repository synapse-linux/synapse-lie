# SPDX-License-Identifier: MIT
"""Shared C flow + original upstream scheduler, using integer-only fixtures."""
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace

root=Path(sys.argv.pop(1));library=sys.argv.pop(1)
upstream=Path(sys.argv.pop(1)) if len(sys.argv)>1 else root
sys.path.insert(0,str(root/'adapters/tensorfold'))
sys.path.insert(0,str(upstream/'third_party/tensorfold-v061-path/src'))
from lie_tensorfold_reactive import Reactive
from tensorfold.cuda.scheduler import Scheduler


class IntegerDecoder:
    """No numerical model, GPU, weights, tokenizer or CPU model forward."""
    def __init__(self, failure=False):
        self.streams={};self.filling=[];self.fills={};self.arrived=lambda:False
        self.next_id=0;self.failure=failure;self.calls=0
    def live(self):return len(self.streams)+len(self.filling)
    def admit(self,s):
        if self.failure=='admit':raise RuntimeError('Integer fixture admission failed')
        s.sid=self.next_id;self.next_id+=1;s.started=time.perf_counter();self.filling.append(s)
    def round(self):
        self.calls+=1
        if self.failure is True:raise RuntimeError('Integer fixture round failed')
        for s in self.filling:
            self.streams[s.sid]=s
            if self.failure=='stream':
                s.error=RuntimeError('Integer fixture stream failed');s.done=True;s.finished=time.perf_counter()
            else:s.take([100])
        self.filling=[]
        for s in list(self.streams.values()):
            if not s.done:
                n=min(7,s.count-len(s.out));s.take(list(range(100+len(s.out),100+len(s.out)+n)))
        return [s for s in self.streams.values() if s.done]
    def finish(self,done):
        for s in done:self.streams.pop(s.sid,None)
    def drop(self):
        values=[*self.streams.values(),*self.filling];self.streams={};self.filling=[];self.fills={};return values


class Engine:
    def __init__(self,failure=False):
        self.multi=IntegerDecoder(failure);self.depth=6
        self.w=SimpleNamespace(cfg=SimpleNamespace(vocab=1000))
        self.scheduler=Scheduler(self.multi,max_streams=5)
    def generate(self,prompt,count,sampling,emit,draft=True):
        return self.scheduler.submit(prompt,count,sampling,draft,emit)
    def close(self):self.scheduler.close()


class Tests(unittest.TestCase):
    def run_case(self,clients,credit,hold=0):
        engine=Engine()
        try:
            reactive=Reactive(engine,library,credit,hold)
            rows,_=reactive.run([1,2],32,clients,None,True)
            for row in rows:
                self.assertEqual(row['ids'],list(range(100,132)))
                self.assertEqual(row['reactive_core']['confirmed_tokens'],32)
                self.assertEqual(row['reactive_core']['published_tokens'],32)
                self.assertEqual(row['reactive_core']['staged_tokens'],0)
                self.assertEqual(row['reactive_core']['in_flight'],0)
                self.assertGreater(row['token_ns'][0],0)
                if not credit:self.assertEqual(row['reactive_core']['pregrant_dispatches'],0)
            self.assertEqual(reactive.jobs,{})
            self.assertEqual(reactive.emit_jobs,{})
        finally:engine.close()

    def test_complete_windows(self):self.run_case(1,8)
    def test_partial_credits(self):self.run_case(1,1)
    def test_concurrent_rows(self):self.run_case(4,8)
    def test_no_dispatch_before_demand(self):self.run_case(1,0,30)
    def test_zero_demand_concurrent(self):self.run_case(4,0,30)
    def test_error_retirement(self):
        engine=Engine(True)
        try:
            reactive=Reactive(engine,library)
            with self.assertRaises(RuntimeError):reactive.run([1,2],32,2,None,True)
            self.assertEqual(reactive.jobs,{})
            self.assertEqual(reactive.emit_jobs,{})
        finally:engine.close()

    def test_stream_error_is_not_completion(self):
        engine=Engine('stream')
        try:
            reactive=Reactive(engine,library)
            with self.assertRaisesRegex(RuntimeError,'terminated: 2|stream failed'):
                reactive.run([1,2],32,2,None,True)
            self.assertEqual(reactive.jobs,{})
            self.assertEqual(reactive.emit_jobs,{})
        finally:engine.close()

    def test_refused_admission_retirement(self):
        engine=Engine('admit')
        try:
            reactive=Reactive(engine,library)
            with self.assertRaisesRegex(RuntimeError,'admission failed'):
                reactive.run([1,2],32,2,None,True)
            self.assertEqual(reactive.jobs,{})
            self.assertEqual(reactive.emit_jobs,{})
        finally:engine.close()


if __name__=='__main__':unittest.main()
