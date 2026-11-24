# SPDX-License-Identifier: MIT
"""CPU parser/refusal controls, not a fabricated GPU qualification."""
import copy,importlib.util,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
p=Path(__file__).with_name('review-hc-deferred-surface.py')
s=importlib.util.spec_from_file_location('hds_reader',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Reader(unittest.TestCase):
    def graph(self,arm=0,g=0,i=0):
        sizes=[6553600,1310720,83886080,32768,40960,20971520,10485760]
        spans=[];at=65536+((i+1)*2**32 if g else 0)
        for n in sizes:spans.append(at);at+=(n+4095)&~4095
        if arm:
            spans[5]+=2**31;spans[6]+=2**31
        p=spans
        args=[p[0],p[1],p[5]]+([p[2],p[6],p[3],p[4]] if arm else [2048,10240,320,p[2],p[6],0,p[3],p[4]])
        return dict(graph=g,node=i,arm=arm,symbol='fabricated_CPU_only',grid=[16,40,1],block=[512,1,1],dynamic_lds=0,spans=p,arguments=args)
    def timings(self):
        return [dict(timing_round=i,mode=1,first=i%2,warmup=i<2,calls=96,conditioning_calls=24,
            parent_ms=100.+i,candidate_ms=99.+i,complete_arrays_equal=True) for i in range(8)]
    def test_full_ABI(self):
        for arm,g,i in [(0,0,0),(1,0,1),(0,1,2),(1,2,2)]:
            r=self.graph(arm,g,i);self.assertEqual(m.graph_record(r),(g,i,arm))
            for a in range(len(r['arguments'])):
                bad=copy.deepcopy(r);bad['arguments'][a]^=1
                with self.assertRaises(ValueError):m.graph_record(bad)
    def test_addresses_and_geometry(self):
        for arm,g,i in [(0,0,0),(1,0,1)]:
            r=self.graph(arm,g,i)
            for k,value in [('grid',[16,40,True]),('block',[256,1,1]),('dynamic_lds',False),
                ('dynamic_lds',16),('arm',1-arm),('graph',3),('node',8)]:
                bad=copy.deepcopy(r);bad[k]=value
                with self.assertRaises(ValueError):m.graph_record(bad)
            for a in range(7):
                for v in [0,3,2**64,True,r['spans'][(a+1)%7]]:
                    bad=copy.deepcopy(r);bad['spans'][a]=v
                    with self.assertRaises(ValueError):m.graph_record(bad)
    def test_timing_inventory(self):
        t=self.timings();self.assertEqual(m.timing_stats(t)['all']['favorable_pairs'],6)
        for bad in [t[:-1],t+t[-1:],list(reversed(t))]:
            with self.assertRaises(ValueError):m.timing_stats(bad)
    def test_graph_join(self):
        rows=[self.graph(0,0,0),self.graph(1,0,1),*[self.graph(0,1,i) for i in range(3)],
              *[self.graph(1,2,i) for i in range(3)]]
        m.graph_join(rows)
        bad=copy.deepcopy(rows);bad[5]['spans'][0]+=2**28;bad[5]['arguments'][0]+=2**28
        m.graph_record(bad[5])
        with self.assertRaises(ValueError):m.graph_join(bad)
        bad=copy.deepcopy(rows)
        for j in [5,6]:bad[1]['spans'][j]=bad[0]['spans'][j]
        bad[1]['arguments'][2]=bad[1]['spans'][5];bad[1]['arguments'][4]=bad[1]['spans'][6]
        m.graph_record(bad[1])
        with self.assertRaises(ValueError):m.graph_join(bad)
        for bad in [rows[:-1],rows+rows[-1:],list(reversed(rows))]:
            with self.assertRaises(ValueError):m.graph_join(bad)
    def test_timing_policy(self):
        for k,v in [('warmup',0),('first',True),('calls',95),('conditioning_calls',0),
            ('complete_arrays_equal',False),('parent_ms',0),('candidate_ms',float('nan')),
            ('candidate_ms',float('inf')),('mode',0)]:
            bad=self.timings();bad[3][k]=v
            with self.assertRaises(ValueError):m.timing_stats(bad)
    def test_actual_missing_numerics_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as d:
            r=subprocess.run([sys.executable,'-B',str(p),d,'0'*64],capture_output=True,text=True)
            self.assertEqual(r.returncode,1)
            result=json.loads(Path(d,'independent-review.json').read_text())
            self.assertIs(result['passed'],False)
if __name__=='__main__':unittest.main()
