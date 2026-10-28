#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only rejection and accounting tests; never fabricate a GPU PASS."""
import copy,importlib.util,io,json,math,struct,subprocess,sys,tempfile,unittest
from pathlib import Path
spec=importlib.util.spec_from_file_location('reader',Path(__file__).with_name('review-hc-register-chain.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
SYMBOLS=dict(producer='_Zproducer',down='_Zdown',native='_Znative',candidate='_Zcandidate')

def spans(bank,arm):
    at=65536+(bank+1)*2**33+arm*2**31;out=[]
    for i,size in enumerate(m.SPAN_BYTES):
        out.append([at,size]);reserve=m.N*m.K*4+m.N*4*4 if i==14 else size
        at+=(reserve+4095)&~4095
    out[10]=out[5].copy()
    out[7][0]=out[14][0]+m.N*m.K*4
    if arm:
        parent=spans(bank,0)
        for i in [1,2,3,4,6,9,11,12]:out[i]=parent[i].copy()
    return out

def graph(graph_id,node):
    stage=node%3;arm=node//3 if graph_id==0 else graph_id-1
    bank=0 if graph_id==0 else node//3;s=spans(bank,arm);p=lambda i:s[i][0]
    args=[[p(0),p(1),p(2),p(3),p(4),513,10,p(5),3,p(6),p(7),2560,
          0x358637bd,p(8),p(9),p(10)],
          [p(11),p(8),p(13),320,10240,2048,10240,10240,p(14),0x3e800000],
          [p(12),p(14),p(15),2048,10240,320,p(0),p(8),0,p(7),p(6)]][stage]
    return dict(graph=graph_id,node=node,stage=stage,arm=arm,bank=bank,
      symbol=SYMBOLS['producer'if stage==0 else'down'if stage==1 else'candidate'if arm else'native'],
      grid=[[2048,1,1],[5,64,1],[16,40,1]][stage],
      block=[256 if stage<2 else 512,1,1],dynamic_lds=0,spans=s,arguments=args)

class Reader(unittest.TestCase):
    def test_all_actual_arguments_and_geometry(self):
        for i in range(6):
            row=graph(0,i);m.graph_record(row,SYMBOLS)
            for j in range(len(row['arguments'])):
                for value in [row['arguments'][j]^1,False]:
                    bad=copy.deepcopy(row);bad['arguments'][j]=value
                    with self.assertRaises(ValueError):m.graph_record(bad,SYMBOLS)
            for key,value in [('grid',[16,40,1]),('block',[1,1,1]),
                ('dynamic_lds',False),('dynamic_lds',16),('symbol','_Zunrelated'),
                ('arm',1-row['arm']),('stage',3),('node',6),('bank',1),
                ('arguments',row['arguments'][:-1])]:
                if key=='grid'and value==row['grid']:value=[16,80,1]
                bad=copy.deepcopy(row);bad[key]=value
                with self.assertRaises(ValueError):m.graph_record(bad,SYMBOLS)

    def test_spans_and_required_aliases(self):
        for i in range(6):
            row=graph(0,i)
            for j in range(16):
                for value in [0,3,2**64,True]:
                    bad=copy.deepcopy(row);bad['spans'][j][0]=value
                    with self.assertRaises(ValueError):m.graph_record(bad,SYMBOLS)
                bad=copy.deepcopy(row);bad['spans'][j][1]-=1
                with self.assertRaises(ValueError):m.graph_record(bad,SYMBOLS)
            bad=copy.deepcopy(row);bad['spans'][10]=bad['spans'][0].copy()
            with self.assertRaises(ValueError):m.graph_record(bad,SYMBOLS)

    def test_graph_inventory_and_shared_ownership(self):
        rows=[graph(g,i)for g in [0,1,2]for i in range(6 if g==0 else 9)]
        m.graphs(rows,SYMBOLS);self.assertEqual(sum(len(x['arguments'])for x in rows),296)
        for wrong in [rows[:-1],rows+rows[-1:],rows[::-1]]:
            with self.assertRaises(ValueError):m.graphs(wrong,SYMBOLS)
        bad=copy.deepcopy(rows);bad[1]['spans']=spans(4,0)
        with self.assertRaises(ValueError):m.graphs(bad,SYMBOLS)

    def test_pair_checker_rejects_real_corruption_and_guards(self):
        raw=b'\xa5'*64+struct.pack('<4f',1.,2.,3.,4.)+b'\xa5'*64
        self.assertEqual(m.pair(io.BytesIO(raw+raw),4,4),raw)
        for pos in [0,64,68,len(raw)-1]:
            wrong=bytearray(raw);wrong[pos]^=1
            with self.assertRaises(ValueError):m.pair(io.BytesIO(raw+wrong),4,4)
        wrong=bytearray(raw);wrong[0]=0
        with self.assertRaises(ValueError):m.pair(io.BytesIO(wrong+wrong),4,4)
        with self.assertRaises(ValueError):m.pair(io.BytesIO(b''),0,4)
        with self.assertRaises(ValueError):m.pair(io.BytesIO(b''),4,4)

    def test_timings_keep_all_slow_and_warm_samples(self):
        rows=[dict(timing_round=i,first=i%2,warmup=i<2,calls=96,
          conditioning_calls=24,parent_ms=96.,candidate_ms=105.6,
          complete_arrays_equal=True)for i in range(8)]
        result=m.timings(rows)
        self.assertEqual(result['all']['favorable_pairs'],0)
        self.assertEqual(len(result['samples']),8)
        self.assertAlmostEqual(result['all']['latency_delta_pct'],10.)
        for key,value in [('first',False),('candidate_ms',math.nan),
                          ('calls',32),('conditioning_calls',0),('complete_arrays_equal',False)]:
            wrong=copy.deepcopy(rows);wrong[2][key]=value
            with self.assertRaises(ValueError):m.timings(wrong)

    def test_missing_actual_gpu_evidence_exits_one(self):
        with tempfile.TemporaryDirectory()as directory:
            p=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name(
              'review-hc-register-chain.py')),directory,'0'*64],capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertIs(json.loads(Path(directory,'independent-review.json').read_text())['passed'],False)

if __name__=='__main__':unittest.main()
