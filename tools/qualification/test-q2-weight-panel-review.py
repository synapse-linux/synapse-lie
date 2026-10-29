# SPDX-License-Identifier: MIT
"""Small independent synthetic controls for full-pack and actual-argument gates."""
import copy,importlib.util,json,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
P=Path(__file__).with_name('review-q2-weight-panel.py');s=importlib.util.spec_from_file_location('panel_reader',P);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Reader(unittest.TestCase):
    def test_full_byte_transport_and_corruptions(self):
        raw=np.random.default_rng(20261029).integers(0,256,32256,dtype=np.uint8).tobytes();packed=bytearray(len(raw))
        # Independent scalar byte-coordinate transpose,not the array-view checker.
        for at,value in enumerate(raw):
            row=at//252;sb=at%252//84;pos=at%84;base=sb*10752
            if pos<16:out=base+8192+row*16+pos
            elif pos>=80:out=base+10240+row*4+pos-80
            else:out=base+((pos-16)//16)*2048+row*16+(pos-16)%16
            packed[out]=value
        m.packed_equal(raw,packed,blocks=1)
        for at in [0,8191,8192,10239,10240,10751,32255]:
            wrong=bytearray(packed);wrong[at]^=1
            with self.assertRaises(AssertionError):m.packed_equal(raw,wrong,blocks=1)
        for wrong in [packed[:-1],packed+b'0']:
            with self.assertRaises(AssertionError):m.packed_equal(raw,wrong,blocks=1)
        with self.assertRaises(AssertionError):m.packed_equal(raw,packed,blocks=True)
    def test_every_observed_consumer_argument(self):
        view=dict(source=0x10000000,mirror=0x40000000)
        a=[view['source'],0x70000000,0x80000000,0x80010000,0x80020000,0x80020000,0,0x90000000,0,2560,640,0x80030000]
        b=a.copy();b[0]=view['mirror'];b[7]=0xa0000000
        rows=[dict(argument_binding=True,arm=i,actual=x,expected=x.copy())for i,x in enumerate([a,b])]
        m.arguments(rows,view)
        for arm in [0,1]:
            for i in range(12):
                wrong=copy.deepcopy(rows);wrong[arm]['actual'][i]^=1
                with self.assertRaises(AssertionError):m.arguments(wrong,view)
                wrong=copy.deepcopy(rows);wrong[arm]['actual'][i]=False;wrong[arm]['expected'][i]=False
                with self.assertRaises((AssertionError,ValueError)):m.arguments(wrong,view)
        wrong=copy.deepcopy(rows);wrong[1]['actual'][0]=a[0];wrong[1]['expected'][0]=a[0]
        with self.assertRaises(AssertionError):m.arguments(wrong,view)
    def test_graph_scope_and_cold_sample_mutants(self):
        source,mirror=0x10000000,0x40000000
        contract=dict(pack_symbol='_Zpack',pack_display_name='pack()')
        rows=[dict(weight_view=True,source=source,mirror=mirror,payload_bytes=m.PAYLOAD,guard_bytes=16,source_base=source-16,mirror_base=mirror-16)]
        rows += [dict(pack_binding=scope,symbol='_Zpack',grid=[10240,1,1],block=[256,1,1],dynamic_lds=0,actual=[source,mirror],expected=[source,mirror])for scope in ['setup','matrix']]
        rows += [dict(pack_replay=i,source_unchanged=True,full_integer_equal=True,guards=True,payload_bytes=m.PAYLOAD)for i in range(3)]
        rows += [dict(pack_refusals=6,source_and_mirror_unchanged=True),dict(matrix_dependencies=True,nodes=3,edges=[['native','pack'],['pack','candidate']])]
        for i in range(16):
            pattern,slots=(7,20480)if i<8 else(8,15476);sample=i%8
            rows += [dict(cold_case=i,pattern=pattern,slots=slots,values=(slots+13)*2560+33,offset=16,fp64_relative_rms=0.,fp64_relative_peak=0.),dict(cold_timing=True,pattern=pattern,sample=sample,warmup=sample<2,order='BA'if sample&1 else'AB',case=i,native_ms=3.,cold_ms=8.,pack_ms=5.,repeats=8,conditioning_calls=2)]
        m.metadata(rows,contract)
        defects=[(0,'mirror',source),(0,'payload_bytes',0),(0,'guard_bytes',16.),
          (1,'actual',[mirror,source]),(1,'grid',[10240,True,1]),(1,'block',[128,1,1]),
          (1,'dynamic_lds',False),(2,'pack_binding','setup'),(2,'symbol','_Zwrong'),
          (3,'source_unchanged',False),(4,'pack_replay',0),(5,'guards',False),
          (6,'pack_refusals',0),(7,'nodes',2),(7,'edges',[['native','candidate'],['candidate','pack']]),
          (8,'cold_case',False),(8,'slots',20479),(8,'fp64_relative_rms',float('nan')),
          (9,'warmup',False),(9,'case',1),(9,'native_ms',0.),(9,'pack_ms',-1.),
          (9,'cold_ms',float('inf')),(9,'repeats',1),(9,'conditioning_calls',0),
          (39,'sample',0),(39,'order','AB')]
        for index,key,value in defects:
            wrong=copy.deepcopy(rows);wrong[index][key]=value
            with self.subTest(index=index,key=key):
                with self.assertRaises((AssertionError,ValueError)):m.metadata(wrong,contract)
        for wrong in [rows[:-1],rows+rows[:1]]:
            with self.assertRaises(AssertionError):m.metadata(wrong,contract)
    def test_missing_real_gpu_evidence_fails(self):
        with tempfile.TemporaryDirectory()as root:
            p=subprocess.run([sys.executable,'-B',str(P),root,'0'*64],capture_output=True,text=True)
            self.assertEqual(p.returncode,1)
            self.assertIs(json.loads(Path(root,'independent-review.json').read_text())['passed'],False)
if __name__=='__main__':unittest.main()
