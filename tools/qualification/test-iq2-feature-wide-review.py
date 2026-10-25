# SPDX-License-Identifier: MIT
"""Synthetic graph reader faults; no GPU numerical arrays are fabricated."""
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
import subprocess,tempfile,unittest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
spec=importlib.util.spec_from_file_location('feature_review',HERE/'review-iq2-feature-wide.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
routes=json.loads((ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json').read_text())['routes']
symbols=dict(native64='native64',native128='native128',candidate='candidate')

def graph_rows(width):
    rows=[];banks=[]
    for ordinal,route in enumerate(routes,1):
        base=0x10000000000+ordinal*0x100000000;state=route['state']
        bank=dict(graph_bank=ordinal,weights=base,up=base+0x10000000,input=0x10000000,
            tiles=base+0x20000000,bounds=base+0x21000000,rows_in=base+0x22000000,
            rows_out=base+0x23000000,native_output=base+0x24000000,candidate_output=base+0x28000000,
            map_tiles=route['map_tiles'],pair_offset=state['pair_offset'],wide_tiles=state['pair_tiles'],
            tail_tiles=state['tail_tiles'],padded_rows=sum((n+15)//16*16 for n in route['counts']))
        banks.append(bank);rows.append(bank)
    for index in range(192):
        arm=index//96;bank=banks[(index%96)//2];wide=index%2==0;bn=128 if wide else 64
        changed=bool(arm and bn==width)
        args=[bank['weights'],bank['input'],bank['tiles']+4*(bank['pair_offset']+(0 if wide else bank['wide_tiles'])),
            bank['bounds'],bank['rows_in'],bank['rows_out'],0,bank['candidate_output'if arm else'native_output'],0,640,2560,bank['up']]
        rows.append(dict(graph_node=index,ordinal=bank['graph_bank'],arm=arm,tile_rows=bn,candidate=changed,
            symbol=symbols['candidate'if changed else'native128'if wide else'native64'],
            grid=[5 if changed else 10,bank['wide_tiles'if wide else'tail_tiles'],1],
            block=[256,1,1],dynamic_lds=0,arguments=args))
        if index<191:rows.append(dict(graph_edge=index,to=index+1))
    rows.append(dict(binding='iq2-feature-wide-real-graph-v1',nodes=192,candidate_tile_rows=width,
        **symbols,threads=256,explicit_arguments=2304,edges=191))
    return rows

class FeatureReviewTests(unittest.TestCase):
    def test_complete_metadata_sequence_and_device_refusals(self):
        digest='a'*64
        for width in(64,128):
            logs=[dict(route=True,ordinal=i+1,wide_tiles=r['state']['pair_tiles'],
                tail_tiles=r['state']['tail_tiles'],down_tiles=r['state']['down_tiles'],
                map_tiles=r['map_tiles'],padded_rows=sum((c+15)//16*16 for c in r['counts']),
                gather_mode=0)for i,r in enumerate(routes)]
            logs.append(dict(workload='real48counts-synthetic-operands',data_sha256=digest,
                gather_mode=0,distinct_weight_banks=48,wide_before_tail=True,model_inference=False))
            for i in range(51):
                logs.append(dict(case=i,ordinal=i+1 if i<48 else(1,24,48)[i-48],
                    kind='numeric'if i<48 else'changed_graph',slots=20480,offset=16,
                    values=(20480+13)*640+34,fp64_samples=32,fp64_relative_rms=0.,
                    fp64_relative_peak=0.,exact_bits=True,guards=True,required_stores=True))
            logs+=graph_rows(width)
            for sample in range(8):
                logs+=[dict(case=51+sample*48+i,ordinal=i+1,kind='timed_reference',
                    reference=i,exact_bits=True)for i in range(48)]
                logs.append(dict(timing=True,sample=sample,warmup=sample<2,
                    order='BA'if sample&1 else'AB',native_ms=200.,candidate_ms=210.,
                    repeats=3,conditioning_passes=2,route='eager48wide-before-tail-distinct-banks',
                    reference_first_case=51+sample*48,verified_ordinals=48))
            logs.append(dict(device_binding_refusals=21,output_unchanged=True))
            logs.append(dict(complete=True,cases=435,graph_replays=3,timings=8,closed=True,
                archive_closed=True,profiled=False,borrowed_synthetic_bytes_verified=True,model_inference=False))
            self.assertEqual(len(logs),926)
            self.assertEqual(len(review.metadata(logs,routes,digest,symbols,width)[0]),435)
            bad=copy.deepcopy(logs);next(x for x in bad if 'device_binding_refusals'in x)['device_binding_refusals']=20
            with self.assertRaises(ValueError):review.metadata(bad,routes,digest,symbols,width)
            with self.assertRaises(ValueError):review.metadata(logs[:-2]+logs[-1:],routes,digest,symbols,width)

    def test_all_actual_arguments_and_geometry(self):
        for width in(64,128):
            rows=graph_rows(width)
            self.assertEqual(review.graph_contract(rows,routes,symbols,width)['explicit_arguments'],2304)
            for arg in range(12):
                bad=copy.deepcopy(rows);next(x for x in bad if x.get('graph_node')==96)['arguments'][arg]^=1
                with self.assertRaises(ValueError):review.graph_contract(bad,routes,symbols,width)
            for field,value in [('symbol','sibling'),('block',[128,1,1]),('grid',[10,1,1]),
                    ('grid',[5,True,1]),('candidate',False),('arm',True),('dynamic_lds',1)]:
                bad=copy.deepcopy(rows)
                next(x for x in bad if x.get('graph_node')==(97 if width==64 else 96))[field]=value
                with self.subTest(width=width,field=field),self.assertRaises(ValueError):
                    review.graph_contract(bad,routes,symbols,width)

    def test_bank_spans_map_order_edges_and_missing_records(self):
        rows=graph_rows(64)
        for field,value in [('weights',0),('up',rows[0]['weights']),('input',rows[0]['native_output']),
                ('native_output',2**64-4),('map_tiles',1),('pair_offset',0),
                ('wide_tiles',0),('tail_tiles',0),('padded_rows',0),('graph_bank',True)]:
            bad=copy.deepcopy(rows);bad[0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):review.graph_contract(bad,routes,symbols,64)
        for field in('graph_node','graph_bank','graph_edge'):
            bad=copy.deepcopy(rows);del bad[next(i for i,row in enumerate(bad) if field in row)]
            with self.assertRaises(ValueError):review.graph_contract(bad,routes,symbols,64)
        bad=copy.deepcopy(rows);next(x for x in bad if 'graph_edge'in x)['to']=True
        with self.assertRaises(ValueError):review.graph_contract(bad,routes,symbols,64)

    def test_numerical_oracle_and_timing_bodies_unchanged(self):
        source='tools/qualification/review-iq2-real-route.py'
        old=subprocess.check_output(['git','show','788585f3d:'+source],cwd=ROOT,text=True)
        funcs=lambda s:{n.name:ast.dump(n)for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)}
        before,after=funcs(old),funcs((ROOT/source).read_text())
        for name in('arrays','timings','route_metadata','profile'):self.assertEqual(before[name],after[name],name)

    def test_complete_loaded_images(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);image=root/'loaded-images';image.mkdir()
            plan=dict(loaded_images={});targets=[]
            for role in('parent','candidate','carry'):
                data=('distinct-loaded-'+role).encode();plan['loaded_images'][role]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                (image/('expected-'+role+'.hsaco')).write_bytes(data)
                (image/('loaded-'+role+'-storage.hsaco')).write_bytes(data);targets.append(dict(name=role))
            (image/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=3,targets=targets)))
            self.assertEqual(len(review.loaded(root,plan)),3)
            (image/'loaded-candidate-storage.hsaco').write_bytes(b'wrong')
            with self.assertRaises(ValueError):review.loaded(root,plan)

if __name__=='__main__':unittest.main()
