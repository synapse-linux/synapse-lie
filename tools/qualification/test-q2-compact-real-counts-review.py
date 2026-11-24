# SPDX-License-Identifier: MIT
"""CPU-only parser/binding fault controls. Fabricated metadata is not GPU proof."""
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('q2_real_review',HERE/'review-q2-compact-real-counts.py')
review = importlib.util.module_from_spec(spec); spec.loader.exec_module(review)
DATA = HERE.parents[1]/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
ROUTES = json.loads(DATA.read_text())
IMAGES = {role:dict(symbol=role+'-symbol',display_name=role+'-display') for role in ('parent','candidate')}


def graph_fixture():
    banks = []
    for i in range(48):
        base = 1000+i*16
        banks.append(dict(graph_bank=i+1,weights=base,input=100,inverse=200,
            tiles=base+1,bounds=base+2,rows=base+3,native_output=base+4,candidate_output=base+5))
    nodes = []
    for i in range(96):
        arm, ordinal = divmod(i,48); b = banks[ordinal]
        nodes.append(dict(graph_node=i,ordinal=ordinal+1,arm=arm,
            symbol=IMAGES['candidate' if arm else 'parent']['symbol'],
            grid=[20,ROUTES['routes'][ordinal]['state']['down_tiles'],1],block=[256,1,1],dynamic_lds=0,
            arguments=[b['weights'],b['input'],b['tiles'],b['bounds'],b['rows'],b['rows'],0,
                b['candidate_output' if arm else 'native_output'],0,2560,640,b['inverse']]))
    edges = [dict(graph_edge=i,to=i+1) for i in range(95)]
    return banks+nodes+edges


def timing_fixture():
    return [dict(timing=True,sample=i,warmup=i<2,order='BA' if i&1 else 'AB',native_ms=1.,candidate_ms=1.,
        repeats=3,conditioning_passes=2,route='eager48-Q2-distinct-banks',
        reference_first_case=51+i*48,verified_ordinals=48) for i in range(8)]


def metadata_fixture():
    logs = [dict(route=True,ordinal=i+1,down_tiles=r['state']['down_tiles'],
        padded_rows=sum((n+15)//16*16 for n in r['counts']),slots=20480) for i,r in enumerate(ROUTES['routes'])]
    logs += [dict(workload='real48counts-synthetic-Q2-operands',data_sha256=review.DATA_SHA,
        distinct_weight_banks=48,row_permutation='synthetic-reverse-slots',model_inference=False)]
    logs += graph_fixture()
    for i in range(435):
        ordinal = i+1 if i<48 else [1,24,48][i-48] if i<51 else (i-51)%48+1
        if i>=51:
            row = dict(case=i,ordinal=ordinal,kind='timed_reference',reference=ordinal-1,exact_bits=True)
        else:
            row = dict(case=i,ordinal=ordinal,kind='numeric' if i<48 else 'changed_graph',slots=20480,
                offset=16,values=review.VALUES,fp64_samples=32,fp64_relative_rms=0.,fp64_relative_peak=0.,
                exact_bits=True,guards=True,required_stores=True,zero_input=i==50)
        logs.append(row)
    logs += timing_fixture()+[dict(device_binding_refusals=18,output_unchanged=True),
        dict(complete=True,cases=435,graph_replays=3,timings=8,refusals=18,closed=True,
            archive_closed=True,borrowed_synthetic_bytes_verified=True,model_inference=False)]
    return logs


class ReaderControls(unittest.TestCase):
    def rejects(self, callback):
        with self.assertRaises((AssertionError,ValueError,TypeError,KeyError,IndexError)):
            callback()

    def test_all_retained_counts_and_map_prefixes(self):
        self.assertEqual(len(review.routes_check(ROUTES)),48)
        mutations = [('count',0,1),('count',0,2049),('count',0,-1),('count',0,True),
            ('map',0,9),('down_tiles',0,1),('sequence',0,2),('tokens',0,4096),
            ('experts',0,511),('used',0,9),('performance_valid',0,True)]
        for kind,index,value in mutations:
            d = copy.deepcopy(ROUTES); r = d['routes'][index]
            if kind=='count': r['counts'][0] = value
            elif kind=='map': r['map'][0] = value
            elif kind=='down_tiles': r['state']['down_tiles'] = value
            else: r[kind] = value
            self.rejects(lambda:review.routes_check(d))

    def test_reproducible_private_header(self):
        spec = importlib.util.spec_from_file_location('q2_real_generator',HERE/'generate-q2-compact-real-counts.py')
        generator = importlib.util.module_from_spec(spec); spec.loader.exec_module(generator)
        raw = DATA.read_bytes(); header = generator.generate(raw)
        self.assertEqual(hashlib.sha256(header).hexdigest(),
            '6c265ce22deb0d7873bd1adc72f927a98518c0330cee6d9def09bc6b1453d270')
        self.rejects(lambda:generator.generate(raw+b' '))
        self.rejects(lambda:generator.generate(b'{}'))

    def test_actual_pointer_contract_for_all_graph_nodes(self):
        good = graph_fixture(); result = review.graph_check(good,ROUTES['routes'],IMAGES)
        self.assertEqual(result['actual_arguments'],1152)
        for index in range(12):
            bad = copy.deepcopy(good); bad[48]['arguments'][index] ^= 1
            self.rejects(lambda:review.graph_check(bad,ROUTES['routes'],IMAGES))
        for field,value in [('symbol','wrong'),('arm',1),('ordinal',2),('graph_node',1),
            ('grid',[20,1,1]),('block',[128,1,1]),('dynamic_lds',1)]:
            bad = copy.deepcopy(good); bad[48][field] = value
            self.rejects(lambda:review.graph_check(bad,ROUTES['routes'],IMAGES))
        for index in (0,47,48,95,143,144,238):
            bad = copy.deepcopy(good); del bad[index]
            self.rejects(lambda:review.graph_check(bad,ROUTES['routes'],IMAGES))
        bad = copy.deepcopy(good); bad[1]['weights'] = bad[0]['weights']
        self.rejects(lambda:review.graph_check(bad,ROUTES['routes'],IMAGES))
        bad = copy.deepcopy(good); bad[144]['to'] = 2
        self.rejects(lambda:review.graph_check(bad,ROUTES['routes'],IMAGES))

    def test_metadata_scope_is_not_numerical_evidence(self):
        good = metadata_fixture(); cases, graph = review.metadata(good,ROUTES['routes'],IMAGES)
        self.assertEqual(len(cases),435); self.assertEqual(graph['nodes'],96)
        # These checks accept metadata only; check() still requires actual images,
        # complete output archives,encoded FP64 inputs and their exact bindings.
        at = next(i for i,r in enumerate(good) if r.get('case')==0)
        for field,value in [('values',1),('slots',1),('offset',0),('guards',False),
            ('required_stores',False),('exact_bits',False),('zero_input',True),
            ('fp64_samples',31),('fp64_relative_rms',float('nan')),('fp64_relative_peak',.003)]:
            bad = copy.deepcopy(good); bad[at][field] = value
            self.rejects(lambda:review.metadata(bad,ROUTES['routes'],IMAGES))
        bad = copy.deepcopy(good); bad[-1]['closed'] = False
        self.rejects(lambda:review.metadata(bad,ROUTES['routes'],IMAGES))

    def test_timing_scope_and_warmup(self):
        self.assertEqual(review.timing_check(timing_fixture())['pairs'],6)
        for field,value in [('warmup',False),('repeats',8),('conditioning_passes',0),
            ('route','other'),('reference_first_case',52),('verified_ordinals',47),
            ('native_ms',0),('native_ms',float('inf')),('candidate_ms',float('nan'))]:
            bad = timing_fixture(); bad[0][field] = value
            self.rejects(lambda:review.timing_check(bad))

    def test_archive_header_and_exact_references(self):
        full = struct.pack('<4Q',0,20480,0,review.VALUES)
        self.assertIsNone(review.archive_header(io.BytesIO(full),0,dict(values=review.VALUES)))
        ref = struct.pack('<5Q',51,20480,0,0,0)
        self.assertEqual(review.archive_header(io.BytesIO(ref),51,dict(reference=0)),0)
        for raw,case,row in [(full[:-1],0,dict(values=review.VALUES)),
            (struct.pack('<4Q',0,1,0,review.VALUES),0,dict(values=review.VALUES)),
            (struct.pack('<4Q',0,20480,16,review.VALUES),0,dict(values=review.VALUES)),
            (struct.pack('<4Q',0,20480,0,1),0,dict(values=review.VALUES)),
            (ref[:-1],51,dict(reference=0)),(struct.pack('<5Q',51,20480,0,0,1),51,dict(reference=0))]:
            self.rejects(lambda raw=raw,case=case,row=row:review.archive_header(io.BytesIO(raw),case,row))

    def test_actual_reader_process_refuses_missing_numerics(self):
        with tempfile.TemporaryDirectory(prefix='q2-real-reader-') as temp:
            root = Path(temp)
            plan = dict(schema=review.SCHEMA,cases=['fixture'],fixture_argv=review.ARGV,
                        staged_sha256={},staged_sizes={})
            raw = (json.dumps(plan)+'\n').encode(); (root/'plan.json').write_bytes(raw)
            child = subprocess.run([sys.executable,'-B',str(HERE/'review-q2-compact-real-counts.py'),
                str(root),hashlib.sha256(raw).hexdigest()],capture_output=True,timeout=20)
            self.assertEqual(child.returncode,1)
            self.assertEqual(child.stderr,b'')
            result = json.loads((root/'independent-review.json').read_text())
            self.assertFalse(result['passed'])
            self.assertFalse(result['actual_GPU_launch_proven'])
            self.assertFalse(result['component_performance_assessed'])
            self.assertFalse(result['model_inference'])


if __name__ == '__main__':
    unittest.main()
