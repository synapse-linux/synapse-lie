# SPDX-License-Identifier: MIT
"""CPU-only four-part ownership/wiring checks; numeric gates are not mocked as GPU evidence."""
import copy,hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('small_window',Path(__file__).with_name('review-ssm-scale-window.py'))
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)

def fixture(root):
    p=dict(schema=review.SCHEMA,cases=['native-bk2','native-bk4','bk2-bk4','lds-bk2'],
        staged_sha256={},component_specs=[])
    for mode,name in enumerate(p['cases'],1):
        child=dict(schema=review.component.SCHEMA,cases=['fixture'],comparison_id=mode,
                   function_symbols=dict(parent=f'_Zparent{mode}',candidate=f'_Zcandidate{mode}',boundary='_Zboundary'))
        raw=json.dumps(child).encode();filename=f'component-{mode}.json'
        (root/filename).write_bytes(raw);sub=root/name;sub.mkdir();(sub/'plan.json').write_bytes(raw)
        (sub/'arrays.bin.gz.witness.jsonl').write_text(''.join(json.dumps(dict(q8_hex=str(i%28),input_hex=str(1+i%28)))+'\n'for i in range(44)))
        digest=hashlib.sha256(raw).hexdigest();p['staged_sha256'][filename]=digest
        p['component_specs'].append(dict(case=name,comparison_id=mode,directory=name,
            plan_file=filename,plan_sha256=digest,function_symbols=child['function_symbols']))
    value=dict(cases=11,graph_replays=3,full_array_pairs=22,fp64_witness_pairs=44,
        timed_complete_array_comparisons=48,negative_controls=22,exact_bits=True,guards=True,
        changed_graph_inputs_independently_checked=True,arrays=[dict(case=i,slot=0,
        parent_sha256=f'{i:064x}',candidate_sha256=f'{i:064x}')for i in range(22)],
        timing=dict(captured_graph=dict(nodes=4,argument_values=38,dependency_edges=3,
          exact_function_symbols=True,timing_nodes=12,timing_argument_values=114,timing_edges=10),
          conditioning=dict(graph_replays_per_arm=8)))
    def write(plan):
        raw=json.dumps(plan).encode();(root/'plan.json').write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    return p,value,write

class Window(unittest.TestCase):
    def test_four_independent_full_checks_and_cross_comparison_identity(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p,value,write=fixture(root);want=write(p)
            with patch.object(review.component,'check',side_effect=lambda *_:copy.deepcopy(value))as call:
                result=review.check(root,want)
                self.assertEqual(call.call_count,4);self.assertEqual(result['full_array_pairs'],88)
                self.assertTrue(result['all_retained_full_arrays_identical_across_processes'])
                self.assertEqual(result['distinct_encoded_witness_pairs'],28)
            for defect in ('missing_case','wrong_schema','wrong_part_mode','wrong_part_path','wrong_part_hash','changed_outputs','missing_full_arrays','failed_numerics'):
                bad=copy.deepcopy(p);values=[copy.deepcopy(value)for _ in range(4)]
                if defect=='missing_case':bad['cases'].pop()
                elif defect=='wrong_schema':bad['schema']='old'
                elif defect=='wrong_part_mode':bad['component_specs'][1]['comparison_id']=1
                elif defect=='wrong_part_path':bad['component_specs'][1]['directory']='../escape'
                elif defect=='wrong_part_hash':bad['component_specs'][1]['plan_sha256']='0'*64
                elif defect=='changed_outputs':
                    values[1]['arrays'][0]['parent_sha256']=values[1]['arrays'][0]['candidate_sha256']='f'*64
                elif defect=='missing_full_arrays':values[1]['full_array_pairs']=21
                else:values[1]['exact_bits']=False
                with patch.object(review.component,'check',side_effect=values),self.subTest(defect=defect),self.assertRaises(AssertionError):
                    review.check(root,write(bad))
            with patch.object(review.component,'check',return_value=value),self.assertRaises(AssertionError):review.check(root,'0'*64)

    def test_actual_encoded_coverage_count_and_cross_process_identity(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);p,value,write=fixture(root);want=write(p)
            witness=root/'lds-bk2/arrays.bin.gz.witness.jsonl'
            raw=witness.read_text();records=[json.loads(x)for x in raw.splitlines()]
            defects=[]
            defects.append(records[:-1])
            added=copy.deepcopy(records);added[0]['q8_hex']='extra';defects.append(added)
            different=copy.deepcopy(records)
            for record in different:
                if record['q8_hex']=='0':record['q8_hex']='different'
            defects.append(different)
            for rows in defects:
                witness.write_text(''.join(json.dumps(x)+'\n'for x in rows))
                with patch.object(review.component,'check',side_effect=lambda *_:copy.deepcopy(value)),self.assertRaises(AssertionError):
                    review.check(root,want)
            witness.write_text(raw)
            with patch.object(review.component,'check',side_effect=lambda *_:copy.deepcopy(value)):
                self.assertEqual(review.check(root,want)['distinct_encoded_witness_pairs'],28)

if __name__=='__main__':unittest.main()
