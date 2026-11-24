# SPDX-License-Identifier: MIT
"""CPU scope/image/edge refusal controls; fabricated records are not GPU proof."""
import ast,copy,hashlib,importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fixed_surface_review',HERE/'review-q2-fixed-surface.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
original=review.original
# Reuse the existing CPU record builder without running its standalone suite.
tree=ast.parse((HERE/'test-q2-code-reuse-review.py').read_text())
fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef)and x.name=='fixture')
scope={'r':original};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<retained CPU fixture>','exec'),scope)


class FixedSurfaceReview(unittest.TestCase):
    def test_complete_scope_retains_original_oracle_and_rejects_wrong_edge_images(self):
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);events,contract=scope['fixture']()
            candidate=next(x for x in events if x.get('argument_binding')and x['arm']==1)
            for key in ('actual','expected'):
                values=candidate[key];candidate[key]=values[:5]+[values[7],values[11]]
            edge=dict(dependency_binding=True,from_arm=0,to_arm=1,edges=1)
            events.insert(-1,edge)
            pins={};targets=[];images={}
            for i,role in enumerate(['parent','candidate']):
                code=b'\x7fELF'+bytes([i])*124;images[role]=hashlib.sha256(code).hexdigest()
                pins[role]=contract['images'][role]|dict(sha256=images[role],bytes=len(code))
                (root/('expected-'+role+'.hsaco')).write_bytes(code)
                (root/('loaded-'+role+'-storage.hsaco')).write_bytes(code)
                targets.append(dict(name=role,expected_prefix_bytes=len(code),loaded_storage_bytes=len(code)))
            (root/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,memory_objects_observed=2,targets=targets)))
            stage=original.STAGE|{'review-q2-fixed-surface.py'}
            for name in stage:
                if not(root/name).exists():(root/name).write_bytes(('CPU-only '+name).encode())
            hashes={n:hashlib.sha256((root/n).read_bytes()).hexdigest()for n in stage}
            plan=dict(schema='synapse-lie.q2-fixed-surface.v1',cases=['fixture'],fixture_argv=original.ARGV,
                staged_sha256=hashes,staged_sizes={n:(root/n).stat().st_size for n in stage},
                numerical_contract=dict(images=pins,operator='q2-fixed-surface',target='gfx1151',m=2560,
                    logical_k=640,physical_k=768,tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256=hashes['fixture']))
            def write_plan(value):
                raw=json.dumps(value).encode();(root/'plan.json').write_bytes(raw)
                return hashlib.sha256(raw).hexdigest()
            def write_logs(value):
                (root/'fixture.stdout.jsonl').write_text(''.join(json.dumps(x)+'\n'for x in value))
            want=write_plan(plan);write_logs(events)
            (root/'fixture.stderr.log').write_bytes(b'')
            (root/'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=0,timed_out=False,argv=original.ARGV)))
            with patch.object(review,'IMAGE_HASHES',images),patch.object(original,'archive_check',return_value=dict(full_array_pairs=33))as reached:
                result=review.check(root,want)
                self.assertEqual(result['graph_dependency_edges'],1);reached.assert_called_once_with(root)
                self.assertEqual(result['argument_binding']['parent_arguments'],12)
                self.assertEqual(result['argument_binding']['candidate_arguments'],7)
                for arm,count in [(0,12),(1,7)]:
                    for index in range(count):
                        bad=copy.deepcopy(events);row=next(x for x in bad if x.get('argument_binding')and x['arm']==arm)
                        row['actual'][index]+=1;write_logs(bad)
                        with self.subTest(arm=arm,index=index),self.assertRaises(AssertionError):review.check(root,want)
                write_logs(events)
                native=next(x for x in events if x.get('argument_binding')and x['arm']==0)['actual']
                for arm,index,value in [(0,9,2561),(0,4,0x9000),(0,6,1),
                    (1,0,native[1]),(1,5,native[7]),(1,6,native[4]),(1,5,0),(1,5,False)]:
                    bad=copy.deepcopy(events);row=next(x for x in bad if x.get('argument_binding')and x['arm']==arm)
                    row['actual'][index]=row['expected'][index]=value;write_logs(bad)
                    with self.subTest(consistent_wrong=(arm,index,value)),self.assertRaises((AssertionError,ValueError)):
                        review.check(root,want)
                write_logs(events)
                for field,value in [('from_arm',1),('to_arm',0),('edges',2),('dependency_binding',1),('from_arm',False)]:
                    bad=copy.deepcopy(events);next(x for x in bad if 'dependency_binding'in x)[field]=value;write_logs(bad)
                    with self.subTest(field=field,value=value),self.assertRaises((AssertionError,ValueError)):review.check(root,want)
                for bad in ([x for x in events if 'dependency_binding'not in x],events[:-1]+[edge,events[-1]]):
                    write_logs(bad)
                    with self.assertRaises(AssertionError):review.check(root,want)
                write_logs(events)
                for key,value in [('schema',original.SCHEMA),('staged_sizes',{}),('cases',[])]:
                    bad=copy.deepcopy(plan);bad[key]=value;changed=write_plan(bad)
                    with self.subTest(key=key),self.assertRaises(AssertionError):review.check(root,changed)
                want=write_plan(plan)
                for role in ('parent','candidate'):
                    path=root/('loaded-'+role+'-storage.hsaco');code=path.read_bytes()
                    for bad in (b'0'+code[1:],code[:-1],code+b'0'):
                        path.write_bytes(bad)
                        with self.subTest(role=role),self.assertRaises(AssertionError):review.check(root,want)
                    path.write_bytes(code)
                with self.assertRaises(AssertionError):original.check(root,want)
            with patch.object(review,'IMAGE_HASHES',images),self.assertRaises((AssertionError,OSError)):
                review.check(root,want) # Real archived arrays remain mandatory.


if __name__=='__main__':unittest.main()
