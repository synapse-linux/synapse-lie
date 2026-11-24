# SPDX-License-Identifier: MIT
"""CPU-only run envelope and rejection checks; cannot qualify GPU numerics."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import argparse

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
m=load('group_run_test',HERE/'review-attention-query-group-run.py')
numeric=load('group_log_test',HERE/'review-attention-query-group.py')
prep=json.loads((ROOT/'docs/development/validation/qwen-attention-single-query-qualifier-preparation-2026-10-27.json').read_text())
def raw(d):return(json.dumps(d,sort_keys=True,indent=2)+'\n').encode()
def events():
    rows=[]
    for s in numeric.specs():
        if s['index']==12:
            for width in (4,1):rows.append(dict(event='graph',width=width,
                symbol='_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj'+str(width)+'ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj',
                nodes=1,edges=0,grid=[7 if width==1 else 2,2,1],block=[256,1,1],arguments_exact=True))
        rows.append(dict(event='numeric',index=s['index'],rows=s['n'],start=s['start'],
            pair_max_abs=0,parent_FP64_max_abs=0,candidate_FP64_max_abs=0,
            FP64_rows=len(numeric.oracle_rows(s)),passed=True,immutable=True,guards=True,
            replay=True,last_group=True,refusals=8))
        if s['timed']:
            for j in range(12):rows.append(dict(event='timing',index=s['index'],sample=j,
                width=(1 if j%2 else 4)if j<4 else(4 if(j-4)%4 in(0,3)else 1),
                warmup=j<4,hip_ms=.01,wall_ms=.02))
    rows.append(dict(event='final',complete=True,records=23,cleanup=True,
        archive_closed=True,loaded_images=True,model_inference=False,model_performance_assessed=False))
    assert len(rows)==122;return rows
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wave-staging',action='store_true')
    args=parser.parse_args()
    wave=args.wave_staging
    schema,argv,stage_names=(m.WAVE_SCHEMA,m.WAVE_ARGV,m.WAVE_STAGE)if wave else(m.SCHEMA,m.ARGV,m.STAGE)
    image_hashes=m.WAVE_IMAGE_HASHES if wave else m.IMAGE_HASHES
    binary_name=argv[0].removeprefix('./')
    wave_prep=json.loads((ROOT/'evidence/q2-ar-prefill-recovery-20261019/r638-attention-wave-staging-preparation/qualifier-receipt.json').read_text())if wave else None
    def test_events():
        data=events()
        if wave:
            for e in data:
                if 'width' not in e:continue
                e['arm']=e.pop('width')
                if e['event']=='graph':
                    stem='WmmaWaveOwnedKAttentionKernel'if e['arm']==1 else'WmmaCausalAttentionKernel'
                    e['symbol']='_ZN3lie8qwen_hip9attention'+str(len(stem))+stem+'ILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj'
                    e['grid']=[2,2,1]
        return data
    rejects=[]
    with tempfile.TemporaryDirectory(prefix='attention-group-run-CPU-only-')as temporary:
        root=Path(temporary)
        stage={binary_name:ROOT/(wave_prep['frozen_binary']['path']if wave else prep['binary']['path']),
            **{name:HERE/name for name in ('review-attention-query-group.py',
             'review-attention-query-group-run.py','review-attention-mask-union-run.py')}}
        images=[wave_prep['expected_images'][role]for role in('parent','candidate')]if wave else prep['images']
        for role,image in zip(('parent','candidate'),images,strict=True):
            assert image['sha256']==image_hashes[role]
            stage['expected-'+role+'.hsaco']=ROOT/image['path']
        for item in prep['exact_real_mask_files']:
            stage[Path(item['path']).name]=ROOT/item['path']
        for name,p in stage.items():shutil.copyfile(p,root/name)
        (root/'core-case.py').write_text('# SPDX-License-Identifier: MIT\n# CPU-only envelope fixture, never executed.\n')
        assert set(stage)|{'core-case.py'}==stage_names
        pins={name:m.io.digest(root/name)for name in stage_names}
        plan=dict(schema=schema,cases=['fixture'],fixture_argv=argv,
            staged_sha256=pins,staged_sizes={name:(root/name).stat().st_size for name in stage_names},
            loaded_images={role:dict(sha256=image_hashes[role],bytes=(root/('expected-'+role+'.hsaco')).stat().st_size)for role in image_hashes},
            numeric_cases=numeric.specs(),array_archive_bytes=m.ARCHIVE_BYTES,
            numerical_contract=dict(exactness_class='exact-to-parent'if wave else'tolerance',
                pair_abs=0 if wave else .0005,pair_rel=0 if wave else .0005,
                FP64_abs=.001,FP64_rel=.001,FP64_all_nontimed_rows=True,
                FP64_timed_rows='first-middle-last',no_model_quality_claim=True))
        loaded=dict(passed=True,memory_objects_observed=2,targets=[])
        for role in ('parent','candidate'):
            body=(root/('expected-'+role+'.hsaco')).read_bytes()
            (root/('loaded-'+role+'-storage.hsaco')).write_bytes(body)
            loaded['targets'].append(dict(name=role,expected_prefix_bytes=len(body),loaded_storage_bytes=len(body)))
        originals={'plan.json':raw(plan),'loaded-codeobjects.json':raw(loaded),
            'fixture-exit.json':raw(dict(actual_exit_code=0,timed_out=False,argv=argv)),
            'fixture.stderr.log':b'','fixture.stdout.jsonl':b''.join((json.dumps(e)+'\n').encode()for e in test_events())}
        for name,body in originals.items():(root/name).write_bytes(body)
        expected=m.io.digest(root/'plan.json')
        accepted=m.check_envelope(root,expected,wave_staging=wave)
        assert not accepted['actual_GPU_launch_proven'] and not accepted['arrays_verified']
        assert accepted['log']['timing_samples']==96 and len(accepted['images'])==2
        def reject(name,filename,body,resign=False,whole=False):
            p=root/filename;before=p.read_bytes()if p.exists()else None;p.write_bytes(body)
            try:
                (m.check if whole else m.check_envelope)(root,m.io.digest(root/'plan.json')if resign else expected,wave_staging=wave)
            except(AssertionError,ValueError,FileNotFoundError,KeyError,TypeError):rejects.append(name)
            else:raise AssertionError('Accepted '+name)
            finally:
                if before is None:p.unlink()
                else:p.write_bytes(before)
        reject('envelope-cannot-qualify-missing-arrays','arrays.bin',b'x',whole=True)
        for key,value in [('actual_exit_code',1),('actual_exit_code',True),('timed_out',True),('argv',['./wrong'])]:
            d=dict(actual_exit_code=0,timed_out=False,argv=argv);d[key]=value
            reject('exit-'+key+str(value),'fixture-exit.json',raw(d))
        for key,value in [('schema','wrong'),('cases',[]),('fixture_argv',['./wrong']),
            ('numeric_cases',[]),('array_archive_bytes',m.ARCHIVE_BYTES-1),('numerical_contract',{})]:
            d=copy.deepcopy(plan);d[key]=value;reject('plan-'+key,'plan.json',raw(d),True)
        reject('unbound-plan','plan.json',originals['plan.json']+b' ')
        reject('duplicate-JSON-key','fixture-exit.json',b'{"actual_exit_code":0,"actual_exit_code":0,"timed_out":false,"argv":[]}')
        reject('non-JSON-number','fixture.stdout.jsonl',originals['fixture.stdout.jsonl'].replace(b'"pair_max_abs": 0',b'"pair_max_abs": NaN',1))
        for name in sorted(stage_names):reject('changed-stage-'+name,name,(root/name).read_bytes()+b' ')
        for role in ('parent','candidate'):
            name='loaded-'+role+'-storage.hsaco';body=(root/name).read_bytes()
            reject('changed-loaded-'+role,name,body[:-1]+bytes([body[-1]^1]))
            reject('unbound-loaded-padding-'+role,name,body+b'x')
        for key,value in [('passed',False),('memory_objects_observed',True),('targets',[])]:
            d=copy.deepcopy(loaded);d[key]=value;reject('loaded-report-'+key,'loaded-codeobjects.json',raw(d))
        for role in ('parent','candidate'):
            for key,value in [('sha256','0'*64),('bytes',0)]:
                d=copy.deepcopy(plan);d['loaded_images'][role][key]=value
                reject('loaded-pin-'+role+'-'+key,'plan.json',raw(d),True)
        reject('unexpected-stderr','fixture.stderr.log',b'warning\n')
        reject('truncated-log','fixture.stdout.jsonl',originals['fixture.stdout.jsonl'][:-1])
        reject('extra-log','fixture.stdout.jsonl',originals['fixture.stdout.jsonl']+b'{}\n')
        for key in ('complete','cleanup','archive_closed','loaded_images'):
            data=test_events();data[-1][key]=False
            reject('final-'+key,'fixture.stdout.jsonl',b''.join((json.dumps(e)+'\n').encode()for e in data))
        if wave:
            data=test_events();next(e for e in data if e['event']=='numeric')['pair_max_abs']=1e-8
            reject('nonexact-pair-log','fixture.stdout.jsonl',b''.join((json.dumps(e)+'\n').encode()for e in data))
            data=test_events();next(e for e in data if e['event']=='graph'and e['arm']==1)['grid']=[7,2,1]
            reject('old-one-query-grid','fixture.stdout.jsonl',b''.join((json.dumps(e)+'\n').encode()for e in data))
    print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,envelope_only_positive=True,
        production_array_gate_cannot_be_bypassed=True,negative_controls=len(rejects),rejecting_controls=rejects)))
if __name__=='__main__':main()
