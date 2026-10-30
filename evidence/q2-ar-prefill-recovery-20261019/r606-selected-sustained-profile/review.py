# SPDX-License-Identifier: MIT
"""Classify every saved model kernel and derive each AR step from actual calls."""
import collections,csv,hashlib,importlib.util,json,math,sys,traceback
from pathlib import Path
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def module(root,name):
    s=importlib.util.spec_from_file_location(name,root/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def trace(path,depth,helper):
    seen=set();events=[]
    with Path(path).open()as stream:
        for row in csv.DictReader(stream):
            key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
            a,b=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=a<b
            assert row['Kernel_Name'];events.append((a,b,row))
    chunks=[];steps=[];phase=None;startup=[]
    for event in sorted(events,key=lambda x:(x[0],x[1])):
        row=event[2];name=row['Kernel_Name']
        if '::EmbedKernel('in name:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            if grid//256==2048:
                assert phase!='decode';chunks.append([]);phase='prefill'
            else:
                assert grid//256==1 and len(chunks)==depth//2048;steps.append([]);phase='decode'
        if phase=='prefill':chunks[-1].append(event)
        elif phase=='decode':steps[-1].append(event)
        else:startup.append(event)
    assert len(chunks)==depth//2048 and len(steps)==128
    def ledger(rows):
        grouped=collections.defaultdict(list);names=collections.defaultdict(list)
        for event in rows:
            grouped[helper.family(event[2]['Kernel_Name'])].append(event);names[event[2]['Kernel_Name']].append(event)
        total=helper.totals(rows);families={k:helper.totals(v)for k,v in grouped.items()}
        assert sum(v['kernel_ns']for v in families.values())==total['kernel_ns']
        assert total['kernel_ns']-total['overlap_ns']+total['gap_ns']==total['span_ns']
        return dict(**total,families=families,kernels={k:dict(calls=len(v),kernel_ns=sum(b-a for a,b,_ in v))for k,v in names.items()})
    step_reports=[]
    for index,rows in enumerate(steps):
        names=collections.Counter(x['Kernel_Name']for _,_,x in rows)
        assert sum(v for n,v in names.items()if '::EmbedKernel('in n)==1
        assert sum(v for n,v in names.items()if '::RouterTopKKernel<'in n)==48
        assert sum(v for n,v in names.items()if '::GdnKernel<'in n)==36
        step_reports.append(dict(index=index,**ledger(rows)))
    prefill=[x for chunk in chunks for x in chunk];decode=[x for step in steps for x in step]
    return dict(trace_sha256=sha(path),trace_rows=len(events),startup_rows=len(startup),prefill_chunks=len(chunks),
        actual_decode_steps=len(steps),divisor_proof='128n1Embed;48router and36GDN in each actual step,matching core decode_calls128',
        prefill=ledger(prefill),decode=ledger(decode),steps=step_reports,
        first_step=step_reports[0],remaining127_steps=ledger([x for step in steps[1:]for x in step]),
        first8_steps=ledger([x for step in steps[:8]for x in step]),last120_steps=ledger([x for step in steps[8:]for x in step]),
        unclassified_duration_ns=0,performance_assessed=False,actual_DRAM_bytes=None,hardware_ceiling=None)
def image_check(root,expected):
    x=json.loads((root/'loaded-codeobjects.json').read_bytes());assert x['passed']and x['memory_objects_observed']>=1
    assert len(x['targets'])==2 and {r['name']for r in x['targets']}=={'parent','candidate'}
    for role in('parent','candidate'):
        want=(root/('expected-'+role+'.hsaco')).read_bytes();got=(root/('loaded-'+role+'-storage.hsaco')).read_bytes();entry=next(v for v in x['targets']if v['name']==role)
        assert len(want)==entry['expected_prefix_bytes']==expected['bytes']and hashlib.sha256(want).hexdigest()==expected['sha256']
        assert got[:len(want)]==want and len(want)<=len(got)==entry['loaded_storage_bytes']<=64*1024**2
    return dict(passed=True,complete_vector_image_sha256=expected['sha256'])
def check(root,want):
    root=Path(root);assert sha(root/'plan.json')==want;p=json.loads((root/'plan.json').read_bytes())
    assert p['schema']=='synapse-lie.selected-sustained-profile.v1'and p['cases']==['profile2k','profile8k']
    for n,w in p['staged_sha256'].items():assert sha(root/n)==w,n
    helper=module(root,'stage-helpers');case=module(root,'core-case');tokens=json.loads((root/'tokens.json').read_bytes());results=[]
    for i,s in enumerate(p['case_specs']):
        name=s['name'];depth=s['depth'];raw=json.loads((root/(name+'-exit.json')).read_bytes());assert raw['actual_exit_code']==0 and raw['timed_out']is False and raw['error']is None
        record=json.loads((root/(name+'-command.json')).read_bytes());remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label'];argv,env=case.arguments(remote,i,p)
        assert record['argv']==argv and record['profiled']is True and record['performance_assessed']is False
        assert record['env_delta']=={k:v for k,v in env.items()if k.startswith(('LIE_','OMP_','OPENBLAS_'))or k=='LC_ALL'}
        rows=[json.loads(x)for x in(root/(name+'.jsonl')).read_text().splitlines()];assert rows[-1]==dict(event='complete',exit_code=0)
        identity=dict(p['expected_identity'],ctx_start=depth,ctx_max=depth,frontier_count=1)
        assert rows[0]==identity
        def one(event):
            q=[x for x in rows if x['event']==event];assert len(q)==1;return q[0]
        assert one('input')['physical_ids']==tokens[:depth]
        j=one('job');point=one('walk_point');assert j['prompt_tokens']==j['prefill_tokens']==depth and j['cached_tokens']==0
        assert j['decode_calls']==j['output_tokens']==point['output_tokens']==128 and j['prefill_calls']==depth//2048
        assert j['finish']=='length'and len(j['output_ids'])==128 and all(type(v)is int and 0<=v<248320 for v in j['output_ids'])
        assert not any(j[k]for k in('mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens'))
        paths=list((root/(name+'-profile')).rglob('*_kernel_trace.csv'));assert len(paths)==1
        q=trace(paths[0],depth,helper);q.update(case=name,depth=depth,trace_path=str(paths[0].relative_to(root)),
            output_ids=j['output_ids'],loaded_image=image_check(root/(name+'-images'),p['vector_image']),
            physical_input_sha256=hashlib.sha256(json.dumps(tokens[:depth],separators=(',',':')).encode()).hexdigest())
        results.append(q)
    return dict(passed=True,plan_sha256=want,profiles=results,actual_model_inference=True,quality_assessed=False,
        model_performance_assessed=False,profiled_times_are_not_throughput=True,normal_default_changed=False,
        selected='R584',MTP_paused=True,future_grant=False)
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want))
    except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
