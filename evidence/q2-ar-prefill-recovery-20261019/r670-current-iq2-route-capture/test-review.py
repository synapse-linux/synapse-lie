# SPDX-License-Identifier: MIT
"""Synthetic parser fixtures, never model observations or throughput evidence."""
import copy,hashlib,importlib.util,json,os,shutil,subprocess,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=json.loads((H/'method-draft.json').read_bytes());C=module('case',H/'core-case.py')
negative=[]
with tempfile.TemporaryDirectory(prefix='CPU-review-',dir=H)as tmp:
    root=Path(tmp)
    for n,source in p['local_inputs'].items():shutil.copyfile(R/source,root/n)
    (root/'fixture-route-replay').chmod(0o500)
    M=module('review',root/'review.py');stem='0-route-capture'
    (root/'plan.json').write_bytes((H/'method-draft.json').read_bytes());want=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
    (root/(stem+'-command.json')).write_text(json.dumps(C.command_record(root,0,p)))
    (root/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
    row=lambda event,**kw:dict(event=event,**kw)
    job=row('job',prompt_tokens=2048,prefill_tokens=2048,cached_tokens=0,output_tokens=1,
        output_ids=[11],finish='length',prefill_calls=1,decode_calls=1,prefill_scope='prepared_phase_elapsed')
    job.update({k:0 for k in ['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens','checkpoint_payload_bytes','checkpoint_capture_ns','checkpoint_restore_ns']})
    point=row('walk_point',prompt_tokens=2048,prefill_tokens=2048,cached_tokens=0,output_tokens=1,prefill_scope='core_sync_elapsed',restore_method='none')
    rows=[p['expected_identity'],row('input',physical_ids=json.loads((root/'tokens.json').read_bytes())[:2048]),row('core_ready'),row('kernel_dispatch'),job,point,
        row('sample',preparation=dict(available=True,reader_owned_bytes=5703936,tickets=0,io_outstanding=0,reader_output_bytes=0,io_failures=0)),row('complete',exit_code=0)]
    (root/(stem+'.jsonl')).write_text('\n'.join(map(json.dumps,rows))+'\n')
    for name in ['created-storage.json',stem+'-storage.json']:(root/name).write_text(json.dumps(p['expected_source_storage']))
    raw=subprocess.check_output([str(root/'fixture-route-replay')],input=(' '.join(['40']*512)).encode());record=json.loads(raw)
    lines=['LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0']
    lines+=['LIE_QWEN_ROUTE_CAPTURE '+json.dumps(dict(record,sequence=i+1))for i in range(48)]
    (root/(stem+'.log')).write_text('\n'.join(lines)+'\n')
    images=root/(stem+'-images');images.mkdir();targets=[]
    for role in ['parent','candidate']:
        data=(root/('expected-'+role+'.hsaco')).read_bytes()
        (images/('expected-'+role+'.hsaco')).write_bytes(data)
        # Padding is permitted by the actual HSA storage contract, not by a partial code comparison.
        (images/('loaded-'+role+'-storage.hsaco')).write_bytes(data+b'\0'*16)
        targets.append(dict(name=role,expected_prefix_bytes=len(data),loaded_storage_bytes=len(data)+16))
    (images/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,targets=targets)))
    result=M.check(root,want);assert result['passed']and result['independent_Python_and_original_C17_replay']
    def corrupt(name,data,label):
        f=root/name;before=f.read_bytes();f.write_bytes(data)
        try:M.check(root,want)
        except (AssertionError,ValueError,KeyError,TypeError,subprocess.CalledProcessError):negative.append(label)
        else:raise AssertionError('accepted '+label)
        finally:f.write_bytes(before)
    corrupt(stem+'.log',('\n'.join(lines[:-1])+'\n').encode(),'missing-event')
    corrupt(stem+'.log',('\n'.join(lines+[lines[-1]])+'\n').encode(),'extra-event')
    corrupt(stem+'.log',('\n'.join(lines+['LIE_QWEN_ROUTE_CAPTURE_ERROR'])+'\n').encode(),'capture-error')
    bad=copy.deepcopy(record);bad['map'][-1]^=65536
    corrupt(stem+'.log',('\n'.join([lines[0],'LIE_QWEN_ROUTE_CAPTURE '+json.dumps(dict(bad,sequence=1))]+lines[2:])+'\n').encode(),'descriptor-offset')
    for key,value in [('argv',C.command_record(root,0,p)['argv']+['--mtp']),('performance_assessed',True)]:
        c=C.command_record(root,0,p);c[key]=value
        corrupt(stem+'-command.json',json.dumps(c).encode(),'command-'+key)
    for event,key,value in [('input','physical_ids',[0]),('job','output_ids',[0]),('job','output_tokens',2),('identity','prefix_cache_bytes',1),('sample','preparation',{})]:
        bad=copy.deepcopy(rows);next(r for r in bad if r['event']==event)[key]=value
        corrupt(stem+'.jsonl',('\n'.join(map(json.dumps,bad))+'\n').encode(),event+'-'+key)
    corrupt(stem+'-exit.json',json.dumps(dict(actual_exit_code=7,model_exit_code=7,model_timed_out=False,error=None)).encode(),'model-exit')
    corrupt(stem+'-storage.json',b'{}','source-storage')
    f=images/'loaded-parent-storage.hsaco';data=f.read_bytes()
    corrupt(str(f.relative_to(root)),bytes([data[0]^1])+data[1:],'complete-image-prefix')
    bad=dict(passed=True,targets=copy.deepcopy(targets));bad['targets'][0]['loaded_storage_bytes']-=1
    corrupt(str((images/'loaded-codeobjects.json').relative_to(root)),json.dumps(bad).encode(),'storage-size')
out=dict(passed=True,GPU_used=False,synthetic_method_fixture=True,current_model_capture=False,
    original_C17_replays_per_review=48,negative_controls=negative,
    source_sha256={n:hashlib.sha256((H/n).read_bytes()).hexdigest()for n in ['test-review.py','review.py','core-case.py']})
(H/'review-method-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(negative))))
