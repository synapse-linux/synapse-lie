# SPDX-License-Identifier: MIT
"""Bind actual normal artifacts, core events, complete images and GPU traces."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def case(root,index,p,output_prefix):
 spec=p['case_specs'][index];stem=str(index)+'-'+spec['name'];mtp=spec['mtp']
 for n,pin in p['staged_sha256'].items():assert sha(root/n)==pin,n
 command=read(root/(stem+'-command.json'));argv=command['argv']
 assert command['same_normal_binary']and command['mtp']is mtp and command['profiled']
 assert command['performance_assessed']is command['quality_assessed']is False
 assert argv[:8]==[p['profiler_path'],'--kernel-trace','--hip-trace','--output-format','csv','--output-directory',str(root/(stem+'-profile')),'--']
 argv=argv[8:];assert argv[0]==str(root/'fixture-model')and argv.count('--mtp')==int(mtp)
 flags={'--model':p['model_path'],'--output':str(root/(stem+'.jsonl')),'--rope-scaling':'yarn2',
  '--prefill-chunk':'2048','--users':'1','--warmups':'0','--kv-live-session-cache':'off',
  '--suite':'corpus-walk-core','--tokens-file':str(root/'tokens.json'),'--ctx-alloc':'262273',
  '--ctx-start':'8192','--ctx-max':'8192','--step-incr':'2048','--gen-tokens':'4',
  '--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
 assert len(argv)==2*len(flags)+2+int(mtp)and argv.count('--ignore-eos')==1
 for k,v in flags.items():assert argv.count(k)==1 and argv[argv.index(k)+1]==v,k
 expected_env=dict(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
  LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',
  LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_IQ2_NARROW_COMMIT='0',
  LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))
 assert command['env_delta']==expected_env
 assert not any(k.startswith('LIE_DIAG_Q8_WEIGHT_CACHE_HINT')for k in command['env_delta'])
 ex=read(root/(stem+'-exit.json'));assert ex['actual_exit_code']==ex['model_exit_code']==0
 assert ex['model_timed_out']is False and ex['error']is None
 events=[json.loads(line)for line in(root/(stem+'.jsonl')).read_text().splitlines()]
 sys.path.insert(0,str(root));guards=load('actual_normal_event_guards',root/'q8-weight-hint-normal-model-gates.py')
 host=guards.host_events(events,mtp=mtp,expected_identity=p['expected_identity'][spec['name']],
  expected_physical_ids=read(root/'tokens.json')[:8192],expected_input_sha256=p['input_prefix_sha256']['8192'])
 images=load('actual_normal_complete_images',root/'q8-weight-hint-normal-images.py')
 custody=images.check(root/'fixture-model',root/'build-contract.json',root/'build-receipt.json',
  root/(stem+'-images'),root/(output_prefix+'-'+stem+'-byte-custody'),
  binary_sha256=p['staged_sha256']['fixture-model'],contract_sha256=p['staged_sha256']['build-contract.json'],
  receipt_sha256=p['staged_sha256']['build-receipt.json'],native_image_sha256=p['expected_images']['cu']['sha256'],mtp=mtp)
 storage=read(root/(stem+'-storage.json'))
 assert storage['passed']and storage['path']==p['model_path']and not storage['persistent_copy_created']
 assert storage['source_stat']==p['model_assets']['qwen']['stat']
 assert storage['unencoded_coverage_bytes']==storage['source_bytes']==102400491520
 assert storage['source_offset']==44806635520 and storage['cache_inventory']==p['normal_cache']['inventory_before']
 backing=[]
 for line in(root/(stem+'.log')).read_text(errors='replace').splitlines():
  if line.startswith('LIE_QWEN_ROW_STORAGE '):backing.append({k:int(v)for k,v in(x.split('=')for x in line.split()[1:])})
  assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
 assert backing==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,scratch_bytes=0,reader_status=0,close_status=0)]
 traces=list((root/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(traces)==1
 rows=guards.trace.shared.load(traces[0])
 if mtp:
  trace=guards.mtp_trace_exclusion(rows);graph=None
 else:
  trace=guards.ordinary_trace(rows,read(root/'reference-census.json'))
  apis=list((root/(stem+'-profile')).rglob('*_hip_api_trace.csv'));assert len(apis)==1
  graph=guards.trace.graph_api(apis[0],rows,True)
  assert graph['actual_eager_Q8_observed']and graph['actual_graph_replay_and_Q8_observed']
 return dict(passed=True,case=spec['name'],mtp=mtp,host=host,byte_custody=custody,GPU_trace=trace,
  graph_API=graph,original_weight_storage_unchanged=True,performance_assessed=False,quality_assessed=False)

def check(root,want):
 assert sha(root/'plan.json')==want;p=read(root/'plan.json')
 assert p['schema']=='synapse-lie.q8-weight-hint-normal-model-gates.v1'
 results=[case(root,i,p,'independent-review')for i in range(2)]
 return dict(passed=True,plan_sha256=want,case_results=results,actual_normal_AR_hint_launch_verified=True,
  actual_normal_AR_hint_calls=192,actual_eager_and_graph_API_verified=True,
  exact_graph_node_membership_verified=False,actual_MTP_positive_drafts_verified=True,
  exact_hint_absent_from_MTP=True,normal_artifact_loaded_bytes_verified=True,
  original_weight_storage_unchanged=True,performance_assessed=False,quality_assessed=False,
  normal_artifact_promoted=False,future_grant=False)
if __name__=='__main__':
 root=Path(sys.argv[1]);want=sys.argv[2]
 try:out=check(root,want);code=0
 except BaseException as exc:out=dict(passed=False,plan_sha256=want,error=repr(exc),traceback=traceback.format_exc(),future_grant=False);code=1
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items()if k!='case_results'}));raise SystemExit(code)
