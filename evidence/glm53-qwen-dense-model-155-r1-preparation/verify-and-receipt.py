# SPDX-License-Identifier: MIT
# Retained executed evidence command; frozen destinations intentionally refuse overwrite.
import datetime,hashlib,json,tarfile
from pathlib import Path
r=Path.cwd()
def H(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads((r/p).read_text())
def save(p,obj):
 with (r/p).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
name='glm53-qwen-dense-model-155-r1';d=r/'evidence'/name;prep=r/'evidence'/f'{name}-preparation'
p=read('config/'+name+'-plan.json')
new=read('config/glm53-qwen-dense-attribution-155-r1.json')
old=read('config/glm53-qwen-routed-attribution-155-r1.json')
for path,h in p['source'].items():assert H(r/path)==h,path
assert H(r/p['command'][0])==p['executable_sha256']
with tarfile.open(prep/'candidate-source.tar.gz','r:gz') as tar:
 for path,h in p['source'].items():
  if not Path(path).is_absolute():assert hashlib.sha256(tar.extractfile(path).read()).hexdigest()==h
raw={f.name:H(f) for f in d.glob('*.csv')}
with tarfile.open(prep/'raw-profiler-csv.tar.gz','w:gz') as tar:
 for file in sorted(raw):tar.add(d/file,arcname=file,recursive=False)
with tarfile.open(prep/'raw-profiler-csv.tar.gz','r:gz') as tar:
 for file,h in raw.items():assert hashlib.file_digest(tar.extractfile(file),'sha256').hexdigest()==h
save(str((prep/'archives.json').relative_to(r)),{'source_archive_sha256':H(prep/'candidate-source.tar.gz'),'source_files':len(p['source']),'archived_source_files':sum(not Path(k).is_absolute() for k in p['source']),'installed_tools_verified_separately':{k:v for k,v in p['source'].items() if Path(k).is_absolute()},'source_members_verified':True,'raw_archive_sha256':H(prep/'raw-profiler-csv.tar.gz'),'raw_archive_bytes':(prep/'raw-profiler-csv.tar.gz').stat().st_size,'raw_bytes':sum((d/f).stat().st_size for f in raw),'raw_files':raw,'raw_members_verified':True,'original_CSVs_retained':True})
def stage(a,phase,*names):return sum(x['duration_ns'] for x in a['phases'][phase]['stages'] if x['name'] in names)
def values(a):
 j=a['profiled_job']
 return {'executor_prefill_s':j['prefill_ns']/1e9,'executor_decode128_s':j['decode_ns']/1e9,
 'equivalent_diagnostic_PP_tokens_s':2048e9/j['prefill_ns'],'equivalent_diagnostic_TG_tokens_s':128e9/j['decode_ns'],
 'Q8_prefill_kernels_including_heads_s':stage(a,'prefill','Qwen Q8 MMQ','Original Q8 K128 groups','Qwen dense Q8 F16','Qwen dense Q8 I8')/1e9,
 'DSA_attention_s':stage(a,'prefill','DSA attention')/1e9,'IQ2_expert_s':stage(a,'prefill','Routed IQ2 paired F16')/1e9,
 'Q2_expert_s':stage(a,'prefill','Routed Q2 scaled F16')/1e9,'KDA_s':stage(a,'prefill','Flash KDA')/1e9,
 'BF16_router_s':stage(a,'prefill','Original BF16 groups','Original F32 router groups')/1e9,
 'activation_packing_s':stage(a,'prefill','Activation packing')/1e9,
 'prefill_gap_s':a['phases']['prefill']['gap_ns']/1e9,'decode_kernel_sum_s':a['phases']['decode']['kernel_sum_ns']/1e9,
 'setup_hipHostRegister_s':a['HIP_API']['setup']['hipHostRegister']['duration_ns']/1e9,
 'complete_core_job_s':j['total_ns']/1e9}
a,b=values(new),values(old)
result={'schema':'synapse-lie.glm53-qwen-dense-model.v1','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'host':p['host'],'plan':'config/'+name+'-plan.json','plan_sha256':H(r/'config'/f'{name}-plan.json'),
 'parent_checkpoint':p['checkpoint'],'executable_sha256':p['executable_sha256'],'source_files':len(p['source']),
 'contract':p['contract'],'benchmark_core_unchanged':True,'retained_reference_rebuilt_or_replayed':False,
 'command':read('evidence/'+name+'/command.json'),'strong_closure':read('evidence/'+name+'/strong-closure.json'),
 'comparison':{'retained_compact':b,'dense_Q8_candidate':a,'PP_rate_change_percent':100*(a['equivalent_diagnostic_PP_tokens_s']/b['equivalent_diagnostic_PP_tokens_s']-1),
 'PP_time_reduction_percent':100*(1-a['executor_prefill_s']/b['executor_prefill_s']),
 'Q8_kernel_time_reduction_percent':100*(1-a['Q8_prefill_kernels_including_heads_s']/b['Q8_prefill_kernels_including_heads_s']),
 'no_outlier_removal_or_normalization':True},
 'projection_inventory':new['projection_invocations'],'output_comparison':new['output_comparison'],
 'component_qualification':'config/glm53-qwen-dense-functional-qualification.json',
 'performance_qualified':False,'independent_quality_qualified':False,'goal_met':False,
 'limitations':['One new instrumented .155 run compared to the retained parent trace; not canonical .157 performance.',
 'Q8 kernel sum includes the unchanged22 per-head MMQs in both runs.',
 'Expert, KDA and gap costs vary; no attempt is made to normalize those changes away.',
 'Complete core job is slower because setup time increases; report it separately from executor PP.',
 'Decode implementation is unchanged; its elapsed variation is not credited as a decode optimization.',
 'Output first differs at token18; passing new synthetic operators is not full-model quality acceptance.',
 'Prior compact expert numerical threshold failures remain preserved.',
 'DSA attention still serially accumulates512 dimensions per selected row without matrix tiling.'],
 'source_and_raw_archives':read('evidence/'+name+'-preparation/archives.json'),
 'model_six_stat_fields_unchanged':True,'all4_final_notifications_sent':True,'active_GPU_handle_lease_job_waiter':False}
save('config/glm53-qwen-dense-model-qualification.json',result)
print(json.dumps({'receipt':'config/glm53-qwen-dense-model-qualification.json','comparison':result['comparison'],'archive_bytes':result['source_and_raw_archives']['raw_archive_bytes']}))
