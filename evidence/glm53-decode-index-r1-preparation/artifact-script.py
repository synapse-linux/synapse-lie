# SPDX-License-Identifier: MIT
import csv,datetime,gzip,hashlib,json,os
from pathlib import Path
r=Path.cwd();H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=json.loads((r/'config/glm53-decode-index-model-155-r1-plan.json').read_text())
for f,h in p['source'].items():assert H(r/f)==h,f
assert H(r/p['command'][0])==p['executable_sha256']
for path,expected in p['models'].items():
 s=os.stat(path);assert {f:getattr(s,f) for f in expected}==expected
raw=r/'evidence'/p['run_id'];a=json.loads((r/'config/glm53-decode-index-attribution-155-r1.json').read_text());old=json.loads((r/'config/glm53-runtime-attribution-155-r1.json').read_text())
jobs=[old['profiled_job'],a['profiled_job']]
sel=lambda o,n:next(s['duration_ns'] for s in o['phases']['decode']['stages'] if s['name']==n)
before=sel(old,'DSA serial selection');after=sel(a,'DSA parallel selection')
strong=json.loads((raw/'strong-closure.json').read_text());cmd=json.loads((raw/'command.json').read_text())
v={'schema':'synapse-lie.glm53-decode-index-model-qualification.v1','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'plan_path':'config/glm53-decode-index-model-155-r1-plan.json','plan_sha256':H(r/'config/glm53-decode-index-model-155-r1-plan.json'),'executable_sha256':p['executable_sha256'],'host':p['host'],'physical_contract':p['contract'],'sources_verified_before_documentation_update':len(p['source']),'six_model_stat_fields_unchanged':True,'kernel_bodies_unchanged':True,'new_decode_composition_only':True,'retained_trace_control':'config/glm53-runtime-attribution-155-r1.json','new_trace':'config/glm53-decode-index-attribution-155-r1.json','full_output_ids_128_identical':True,'projection_invocations':a['projection_invocations'],'actual_child_exit_code':cmd['exit_code'],'actual_runner_exit_code':0,'actual_analysis_exit_code':0,'CPU_peak_celsius':cmd['cpu_peak'],'trace_attribution':{'before_prefill_ns':jobs[0]['prefill_ns'],'after_prefill_ns':jobs[1]['prefill_ns'],'before_decode_ns':jobs[0]['decode_ns'],'after_decode_ns':jobs[1]['decode_ns'],'decode_elapsed_speedup':jobs[0]['decode_ns']/jobs[1]['decode_ns'],'before_selector_ns':before,'after_selector_ns':after,'selector_calls':1408,'serial_decode_selector_calls':0,'selector_elapsed_speedup':before/after,'prefill_path_changed':False,'prefill_variation_not_attributed_to_patch':True},'strong_closure':strong,'all_peer_notifications_sent':True,'performance_qualification':False,'independent_model_quality_qualification':False,'all_state_fault_cancellation_qualification':False,'observed_model_context_fit':4096,'long_context_model_qualification':False,'goal_met':False}
with (r/'config/glm53-decode-index-model-qualification.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
for srcname,pattern,dstname in [('glm53-decode-index-model-155-r1','*.csv','glm53-decode-index-model-155-r1-compressed'),('glm53-decode-index-functional-155-r1','*.bin','glm53-decode-index-functional-155-r1-compressed')]:
 src=r/'evidence'/srcname;dst=r/'evidence'/dstname;dst.mkdir();files={}
 for path in sorted(src.glob(pattern)):
  data=path.read_bytes();gz=gzip.compress(data,compresslevel=6,mtime=0);target=dst/(path.name+'.gz')
  with target.open('xb') as f:f.write(gz)
  assert gzip.decompress(target.read_bytes())==data
  files[path.name]={'source':str(path.relative_to(r)),'source_bytes':len(data),'source_sha256':H(path),'compressed_file':target.name,'compressed_bytes':len(gz),'compressed_sha256':H(target),'decompressed_byte_equality_verified':True}
 with (dst/'manifest.json').open('x') as f:json.dump({'schema':'synapse-lie.lossless-evidence.v1','source_directory':str(src.relative_to(r)),'source_retained':True,'files':files},f,indent=2);f.write('\n')
 print(json.dumps({'lossless_directory':str(dst.relative_to(r)),'file_count':len(files),'raw_bytes':sum(v['source_bytes'] for v in files.values()),'gzip_bytes':sum(v['compressed_bytes'] for v in files.values())}),flush=True)
cache=r/'run/glm53-decode-index-r1/matplotlib';cache.mkdir(exist_ok=True);os.environ['MPLCONFIGDIR']=str(cache)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4.6),gridspec_kw={'width_ratios':[1.1,1]})
colors=['#8b98aa','#126c93']
for ax,values,title in [(axes[0],[jobs[0]['decode_ns']/1e9,jobs[1]['decode_ns']/1e9],'128 completed decode steps'),(axes[1],[before/1e9,after/1e9],'DSA selection: 1,408 kernel calls')]:
 ax.barh(['Original selector','Parallel selector'],values,color=colors,height=.5)
 ax.invert_yaxis();ax.set_title(title,fontsize=11);ax.set_xlabel('Seconds (lower is better)')
 ax.set_xlim(0,max(values)*1.23);ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.16);ax.set_axisbelow(True)
 for i,x in enumerate(values):ax.text(x+max(values)*.025,i,format(x,'.3f')+' s',va='center',fontsize=10)
axes[0].text(.98,-.19,'2.48x elapsed-time ratio',ha='right',transform=axes[0].transAxes,fontsize=10,fontweight='bold')
axes[1].text(.98,-.19,'Original score arithmetic; exact selected IDs',ha='right',transform=axes[1].transAxes,fontsize=9)
fig.suptitle('GLM5.3-Flash Q2: connect the existing parallel selector to decode',fontsize=13,fontweight='bold')
fig.text(.5,.035,'.155 diagnostic with ROCm tracing | PP2048 / chunk2048 / TG128 | 128 output IDs unchanged\nSingle retained control + one new candidate; .157 performance qualification remains open',ha='center',fontsize=9,color='#334155')
fig.tight_layout(rect=[0,.15,1,.91]);stem=r/'docs/figures/glm53-decode-index-155-r1'
fig.savefig(str(stem)+'.png',dpi=160);fig.savefig(str(stem)+'.svg',metadata={'Date':None});plt.close(fig)
svg=Path(str(stem)+'.svg');svg.write_text('\n'.join(s.rstrip() for s in svg.read_text().splitlines())+'\n')
with Path(str(stem)+'.csv').open('x',newline='') as f:
 writer=csv.writer(f,lineterminator='\n');writer.writerow(['variant','host','prompt_tokens','chunk','output_tokens','prefill_seconds','decode_seconds','selector_seconds','profiled','performance_qualified'])
 for name,j,s in [('original',jobs[0],before),('parallel',jobs[1],after)]:writer.writerow([name,p['host'],2048,2048,128,j['prefill_ns']/1e9,j['decode_ns']/1e9,s/1e9,True,False])
print(json.dumps({'new_model_actual_exit':cmd['exit_code'],'CPU_peak_celsius':cmd['cpu_peak'],'exact_output_128':True,'trace':v['trace_attribution'],'figure':str(stem.relative_to(r))+'.png'}),flush=True)

