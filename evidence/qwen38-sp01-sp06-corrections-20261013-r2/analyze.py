#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review collected correction trials; never treats CPU or trace time as throughput."""
import hashlib,json,re,statistics,subprocess
from pathlib import Path
out=Path(__file__).resolve().parent
remote=out/'remote'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
window=json.loads((remote/'window-result.json').read_text())
assert window['exit_code']==0,window
for stage in ['build','operator','resource','baseline','candidate']:
 assert window[stage+'_exit']==0,stage
 result=json.loads((remote/(stage+'-window')/'result.json').read_text())
 assert result['exit_code']==0 and result['container_removed'],stage
for name,expected in window['outputs'].items():
 assert sha(remote/name)==expected['sha256'],name
closure=json.loads((out/'postflight.json').read_text())
assert closure['release_confirmed'] and len(closure['scans'])==2
arms={}
arm_tokens={}
for arm in ['baseline','candidate']:
 rows=[json.loads(line) for line in (remote/(arm+'-all-features-8k.jsonl')).read_text().splitlines()]
 plan=next(r for r in rows if r['event']=='plan')
 trials=[r for r in rows if r['event']=='trial']
 assert len(trials)==3
 for r in trials:
  assert r['prompt_tokens']==8192 and r['output_tokens']==256 and len(r['tokens'])==256
  assert r['context']==262144 and r['chunk']==2048 and r['kv_bits']==8 and r['sessions']==1
  assert abs(r['prefill_tps']-8192/r['prefill_s'])<1e-5
  assert abs(r['decode_tps']-255/r['decode_s'])<1e-5
  for k in ['shared_experts','gdn_projection','qsa_projection']:assert r[k]=='both'
  assert r['expert_decode']=='grouped' and r['ple_read_ahead'] and r['io_workers']==64
  assert r['host_submission_threads']==1 and r['execution_profile']['overflow_calls']==0
  for k in ['packed_gate_up_prefill','packed_down_prefill']:
   assert r['execution_profile'][k]['direct_enqueues']==192
 assert not plan['mtp'] and plan['packed_expert_decode']=='both'
 summaries=[{k:r[k] for k in ['index','prefill_s','prefill_tps','ttft_s','decode_s','decode_tps']} for r in trials]
 arms[arm]={'plan':plan,'trials':summaries,'median':{k:statistics.median(r[k] for r in trials) for k in ['prefill_tps','decode_tps','prefill_s','decode_s','ttft_s']},'token_sha256':[hashlib.sha256(json.dumps(r['tokens'],separators=(',',':')).encode()).hexdigest() for r in trials],'all_trial_tokens_identical':all(r['tokens']==trials[0]['tokens'] for r in trials),'profiles':[r['execution_profile'] for r in trials]}
 assert arms[arm]['all_trial_tokens_identical']
 arm_tokens[arm]=trials[0]['tokens']
 observations=[json.loads(line) for line in (remote/(arm+'-window')/'observations.jsonl').read_text().splitlines()]
 arms[arm]['observed_peak_cuda_process_mib']=max(float(c['memory_mib']) for o in observations for c in o.get('clients',[]) if c.get('owned') and str(c.get('memory_mib','')).isdigit())
 arms[arm]['max_gpu_c']=max(o['gpu_c'] for o in observations)
 arms[arm]['max_fan_step']=max(o.get('fan',{}).get('level',0) for o in observations)
 assert not any(o.get('violations') for o in observations)
 for profile in arms[arm]['profiles']:
  assert profile['packed_expert_bytes']==36616273920
  assert profile['fp8']['budget_denials']==0 and profile['fp8']['stage_failures']==0
  for n,calls in [(16384,144),(13952,48)]:
   joint=[d for d in profile['dense'] if d['phase']=='prefill' and d['n']==n and d['k']==2560]
   assert len(joint)==1 and joint[0]['direct_enqueues']==calls
   assert joint[0]['path']==('fp8_prefill' if arm=='candidate' else 'q8_prefill')
  assert profile['fp8']['cache_hits']==(336 if arm=='candidate' else 144)
  assert all(d['path']!='fp8_prefill' for d in profile['dense'] if d['phase']=='decode')
assert arms['candidate']['plan']['packed_resident_mask']==3
assert arms['candidate']['plan']['replaced_raw_expert_bytes']==36616273920
resources={}
old=out.parent/'qwen38-sp01-sp06-integrated-20261013-r1/remote/resource-usage.txt'
for arm,path in [('baseline',old),('candidate',remote/'resource-usage.txt')]:
 lines=path.read_text().splitlines();matches=[]
 for i,line in enumerate(lines[:-1]):
  if 'Function ' in line and ('qwen4exp_decode' in line or 'qwen4exp_q2_expert_mm_grouped_register_prefill' in line or 'qwen4exp_iq2_gate_up_grouped_register_prefill' in line):
   symbol=line.split('Function ',1)[1].strip().rstrip(':')
   name=subprocess.check_output(['c++filt',symbol],text=True).strip()
   numbers=dict((k,int(v)) for k,v in re.findall(r'(REG|STACK|SHARED|LOCAL):(\d+)',lines[i+1]))
   matches.append({'kernel':name,'resources':numbers})
 resources[arm]=matches
analysis={'schema':'synapse-lie.sp01-sp06-corrections-review.v1','scope':'end-to-end all-feature 8K comparison; expanded lossy FP8 prefill coverage may change routes; no isolated TG claim','arms':arms,'percent_change':{k:(arms['candidate']['median'][k]/arms['baseline']['median'][k]-1)*100 for k in ['prefill_tps','decode_tps']},'paired_tokens_match':[a==b for a,b in zip(arms['baseline']['token_sha256'],arms['candidate']['token_sha256'])],'resources':resources,'window_exit':window['exit_code'],'closure':closure,'source_manifest_sha256':sha(out/'source-manifest.json'),'source_archive_sha256':json.loads((out/'plan.json').read_text())['source_archive_sha256']}
analysis['first_output_divergence']=next((i for i,(a,b) in enumerate(zip(arm_tokens['baseline'],arm_tokens['candidate'])) if a!=b),None)
analysis['avoided_raw_gpu_bytes']=36616273920
analysis['observed_peak_reduction_mib']=arms['baseline']['observed_peak_cuda_process_mib']-arms['candidate']['observed_peak_cuda_process_mib']
(out/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
files=[p for p in remote.rglob('*') if p.is_file()]
(out/'collection-manifest.json').write_text(json.dumps({'files':[{'path':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]},indent=2)+'\n')
print(json.dumps({'median':{k:v['median'] for k,v in arms.items()},'percent_change':analysis['percent_change'],'paired_tokens_match':analysis['paired_tokens_match'],'files_verified':len(files)},indent=2))
