# SPDX-License-Identifier: MIT
from pathlib import Path
import csv,hashlib,json,shutil
base=Path('evidence/dgx-attention-layout-model-r1');col=base/'collected';proof=col/'evidence/attention-layout-model-r1'
out=Path('docs/benchmarks/2026-10-03/dgx-attention-layout');out.mkdir(parents=True,exist_ok=False)
measurements=[];compact=[]
for variant in ['baseline','candidate','profile']:
 name=variant+'-8192';raw=(proof/(name+'.jsonl')).read_bytes();rows=[json.loads(x) for x in raw.splitlines()];by={x['event']:x for x in rows};r=by['request'];run=by['run'];plan=by['plan'];ids=by['input']['ids']
 pp=r['prefill_to_sample_ns']/1e9;tg=(r['last_output_ns']-r['ttft_ns'])/1e9
 m={'variant':variant,'profiler':variant=='profile','prompt_tokens':8192,'output_tokens':r['outputs'],'load_s':run['load_ns']/1e9,'setup_s':run['setup_ns']/1e9,'prefill_to_sample_s':pp,'prefill_tokens_s':8192/pp,'decode_s':tg,'decode_intervals':r['outputs']-1,'decode_tokens_s':(r['outputs']-1)/tg,'generation_s':run['generation_ns']/1e9,'session_device_bytes':plan['session_device_bytes'],'accounted_bytes':plan['accounted_bytes']}
 measurements.append(m);compact.append({'name':name,'raw_jsonl_sha256':hashlib.sha256(raw).hexdigest(),'prompt_sha256_i32_le':hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in ids)).hexdigest(),'records':[x for x in rows if x['event']!='input'],'derived':m})
with (out/'measurements.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(measurements[0]),lineterminator="\n");w.writeheader();w.writerows(measurements)
(out/'measurements.json').write_text(json.dumps(compact,indent=2)+'\n')
post=json.loads((proof/'postflight.json').read_text());terminal=json.loads((proof/'result.json').read_text());comparison=json.loads((proof/'comparison-8192.json').read_text())
checks=[]
for campaign in ['profiler-owner-r1','engine-profile-r1','engine-profile-r2','attention-layout-r2','attention-layout-r3']:
 for f in sorted((col/'evidence'/campaign).glob('*/result.json')):
  x=json.loads(f.read_text());checks.append({'campaign':campaign,'arm':f.parent.name,'exit_code':x['exit_code'],'child_exit_code':x.get('child_exit_code'),'reason':x.get('reason'),'argv':x['argv']})
receipt={'status':'ORIGINAL_8K_ATTENTION_LAYOUT_PASS','host':'192.168.5.158','model':'Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP','model_revision':'dadefa8066e3be900a0d148d0f5a2f4eb1cf6534','tensorfold_pin':'191188075bca56a7c71074a79375eb4c1cb22e1c','scope':'C1, capacity262144, chunk2048, int8 KV, greedy output32, repetitive physical token workload. One unprofiled observation per version and separate candidate CUDA trace. No context-quality or repeated performance qualification.','baseline_sha256':terminal['baseline_sha256'],'candidate_sha256':terminal['executable_sha256'],'window_exit_code':terminal['exit_code'],'reference_restored':terminal['restored'],'reference_configuration_preserved':post['container_configuration_preserved'],'reference_after':terminal['reference_after'],'lease':post['lease'],'lease_free':post['lease_free'],'owned_processes':post['owned_processes'],'postflight_ns':post['time_ns'],'collection':json.loads((base/'collection-verified.json').read_text()),'verified_capsules':post['verified_capsules'],'native_checks':checks,'comparison':comparison,'model_metadata':post['model_metadata'],'retained_failures':['Initial profiler window exit125: profiler moves inference into a new process group. Opt-in pidfd ancestry tracking is independently tested before retry.','layout-r1 controller exit1 before build: allowlist omitted two already qualified comment-only header edits.','layout-r2 link exit1: baseline build did not contain the attention fixture objects. Built those unchanged fixtures in r3; reused the successfully compiled candidate kernel.']}
assert terminal['exit_code']==0 and terminal['restored'] and comparison['output_ids_equal']
(out/'verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
for src,name in [(col/'evidence/engine-profile-r2/profile-phases.json','baseline-profile.json'),(proof/'profile-phases.json','candidate-profile.json'),(base/'window.py','model-window.py')]:shutil.copyfile(src,out/name)
print(json.dumps(measurements,indent=2))
