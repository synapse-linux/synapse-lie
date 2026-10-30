# SPDX-License-Identifier: MIT
"""Exercise the actual report arithmetic/CSV on closed,hash-verified768samples."""
import copy,csv,hashlib,json,math,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=(H/'analyze-result.py').read_text();start=source.index('samples=[];metrics={}');end=source.index("for profile in review['profiles']:")
body=source[start:end];assert source.count('samples=[];metrics={}')==1
# This CPU fixture exercises only arithmetic/CSV. The original full model
# module oracle remains unchanged in the actual postprocessor and is separately
# required by the live frozen GPU reviewer. Historical SSM metadata is not a
# fabricated Q2 module witness.
guard=" assert run['policy']['actual_image_roles']==['parent','candidate'] and run['policy']['private_OFF_module_residency_proven']\n"
assert body.count(guard)==1
body=body.replace(guard,'')
old=E/'r623-ssm-lds-colour-model256k';p=read(old/'window-plan.json');root=old/p['label'];strong=read(root/'strong-closure.json');file=root/'independent-review.json';assert sha(file)==strong['artifact_hashes'][file.name]
review=read(file);assert review['passed'] and len(review['points'])==128
runs=review['runs'];assert len(runs)==6
with tempfile.TemporaryDirectory()as d:
 target=Path(d)
 def execute(data):
  ns=dict(runs=data,review=review,p=p,H=target,csv=csv,math=math)
  exec(compile(body,'<actual-postprocessor-metrics>','exec'),ns)
  return ns
 result=execute(copy.deepcopy(runs))
 data=(target/'samples.csv').read_bytes();assert data.count(b'\n')==769 and b'\r'not in data
 with (target/'samples.csv').open()as f:rows=list(csv.DictReader(f))
 assert len(rows)==768 and sum(x['measured']=='True'for x in rows)==512 and sum(x['warmup']=='True'for x in rows)==256
 assert len({(x['case'],int(x['context']))for x in rows})==768
 assert [x['context']for x in result['points']]==p['depths']
 for row in rows:
  run=next(x for x in runs if x['case']==row['case']);point=next(x for x in run['points']if x['context']==int(row['context']))
  assert int(row['prefill_ns'])==point['prefill_ns'] and int(row['decode_ns'])==point['decode_ns']
  assert math.isclose(float(row['PP']),point['pp_tps'],abs_tol=1e-10) and math.isclose(float(row['AR']),point['tg_tps'],abs_tol=1e-10)
 for row,expected in zip(result['points'],review['points']):
  for arm in ['control','candidate']:
   for metric in ['PP','AR']:assert math.isclose(row[arm][metric],expected[arm][metric],abs_tol=1e-10)
 assert len(result['context_orders'])==128 and len(result['pairs'])==2
 controls=[]
 for kind in ['missing-frontier','duplicate-frontier','zero-time','negative-time','boolean-time','float-time','nonfinite-time']:
  damaged=copy.deepcopy(runs)
  if kind=='missing-frontier':damaged[0]['points'].pop()
  elif kind=='duplicate-frontier':damaged[0]['points'][1]['context']=2048
  elif kind=='zero-time':damaged[2]['points'][0]['prefill_ns']=0
  elif kind=='negative-time':damaged[2]['points'][0]['decode_ns']=-1
  elif kind=='boolean-time':damaged[2]['points'][0]['prefill_ns']=True
  elif kind=='float-time':damaged[2]['points'][0]['prefill_ns']=1.0
  elif kind=='nonfinite-time':damaged[2]['points'][0]['prefill_ns']=float('inf')
  elif kind=='wrong-arm':damaged[0]['candidate']=True
  elif kind=='wrong-warmup':damaged[0]['predeclared_process_warmup']=False
  elif kind=='wrong-measured':damaged[0]['performance_assessed']=True
  elif kind=='reordered-cases':damaged.reverse()
  elif kind=='duplicate-case':damaged[3]['case']='control-a'
  try:execute(damaged)
  except (AssertionError,ValueError,TypeError,ZeroDivisionError,StopIteration):controls.append(kind)
  else:raise AssertionError('Corrupted report input accepted: '+kind)
 record=dict(passed=True,GPU_used=False,postprocessing_only=True,actual_postprocessor_sha256=sha(H/'analyze-result.py'),reference_frozen_review_sha256=sha(file),actual_historical_samples_checked=768,scope='Exact metric arithmetic/CSV; excludes startup and GPU-module policy gates,which remain unchanged and independently required',matched_cells_checked=128,all_CSV_rows_recomputed_from_saved_raw_points=True,CSV_LF_line_count=769,negative_controls=controls,historical_timings_reused_as_current_results=False,new_R636_performance_result=False)
 (H/'postprocess-CPU-controls.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
