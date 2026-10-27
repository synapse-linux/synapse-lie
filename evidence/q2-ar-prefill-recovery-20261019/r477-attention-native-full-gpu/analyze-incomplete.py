# SPDX-License-Identifier: MIT
"""Read all retained completed pairs; never accept an incomplete full window."""
import gzip,hashlib,importlib.util,json,math,struct
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
load=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=load(H/'window-plan.json');r=H/p['label'];v=load(H/'verification.json');strong=load(r/'strong-closure.json')
assert not v['passed']and v['external_passed']and v['actual_launch_exit']==1
for n,w in strong['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='fixture'else r/n)==w,n
spec=importlib.util.spec_from_file_location('reader',r/'review-attention-fixed-shape.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
ref=m.literal_reference(r/'literal-reference.bin');records=[json.loads(s)for s in(r/'fixture.jsonl').read_text().splitlines()if s.startswith('{')]
numeric=[s for s in records if s.get('numerics')];timings=[s for s in records if s.get('timing')]
assert len(numeric)==12 and len(timings)==72 and records[-1]['passed']is False
assert(r/'fixture.stderr').read_text()=='Attention qualifier: Attention borrowed binding\n'
checked=[]
with gzip.open(r/'arrays.bin.gz','rb')as f:
 assert m.read_exact(f,8)==b'LIEAQF02'
 for index,case in enumerate(m.CASES[:-1]):
  old=old_input=None
  for epoch in range(2):
   assert struct.unpack('<8Q',m.read_exact(f,64))==(*case,epoch,*m.shape(case)[1:],32)
   a,b=m.read_arrays(f,case),m.read_arrays(f,case)
   values=m.check_arrays(a,b,ref,case,epoch);row=numeric[index*2+epoch]
   m.numerical_contract(row)
   assert[row[k]for k in ['rows','position','bank','rope','epoch']]==[*case,epoch]
   assert row['native_candidate_bits_equal']and row['immutable_inputs_checked']
   for key,value in values.items():
    if key.endswith('_error'):assert math.isclose(value,row[key],rel_tol=1e-8,abs_tol=1e-10),key
    else:assert value==row[key],key
   m.changed_input(old,values['gate_sha256'],old_input,row['input_sha256'],epoch)
   old,old_input=values['gate_sha256'],row['input_sha256']
   checked.append(dict(rows=case[0],epoch=epoch,**values));del a,b
 assert not f.read(1)
try:m.review(r/'arrays.bin.gz',r/'fixture.jsonl',r/'literal-reference.bin',r/'component.json',r)
except ValueError as error:assert str(error)=='Qualifier completion'
else:raise AssertionError('Incomplete window accepted')
for role in ['parent','candidate']:assert(r/('loaded-'+role+'-storage.hsaco')).read_bytes()==(r/('expected-'+role+'.hsaco')).read_bytes()
out=dict(passed=True,analysis_only=True,original_full_window_passed=False,
 complete_full_qualification_refused=True,model_inference=False,quality_assessed=False,
 performance_assessed=False,artifact_hashes_verified=22,completed_cases=6,planned_cases=7,
 saved_pairs_independently_checked=12,planned_pairs=14,all_saved_output_bits_and_guards_checked=True,
 loaded_images_verified=True,retained_timing_records=72,planned_timing_records=84,
 missing_case=list(m.CASES[-1]),failure='Fixture counted three post-tail canary rows as logical KV capacity',
 release_still_failed=True,external_retirement_passed=True,numerics=checked,future_grant=False)
with(H/'incomplete-analysis.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in out.items()if k!='numerics'}))
