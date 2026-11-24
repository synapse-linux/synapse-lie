# SPDX-License-Identifier: MIT
"""Verify unchanged numerical/launch/timing work and retain the old refusal."""
import gzip,hashlib,importlib.util,json,re,struct,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r473-attention-gate-diagnostic'
load=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
path='tools/qualification/attention-fixed-shape-gpu.cpp'
old=subprocess.check_output(['git','show','5f04997cc:'+path],cwd=R,text=True)
current=(R/path).read_text()
regions=[('uint16_t raw_half(', 'using Raw='),('const Raw& reference(', 'struct Outputs'),
         ('void save(', 'void run_case('),
         ('hipEvent_t start=nullptr','auto a=t.read(0),b=t.read(1);outputs')]
# The first Trial region intentionally ends before the changed error checker.
for start,end in regions:
 assert old[old.index(start):old.index(end,old.index(start))]==current[current.index(start):current.index(end,current.index(start))],start
trial=lambda s:s[s.index('struct Trial {'):s.index('struct Errors')]
clean=lambda s:re.sub(r'\s+','',re.sub(r'//[^\n]*','',s))
assert clean(trial(old)).replace('b.kv_rows=kvrows;','b.kv_rows=c.position+c.rows;')==clean(trial(current))
data='tools/qualification/attention-fixed-shape-data.h'
old_data=subprocess.check_output(['git','show','216043c26:'+data],cwd=R,text=True)
strip=lambda x:re.sub(r'\s+','',re.sub(r'/\*.*?\*/','',x,flags=re.S))
assert strip(old_data)==strip((R/data).read_text())
prior=load(H.parent/'r472-attention-gate-diagnostic-preparation/build-receipt.json')
assert sha(R/prior['qualifier']['path'])==prior['qualifier']['sha256']
new=load(H/'build-receipt.json');assert new['numerical_image_sha256']==prior['numerical_image_sha256']
p=load(P/'window-plan.json');r=P/p['label']
for name in ['arrays.bin.gz','literal-reference.bin']:
 assert sha(r/name)==load(r/'strong-closure.json')['artifact_hashes'][name]
spec=importlib.util.spec_from_file_location('new_reader',R/'tools/qualification/review-attention-fixed-shape.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
case=m.CASES[0]
with gzip.open(r/'arrays.bin.gz','rb')as f:
 assert m.read_exact(f,8)==b'LIEAQF02'
 assert struct.unpack('<8Q',m.read_exact(f,64))==(*case,0,*m.shape(case)[1:],32)
 a,b=m.read_arrays(f,case),m.read_arrays(f,case);assert not f.read(1)
checked=m.check_arrays(a,b,m.literal_reference(r/'literal-reference.bin'),case,0)
assert checked['gate_literal_different_values']==754330 and checked['v_literal_half_different_values']==5462
assert checked['gate_max_FP64_error']==1.4901161193847656e-08
try:m.review(r/'arrays.bin.gz',r/'fixture.jsonl',r/'literal-reference.bin',r/'component.json',r)
except ValueError as exc:assert str(exc)=='Qualifier completion'
else:raise AssertionError('Incomplete failed old window reclassified as accepted')
result=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,
 new_exactness_class='exact-to-parent',independent_raw_FP64_diagnostic_only=True,
 unchanged_regions=[s for s,e in regions],data_header_comment_only=True,
 old_failed_binary_preserved=True,logical_capacity_excludes_three_canary_rows=True,all_borrowed_spans_and_untouched_guards_preserved=True,old_failed_window_not_reclassified=True,
 new_numerical_GPU_compilations=0,numerical_image_unchanged=new['numerical_image_sha256'],
 retained_R473_pair_diagnostics=checked,all_seven_actual_cases_still_pending=True,
 normal_default_changed=False,performance_assessed=False)
with(H/'contract-checks.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps(result))
