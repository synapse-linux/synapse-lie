# SPDX-License-Identifier: MIT
"""Replay the frozen reader and compare isolated arithmetic with actual R473."""
import gzip,hashlib,importlib.util,json,struct
from pathlib import Path,PurePosixPath
import numpy as np
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r473-attention-gate-diagnostic'
load=lambda p:json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=load(H/'window-plan.json');r=H/p['label'];v=load(H/'verification.json');strong=load(r/'strong-closure.json')
assert v['passed']and v['external_passed']and v['actual_launch_exit']==0
for n,want in strong['artifact_hashes'].items():assert sha(R/p['local_inputs'][n]if n=='fixture'else r/n)==want,n
spec=importlib.util.spec_from_file_location('replay',r/'review.py');review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
# Read-only path translation: retained argv remain the original remote strings.
# The collector omits the executable; bind its unchanged local SHA, never edit
# the qualified receipt/argv or execute a copied binary just to replay the reader.
class ReplayPath:
 def __init__(self,physical,logical):self.physical,self.logical=physical,logical
 def __truediv__(self,name):
  physical=self.physical/name
  if self.physical==r and name=='fixture':physical=R/p['local_inputs']['fixture']
  return ReplayPath(physical,self.logical/name)
 def __fspath__(self):return str(self.physical)
 def __str__(self):return str(self.logical)
 def read_bytes(self):return self.physical.read_bytes()
 def read_text(self):return self.physical.read_text()
replayed=review.check(ReplayPath(r,PurePosixPath('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']),sha(H/'window-plan.json'))
encoded=(json.dumps(replayed,indent=2)+'\n').encode();assert encoded==(r/'independent-review.json').read_bytes()
(H/'independent-replay.json').write_bytes(encoded)
spec=importlib.util.spec_from_file_location('arithmetic',r/'review-attention-wmma-arithmetic.py');arithmetic=importlib.util.module_from_spec(spec);spec.loader.exec_module(arithmetic)
weights,inputs,decoded,partials,scalar=arithmetic.read((r/'arithmetic.bin').read_bytes())
prior=load(P/'window-plan.json');prior_run=P/prior['label']
prior_strong=load(prior_run/'strong-closure.json')
for name in ['arrays.bin.gz','literal-reference.bin']:
 assert sha(prior_run/name)==prior_strong['artifact_hashes'][name]
spec=importlib.util.spec_from_file_location('native',prior_run/'review-attention-fixed-shape.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
case=native.CASES[0]
with gzip.open(prior_run/'arrays.bin.gz','rb')as f:
 assert native.read_exact(f,8)==b'LIEAQF02'
 assert struct.unpack('<8Q',native.read_exact(f,64))==(*case,0,*native.shape(case)[1:],32)
 a,b=native.read_arrays(f,case),native.read_arrays(f,case);assert not f.read(1)
assert all(np.array_equal(x,y)for x,y in zip(a,b,strict=True))
gate=a[1][32:-32].view('<f4').reshape(24,1025,256)
saved=gate[0,:16,:16].copy()
equal=partials[-1].view('<u4')==saved.view('<u4')
literal=native.literal_reference(prior_run/'literal-reference.bin')
expected=np.ldexp(literal[0,0][np.arange(16)%3,1,:16].astype('<f4'),-19)
assert np.array_equal(scalar.view('<u4'),expected.view('<u4'))
out=dict(passed=True,CPU_analysis_only=True,GPU_used_by_analysis=False,
 original_GPU_diagnostic_passed=True,original_model_inference=False,
 numerical_qualification_claimed=False,performance_assessed=False,
 collected_hashes_verified=len(strong['artifact_hashes']),frozen_review_replay_byte_identical=True,
 replay_read_only_remote_path_mapping=True,retained_argv_modified=False,
 saved_native_full_operator_values=256,
 isolated_WMMA_native_identical_values=int(np.count_nonzero(equal)),
 isolated_WMMA_native_different_values=int(np.count_nonzero(~equal)),
 isolated_scalar_literal_values_exact=True,
 first_original_R473_witness=dict(token=0,projection_row=257,
  native_bits=int(saved[0,1].view('<u4')),isolated_WMMA_bits=int(partials[-1,0,1].view('<u4')),
  scalar_bits=int(scalar[0,1].view('<u4'))),
 arithmetic_stage_discriminator=replayed['component']['first_WMMA_difference'],
 native_error_reproduced_in_isolated_WMMA=bool(np.all(equal)),
 scope='One actual original-format 16x16 tile,all160K16 checkpoints; not all7full cases, not an accuracy tolerance or speed result',
 normal_default_changed=False,MTP_optimization_paused=True,future_grant=False)
with(H/'native-witness-analysis.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out))
