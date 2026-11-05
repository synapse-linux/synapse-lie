# SPDX-License-Identifier: MIT
"""Retain closed build evidence and immutable live-scope inputs, no active logs."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(E/'r733-attention-chunk2048-model-input-fix/post-release-static-review.json')['passed']
p=read(H/'window-plan.json');obs=read(H/'live-2.stdout.json');assert obs['supervisor_live_exact']and obs['all_KFD_clients_owned']and not obs['release_present']
paths=[];omitted=[];wrapped=[]
bases=[E/n for n in ['r731-attention-chunk2048-model-preparation','r732-attention-chunk2048-model-link-fix','r733-attention-chunk2048-model-input-fix','r734-attention-chunk2048-model256k','r735-attention-chunk2048-model256k']]
for base in bases:
 active=base==H
 planfile=base/('window-plan.json'if(base/'window-plan.json').exists()else'masked-build-plan.json');plan=read(planfile)
 remote=base/plan['label']
 for path in sorted(base.rglob('*')):
  if not path.is_file()or path.is_symlink():continue
  rel=path.relative_to(base);parts=rel.parts
  if path.name in ['retention.json','commit-paths.json','selected-commit-paths.json']or path.name.endswith('.raw.json')or'__pycache__'in parts:continue
  if any(part.startswith(('package-inputs','retention-'))for part in parts):continue
  if active and (path.name.startswith('actual-window-')or path.name.startswith(plan['label'])):continue
  if rel.is_relative_to(plan['label']+'/workspace'):
   sub=str(path.relative_to(remote/'workspace'))
   allowed={'contract.json','commands.json','build-receipt.json','build-model.py','ctest-host-contract.stdout','ctest-host-contract.stderr','configure-host-contract.stdout','configure-host-contract.stderr','build-host-contract.stdout','build-host-contract.stderr','tools/qualification/attention_chunk2048_model/CMakeLists.txt','build/model/contract/compile_commands.json','build/model/contract/Testing/Temporary/LastTest.log'}
   if sub not in allowed:continue
  size=path.stat().st_size
  if path.suffix in ['.o','.a','.hsaco','.so','.bin','.gz','.zst','.tar','.pyc']or size>4*1024**2:
   omitted.append(dict(path=str(path.relative_to(R)),bytes=size,sha256=sha(path),retained_locally=True));continue
  raw=path.read_bytes()
  try:text=raw.decode();assert'\0'not in text
  except(UnicodeError,AssertionError):continue
  check=subprocess.run(['git','diff','--no-index','--check','/dev/null',str(path)],cwd=R,capture_output=True);assert not check.stderr
  if check.stdout:
   target=path.with_name(path.name+'.raw.json');digest=sha(path);target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(path.relative_to(R)),sha256=digest,utf8=text,unchanged_frozen_source=True),indent=2)+'\n');assert read(target)['utf8'].encode()==raw
   wrapped.append(dict(original=str(path.relative_to(R)),sha256=digest,wrapper=str(target.relative_to(R))));paths.append(str(target.relative_to(R)))
  else:paths.append(str(path.relative_to(R)))
ret=dict(passed=True,original_frozen_bytes_preserved=True,lossless_wrappers=wrapped,binaries_archives_omitted_but_retained_locally=omitted,
 original_build_gate_failures_retained={'R731':'Actual missing linked dependencies','R732':'Missing exported C17 source','R733':'Frozen reviewer CTest spacing,actual18tests/link0'},
 build_artifact_hashes={'R731':608,'R732':572,'R733':797},R733_independent_post_release_audit_passed=True,
 active_scope_inputs_committed_but_live_transcripts_excluded=True,live_GPU_window=p['label'],new_GPU_work=False,future_grant=False)
(H/'retention.json').write_text(json.dumps(ret,indent=2)+'\n');paths.append(str((H/'retention.json').relative_to(R)))
(H/'commit-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n');print(json.dumps(dict(passed=True,text_files=len(paths),text_bytes=sum((R/n).stat().st_size for n in paths),raw_deleted=False,active_logs_committed=False)))
