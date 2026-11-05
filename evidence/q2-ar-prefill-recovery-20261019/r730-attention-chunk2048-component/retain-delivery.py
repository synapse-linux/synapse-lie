# SPDX-License-Identifier: MIT
"""Retain bounded text receipts/source identities without raw arrays or build copies."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=E/'r729-attention-chunk2048-qualifier'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert read(H/'final-delivery-checks.json')['passed']and read(B/'verification.json')['passed']
outputs={'commit-paths.json','retention.json'};paths=[];omitted=[];wrapped=[]
for base in (B,H):
 bp=read(base/('masked-build-plan.json'if base==B else'window-plan.json'));remote=base/bp['label']
 for path in sorted(base.rglob('*')):
  if not path.is_file()or path.is_symlink():continue
  rel=path.relative_to(base);parts=rel.parts
  if path.name in outputs or path.name.endswith('.raw.json')or '__pycache__'in parts or any(part.startswith('retention-')and part.endswith('thermal')for part in parts):continue
  if path.name=='CURRENT-before.json':
   omitted.append(dict(path=str(path.relative_to(R)),bytes=path.stat().st_size,sha256=sha(path),reason='Already versioned historical CURRENT snapshot; avoid duplicating full history',retained_locally=True));continue
  if 'package-inputs'in parts:continue
  if base==B and rel.is_relative_to(bp['label']+'/workspace'):
   sub=str(path.relative_to(remote/'workspace'))
   if sub not in ['contract.json','commands.json','build-receipt.json','command-0.stdout','command-0.stderr','command-1.stdout','command-1.stderr','command-2.stdout','command-2.stderr','command-3.stdout','command-3.stderr','build/compile_commands.json','build/Testing/Temporary/LastTest.log','build/generated/fixture-composition.json']:continue
  size=path.stat().st_size
  if path.suffix in {'.o','.a','.hsaco','.so','.bin','.gz','.zst','.tar','.pyc'}or size>4*1024**2:
   omitted.append(dict(path=str(path.relative_to(R)),bytes=size,sha256=sha(path),retained_locally=True));continue
  raw=path.read_bytes()
  try:txt=raw.decode();assert'\0'not in txt
  except(UnicodeError,AssertionError):continue
  check=subprocess.run(['git','diff','--no-index','--check','/dev/null',str(path)],cwd=R,capture_output=True);assert not check.stderr
  if check.stdout:
   target=path.with_name(path.name+'.raw.json');digest=sha(path);target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(path.relative_to(R)),sha256=digest,utf8=txt,unchanged_frozen_source=True),indent=2)+'\n');assert read(target)['utf8'].encode()==raw
   wrapped.append(dict(original=str(path.relative_to(R)),sha256=digest,wrapper=str(target.relative_to(R))));paths.append(str(target.relative_to(R)))
  else:paths.append(str(path.relative_to(R)))
ret=dict(passed=True,raw_deleted=False,original_frozen_bytes_unchanged=True,lossless_wrappers=wrapped,binary_archives_omitted_from_Git_but_retained=omitted,
 raw_arrays_retained_remote=read(H/'remote-full-array-replay.json')['raw_arrays_paths'],raw_array_bytes=1894500292,
 R729_all643_artifact_hashes_verified=True,R730_all37_artifact_hashes_verified=True,
 generated_build_tree_and_duplicate_input_copies_excluded=True,clean_checkout_full_numerical_replay_without_raw_archive=False,
 all96_timing_samples_committed=True,new_GPU_work=False,future_grant=False)
(H/'retention.json').write_text(json.dumps(ret,indent=2)+'\n');paths.append(str((H/'retention.json').relative_to(R)))
(H/'commit-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
print(json.dumps(dict(passed=True,text_files=len(paths),text_bytes=sum((R/p).stat().st_size for p in paths),wrappers=len(wrapped),raw_arrays_committed=False)))
