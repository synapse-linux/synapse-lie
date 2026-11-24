# SPDX-License-Identifier: MIT
"""Retain immutable prepared/admission evidence, excluding live launcher logs."""
import hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()
assert read(H/'method-checks.json')['passed']and read(H/'freeze-controls.json')['passed']
for name,digest in p['source_sha256'].items():assert sha(R/name)==digest,name
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
for name,digest in p['analysis_source_sha256'].items():assert sha(R/name)==digest,name
publication=read(H/'scope-publication.json');assert publication['passed']and not publication['completed_model_result']
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
assert sha(D/'ATTENTION-QK-TAGGED-MODEL256K-R715-PLAN.md')==publication['report_sha256']
assert sha(R/'docs/development/validation/qwen-attention-qk-tagged-model256k-r715-scope-2026-11-01.json')==publication['validation_sha256']
limit=4*1024*1024;paths=[];omitted=[];wrappers=[]
for path in sorted(H.rglob('*')):
 if not path.is_file()or path.is_symlink():continue
 if path.name in ['scope-retention.json','scope-commit-paths.json']or path.name.endswith('.raw.json')or '__pycache__'in path.parts:continue
 if any('retention-thermal'in part for part in path.parts):continue
 if path.name.startswith(('actual-window-',p['label']+'-')):
  omitted.append(dict(path=str(path.relative_to(R)),reason='live_launcher_or_remote_journal',deleted=False));continue
 size=path.stat().st_size
 if path.suffix in ['.o','.a','.hsaco','.so','.bin','.gz','.zst','.tar','.pyc']or size>limit:
  omitted.append(dict(path=str(path.relative_to(R)),reason='binary_archive_or_large_text',bytes=size,sha256=sha(path),deleted=False));continue
 raw=path.read_bytes()
 try:text=raw.decode('utf-8');assert '\0'not in text
 except(UnicodeError,AssertionError):omitted.append(dict(path=str(path.relative_to(R)),reason='non_text',deleted=False));continue
 check=subprocess.run(['git','diff','--no-index','--check','/dev/null',str(path)],cwd=R,capture_output=True)
 assert check.returncode in (0,1,2,3)and not check.stderr
 if check.stdout:
  target=path.with_name(path.name+'.raw.json');digest=hashlib.sha256(raw).hexdigest()
  target.write_text(json.dumps(dict(schema='lie.frozen-text.v1',original_path=str(path.relative_to(R)),sha256=digest,utf8=text,unchanged_frozen_source=True),indent=2)+'\n')
  assert read(target)['utf8'].encode()==raw;wrappers.append(dict(original=str(path.relative_to(R)),sha256=digest,wrapper=str(target.relative_to(R))));paths.append(str(target.relative_to(R)))
 else:paths.append(str(path.relative_to(R)))
record=dict(passed=True,GPU_work_started=True,scope_retention_only=True,model_result_complete=False,
 immutable_prepared_and_admission_artifacts_retained=True,live_logs_not_staged=True,
 raw_deleted=False,original_bytes_unchanged=True,lossless_wrappers=wrappers,excluded=omitted,
 plan_sha256=sha(H/'window-plan.json'),future_grant=False)
(H/'scope-retention.json').write_text(json.dumps(record,indent=2)+'\n');paths.append(str((H/'scope-retention.json').relative_to(R)))
(H/'scope-commit-paths.json').write_text(json.dumps(sorted(set(paths)),indent=2)+'\n')
print(json.dumps(dict(passed=True,immutable_paths=len(paths),text_bytes=sum((R/p).stat().st_size for p in paths),model_results_complete=False)))
