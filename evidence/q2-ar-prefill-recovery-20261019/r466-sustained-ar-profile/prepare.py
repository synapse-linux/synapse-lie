# SPDX-License-Identifier: MIT
"""Keep the frozen14-file transport and inline its exact interval helpers."""
import ast,hashlib,json,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];OLD=H.parent/'r465-sustained-ar-profile'
NATIVE=H.parent/'r463-hc-fixed-surface-model256k'
load=lambda f:json.loads(Path(f).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not(H/'method-draft.json').exists()
for f in OLD.glob('*.py'):
 if f.name not in ['prepare.py','retained-profile-review.py']:shutil.copyfile(f,H/f.name)
for n in ['reference-frontiers.json','created-storage.json','binding.json','expected-parent.hsaco','expected-candidate.hsaco']:
 shutil.copyfile(OLD/n,H/n)
old=(NATIVE/'profile-review.py').read_text();tree=ast.parse(old)
names=['sha','totals','duration_map','geometry','compare_profiles']
helpers='\n\n'.join(ast.get_source_segment(old,next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==name)).replace('def compare_profiles(', 'def compare_prefill_profiles(')for name in names)
source=(H/'profile-review.py').read_text();start=source.index('spec = importlib.util.');end=source.index('\n\ndef geometry_counts(')
source=source[:start]+'import hashlib\n\n'+helpers+source[end:]
source=source.replace('import importlib.util\n','').replace('T.compare_profiles(control, candidate)','compare_prefill_profiles(control, candidate)')
(H/'profile-review.py').write_text(source.rstrip()+'\n')
source=(H/'replay.py').read_text().replace('m.P.T.Path=ReadOnlyMappedPath\n','');(H/'replay.py').write_text(source)
test=(H/'test-method.py').read_text().replace('import ast,copy,csv,hashlib,importlib.util,json,os,subprocess,sys,tempfile','import ast,copy,csv,hashlib,importlib.util,io,json,os,subprocess,sys,tarfile,tempfile,types')
line="assert ast.dump(ast.parse((H/'retained-profile-review.py').read_text()))==ast.dump(ast.parse((OLD/'profile-review.py').read_text()))"
assert test.count(line)==1
proof='''legacy=functions(OLD/'profile-review.py');current=functions(H/'profile-review.py')
for name in ['sha','totals','duration_map','geometry']:assert legacy[name]==current[name]
node=next(n for n in ast.parse((H/'profile-review.py').read_text()).body if isinstance(n,ast.FunctionDef)and n.name=='compare_prefill_profiles')
node.name='compare_profiles';assert ast.dump(node)==legacy['compare_profiles']'''
test=test.replace(line,proof)
test=test.replace("out=dict(passed=True,CPU_only=True",''' # Full real14-file archive roundtrip catches the R465 inventory mismatch.
 archive=r/'stage.tar'
 with tarfile.open(archive,'w',dereference=True)as tar:
  for n in p['local_inputs']:tar.add(r/n,arcname=n,recursive=False)
 destination=r/'roundtrip';destination.mkdir();stdin=w.sys.stdin
 with archive.open('rb')as stream:
  w.sys.stdin=types.SimpleNamespace(buffer=stream);w.stage_bundle(destination,p)
 w.sys.stdin=stdin
 assert all(m.sha(destination/n)==want for n,want in p['staged_sha256'].items())
 for defect in ['missing','duplicate','unknown','traversal','symlink','hardlink','zero','size','hash']:
  buf=io.BytesIO()
  with tarfile.open(fileobj=buf,mode='w')as tar:
   n='binding.json';data=(r/n).read_bytes()
   if defect!='missing':
    entry=tarfile.TarInfo('../escape'if defect=='traversal'else'unknown'if defect=='unknown'else n);entry.size=len(data)
    if defect in ['symlink','hardlink']:entry.type=tarfile.SYMTYPE if defect=='symlink'else tarfile.LNKTYPE;entry.linkname='/etc/passwd';entry.size=0
    if defect=='zero':entry.size=0;data=b''
    if defect=='size':entry.size=1;data=b'x'
    if defect=='hash':data=bytes([data[0]^1])+data[1:]
    tar.addfile(entry,io.BytesIO(data)if entry.isfile()else None)
    if defect=='duplicate':tar.add(r/n,arcname=n,recursive=False)
  buf.seek(0);destination=r/defect;destination.mkdir();w.sys.stdin=types.SimpleNamespace(buffer=buf)
  reject('archive '+defect,lambda:w.stage_bundle(destination,p));w.sys.stdin=stdin
out=dict(passed=True,CPU_only=True''')
test=test.replace('explicitly_synthetic_records_and_traces=True,','explicitly_synthetic_records_and_traces=True,complete_archive_roundtrip=True,')
(H/'test-method.py').write_text(test)
p=load(OLD/'method-draft.json');oldlabel=p['label'];p['label']='lie-sustained-ar-profile-20261027-r466'
p['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=R).strip()
p['prior_pre_admission_failure']=dict(label=oldlabel,plan_sha256=sha(OLD/'window-plan.json'),actual_exit_code=1,GPU_used=False,
 reason='Unexpected stage inventory before any payload member or admission. Existing14-file transport preserved; interval helpers now inline with exact AST.')
p['local_inputs'].pop('retained-profile-review.py')
for n in p['local_inputs']:
 if n not in ['qwen-control','qwen-candidate','tokens.json']:p['local_inputs'][n]=str((H/n).relative_to(R))
p['staged_sha256']={n:sha(R/path)for n,path in p['local_inputs'].items()}
p['staged_sizes']={n:(R/path).stat().st_size for n,path in p['local_inputs'].items()}
runner=(H/'window-runner.py').read_text();node=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
lines=runner.splitlines(keepends=True)
for assignment in sorted([n for n in node.body if isinstance(n,ast.Assign)],key=lambda n:n.lineno,reverse=True):
 targets=[t.id for t in assignment.targets if isinstance(t,ast.Name)]
 if targets==['fixed']:
  keys=ast.literal_eval(assignment.value);fixed={k:p[k]for k in keys};lines[assignment.lineno-1:assignment.end_lineno]=['    fixed = '+repr(fixed)+'\n']
 elif targets==['names']:lines[assignment.lineno-1:assignment.end_lineno]=['    names = '+repr(set(p['local_inputs']))+'\n']
(H/'window-runner.py').write_text(''.join(lines))
(H/'external-check.py').write_text((H/'external-check.py').read_text().replace(oldlabel,p['label']))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
for f in H.glob('*.py'):ast.parse(f.read_text(),filename=str(f))
print(json.dumps(dict(prepared=True,GPU_used=False,admitted=False,stage_files=len(p['local_inputs']))))
