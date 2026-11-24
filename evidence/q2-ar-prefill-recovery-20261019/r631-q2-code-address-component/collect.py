# SPDX-License-Identifier: MIT
"""Collect exact closed metadata; retain and hash the complete arrays remotely."""
import hashlib,io,json,shlex,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=sha(H/'window-plan.json')
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert sha(H/'external-check.py')==p['external_checker_sha256']
ssh=['ssh','-C','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
code=(H/'external-check.py').read_text()
check=subprocess.run([*ssh,'python3 -B -c '+shlex.quote(code)],capture_output=True,text=True,timeout=60)
(H/'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=check.returncode,stderr=check.stderr))+'\n')
(H/'external-check.json').write_text(check.stdout)
assert check.returncode==0 and read(H/'external-check.json')['passed']
remote=r'''import hashlib,io,json,tarfile,sys
from pathlib import Path
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(root/'plan.json')==WANT
strong=json.loads((root/'strong-closure.json').read_bytes());release=json.loads((root/'release.json').read_bytes())
assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
assert strong['plan_sha256']==release['plan_sha256']==WANT
assert sha(root/'strong-closure.json')==release['strong_closure_sha256']and not release['future_grant']
rows=[];files=[];raw=[]
for name,want in strong['artifact_hashes'].items():
 path=root/name;assert path.is_file()and not path.is_symlink()and sha(path)==want,name
 row=dict(name=name,sha256=want,bytes=path.stat().st_size,remote_path=str(path))
 rows.append(row)
 if path.name=='arrays.bin.gz':raw.append(row)
 else:assert path.stat().st_size<=64*1024**2;files.append(path)
assert len(raw)==2
files.extend([root/'strong-closure.json',root/'release.json'])
inventory=dict(passed=True,actual_all_artifact_hashes_verified=True,artifact_hashes_verified=len(rows),
 raw_archives=raw,raw_arrays_copied_locally=False,files=rows,
 strong_sha256=sha(root/'strong-closure.json'),release_sha256=sha(root/'release.json'))
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=1)as archive:
 for path in files:
  info=tarfile.TarInfo(str(path.relative_to(root)));info.size=path.stat().st_size;info.mode=0o400
  with path.open('rb')as f:archive.addfile(info,f)
 data=(json.dumps(inventory,indent=2)+'\n').encode();info=tarfile.TarInfo('remote-collection-inventory.json');info.size=len(data);info.mode=0o400
 archive.addfile(info,io.BytesIO(data))
'''.replace('LABEL',repr(p['label'])).replace('WANT',repr(want))
archive=H/'collected.tar.gz'
with archive.open('xb')as out,(H/'collection.stderr.log').open('xb')as err:
    run=subprocess.run([*ssh,'python3 -B -c '+shlex.quote(remote)],stdout=out,stderr=err,timeout=300)
(H/'collection-exit.json').write_text(json.dumps(dict(actual_exit_code=run.returncode,
    archive_sha256=sha(archive),remote_source_sha256=hashlib.sha256(remote.encode()).hexdigest()))+'\n')
assert run.returncode==0
root=H/p['label'];root.mkdir(exist_ok=False)
total=0
with tarfile.open(archive,'r:gz')as tar:
    for info in tar:
        path=Path(info.name)
        assert info.isfile()and not path.is_absolute()and'..'not in path.parts
        assert 0<=info.size<=64*1024**2
        total+=info.size;assert total<=256*1024**2
        dest=root/path;dest.parent.mkdir(parents=True,exist_ok=True)
        stream=tar.extractfile(info);assert stream is not None
        with dest.open('xb')as out:
            while block:=stream.read(1024**2):out.write(block)
inventory=read(root/'remote-collection-inventory.json')
for row in inventory['files']:
    if Path(row['name']).name!='arrays.bin.gz':assert sha(root/row['name'])==row['sha256'],row['name']
strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert sha(root/'strong-closure.json')==inventory['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==inventory['release_sha256']==read(H/'external-check.json')['release_sha256']
out=dict(passed=True,actual_launch_exit=0,external_passed=True,external_checker_sha256=sha(H/'external-check.py'),
    artifact_hashes_verified=inventory['artifact_hashes_verified'],strong_sha256=inventory['strong_sha256'],
    release_sha256=inventory['release_sha256'],raw_arrays_copied_locally=False,
    two_full_raw_archives_remotely_hashed=True,archive_sha256=sha(archive),
    exact_independent_CPU_replay_pending=True,normal_default_changed=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
review=read(root/'independent-review.json')
print(json.dumps(dict(passed=True,artifact_hashes_verified=out['artifact_hashes_verified'],external_passed=True,
    timings=[dict(operator=x['operator'],reference=x['reference'],timing=x['timing'])for x in review['components']],
    strong_sha256=out['strong_sha256'],release_sha256=out['release_sha256'])))
