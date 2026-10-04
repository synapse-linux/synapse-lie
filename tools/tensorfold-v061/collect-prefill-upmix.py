# SPDX-License-Identifier: MIT
"""Archive the known owned HC upmix primitive campaign and verify its retirement."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import tarfile
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt'):p.add_argument('--'+key,required=True)
p.add_argument('--postflight',action='store_true');a=p.parse_args()
if a.attempt!='native-prefill-upmix-collection-r1' or len(a.capsule)!=16 or any(v not in '0123456789abcdef' for v in a.capsule):
    p.error('Expected the known owned HC primitive collection and a source capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-router-qualification-r1/source';QUALIFIED=ROOT/'builds/native-router-qualification-r1/cuda'
CAMPAIGN=ROOT/'evidence/native-prefill-upmix-qualification-r1';BUILD=ROOT/'builds/native-prefill-upmix-qualification-r1'
OUT=ROOT/'evidence'/a.attempt
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('upmix_collection_observer',SOURCE/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Immutable evidence, artifact and process-retirement verification only','postflight':a.postflight,
        'performance_accepted':False,'conversion_one_to_one_accepted':False,'model_integration_accepted':False}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,value):
    with (OUT/name).open('x') as f:f.write(json.dumps(value,indent=2)+'\n')

try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    gate=json.loads((CAMPAIGN/'result.json').read_text())
    if gate['exit_code'] or not gate.get('ended_ns') or len(gate['arms'])!=10 or any(row['exit_code'] for row in gate['arms']):
        raise RuntimeError('Primitive qualification is incomplete')
    if gate['production_files_changed'] or gate['production_model_selection'] or not gate['sources_and_artifacts_preserved']:
        raise RuntimeError('Compiled production boundary differs')
    if gate['primitive_fields_compared']!=30 or gate['primitive_fields_exact']!=30 or not gate['all_fields_exact']:
        raise RuntimeError('Primitive field coverage differs')
    fixture=CAMPAIGN/'original-fixtures';report=json.loads((fixture/'result.json').read_text())
    if report['exit_code'] or report['cases_count']!=12 or report['guards_count']!=24 or not report['native_original_selfcheck_passed']:
        raise RuntimeError('Original self-check binding differs')
    if len(report['fixture_manifest'])!=66 or digest(fixture/'result.json')!=gate['fixtures_sha256']:
        raise RuntimeError('Fixture report changed')
    for name,item in report['fixture_manifest'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or (fixture/path).is_symlink() or digest(fixture/path)!=item['sha256'] or (fixture/path).stat().st_size!=item['bytes']:
            raise RuntimeError('Actual original fixture changed: '+name)
    record['fixture_files_verified']=66
    for case in report['cases']:
        if not case['input_bytes_preserved'] or not case['exact']:raise RuntimeError('Primitive bytes differ')
        for row in case['fields'].values():
            if not row['exact'] or row['original_sha256']!=row['native_sha256']:raise RuntimeError('Field hash witness differs')
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    previous=json.loads((CAMPAIGN/'reference-before.json').read_text())
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    for key in ('Config','HostConfig','Image','Id'):
        if current[key]!=previous[key]:raise RuntimeError('Reference changed: '+key)
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(current['Mounts'])!=canonical(previous['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    for source in (Path(gate['capsule']),ROOT/'capsules/801f56ba21ff5eba',ROOT/'capsules'/a.capsule,SOURCE):
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,h in manifest.items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or (source/path).is_symlink() or digest(source/path)!=h:
                raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('sources_verified',{})[str(source)]=len(manifest)
    if digest(SOURCE/'source-manifest.json')!=gate['compiled_source_manifest_sha256']:raise RuntimeError('Production source binding changed')
    for root,key in ((QUALIFIED,'qualified_artifacts_sha256'),(BUILD,'candidate_artifacts_sha256')):
        for name,h in gate[key].items():
            if digest(root/name)!=h:raise RuntimeError('Compiled artifact changed: '+name)
        record[key]=gate[key]
    if a.postflight:
        collected=json.loads((OUT/'verification.json').read_text())
        if collected['exit_code']:raise RuntimeError('Collection was not verified')
        files=collected['files'];identities=collected['identities']+[collected['supervisor']]
        for name,h in files.items():
            if digest(ROOT/'evidence'/name)!=h:raise RuntimeError('Archived evidence changed: '+name)
        if digest(OUT/'evidence.tar.gz')!=collected['archive_sha256']:raise RuntimeError('Evidence archive changed')
        record.update(archive_sha256=collected['archive_sha256'],archive_bytes=collected['archive_bytes'])
    else:
        files={};identities=[]
        for path in sorted(CAMPAIGN.rglob('*')):
            if path.is_symlink():raise RuntimeError('Evidence symlink refused')
            if not path.is_file():continue
            files[str(path.relative_to(ROOT/'evidence'))]=digest(path)
            if path.name.endswith('result.json'):
                value=json.loads(path.read_text())
                candidates=[value.get(k) for k in ('supervisor','child','collector')]+value.get('owned_processes',[])
                identities.extend(v for v in candidates if v and 'pid' in v and 'start_ticks' in v)
    unique={(v['pid'],v['start_ticks']):v for v in identities}
    for pid,ticks in unique:
        live=o.identity(pid)
        if live and live['start_ticks']==ticks:raise RuntimeError('Owned process remains: '+str(pid))
    record.update(owned_identities_absent=len(unique),files_verified=len(files))
    if not a.postflight:
        record.update(files=files,identities=identities)
        with tarfile.open(OUT/'evidence.tar.gz','w:gz') as tf:
            for name in files:tf.add(ROOT/'evidence'/name,arcname=name,recursive=False)
        record['archive_bytes']=(OUT/'evidence.tar.gz').stat().st_size
        if record['archive_bytes']>4*1024**3:raise RuntimeError('Archive exceeds bounded transport limit')
        record['archive_sha256']=digest(OUT/'evidence.tar.gz')
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();save('postflight.json' if a.postflight else 'verification.json',record);os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k not in ('files','identities')}),flush=True)
raise SystemExit(record['exit_code'])
