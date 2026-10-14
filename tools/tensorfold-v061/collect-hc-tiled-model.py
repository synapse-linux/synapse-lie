# SPDX-License-Identifier: MIT
"""Archive rebuilt-HC model controls and independently verify source, bytes and retirement."""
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
for value in (a.capsule,a.attempt):
    if not value or value in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-hc-tiled-loader-r2/source'
BUILD=ROOT/'builds/native-hc-tiled-loader-r2/cuda'
CAMPAIGN=ROOT/'evidence/native-hc-tiled-state-logits-r1'
arms={'native-hc-tiled-state-native-collection-r1':'native','native-hc-tiled-state-original-collection-r1':'original','native-hc-tiled-performance-collection-r1':'performance'}
if a.attempt not in arms:p.error('Expected a known owned state/logits collection')
arm=arms[a.attempt];OUT=ROOT/'evidence'/a.attempt
performance=arm=='performance'
if performance:CAMPAIGN=ROOT/'evidence/native-hc-tiled-128k-parity-r1'
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('state_collection_observer',SOURCE/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Immutable evidence, artifact and process-retirement verification only',
        'postflight':a.postflight,'arm':arm,'performance_accepted':False,'conversion_one_to_one_accepted':False}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def save(name,value):
    with (OUT/name).open('x') as handle:handle.write(json.dumps(value,indent=2)+'\n')


try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    gate=json.loads((CAMPAIGN/'result.json').read_text())
    if not gate.get('ended_ns') or gate['exit_code'] not in (0,125) or len(gate['arms'])!=(2 if performance else 3) or any(v['exit_code'] for v in gate['arms']):
        raise RuntimeError('Numerical capture arms are incomplete')
    if gate['compiled_runtime_files_identical']!=183 or gate.get('production_files_changed',0) or not gate['sources_and_qualified_artifacts_preserved']:
        raise RuntimeError('Qualified source/production binding differs')
    if not gate['gpu_free'] or not gate['reference_configuration_preserved'] or (not gate['all_full_ids_equal'] if performance else gate['fields_compared']!=548 or not gate['all256_outputs_equal']):
        raise RuntimeError('Numerical capture coverage or postflight differs')
    record['campaign_exit_code']=gate['exit_code'];record['all_fields_exact']=gate['all_full_ids_equal'] if performance else gate['all_fields_exact']
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    previous=json.loads((CAMPAIGN/'reference-before.json').read_text())
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    for key in ('Config','HostConfig','Image','Id'):
        if current[key]!=previous[key]:raise RuntimeError('Reference changed: '+key)
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(current['Mounts'])!=canonical(previous['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    capsules=[Path(gate['capsule']),ROOT/'capsules/801f56ba21ff5eba',ROOT/'capsules'/a.capsule,SOURCE]
    for source in capsules:
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,expected in manifest.items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or (source/path).is_symlink() or digest(source/path)!=expected:
                raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('sources_verified',{})[str(source)]=len(manifest)
    if digest(SOURCE/'source-manifest.json')!=gate['compiled_source_manifest_sha256']:raise RuntimeError('Compiled source manifest changed')
    for name,expected in gate['qualified_artifacts_sha256'].items():
        if digest(BUILD/name)!=expected:raise RuntimeError('Qualified artifact changed: '+name)
    record['qualified_artifacts_sha256']=gate['qualified_artifacts_sha256']
    record['compiled_source_manifest_sha256']=gate['compiled_source_manifest_sha256']
    record['model_control_kind']='uninstrumented-performance' if performance else 'full-state-logits'
    if not performance:
        observer=ROOT/'builds/native-hc-tiled-state-logits-r1/test-cuda-state-logits-capture'
        if digest(observer)!=gate['observer_executable_sha256']:raise RuntimeError('Observer binary changed')
        record['observer_executable_sha256']=gate['observer_executable_sha256']
        manifest=json.loads((CAMPAIGN/'activation-manifest.json').read_text())
        fields=json.loads((CAMPAIGN/'field-comparison.json').read_text())['fields']
        if len(fields)!=548 or len(manifest)!=1352:raise RuntimeError('Captured field coverage changed')
        for row in fields:
            for side in ('native','original'):
                name=side+'-activations/'+row['name']
                if manifest[name]!=row[side+'_sha256']:raise RuntimeError('Paired field binding changed')
            if row['exact']!=(row['native_sha256']==row['original_sha256']):raise RuntimeError('Equality receipt changed')
        if gate['all_fields_exact']!=all(row['exact'] for row in fields) or bool(gate['exit_code'])==gate['all_fields_exact']:
            raise RuntimeError('Controller status must retain the exact numerical gate')
        for relative,expected in manifest.items():
            path=Path(relative)
            if path.is_absolute() or '..' in path.parts or (CAMPAIGN/path).is_symlink() or digest(CAMPAIGN/path)!=expected:
                raise RuntimeError('Actual captured field changed: '+relative)
        record['activation_files_verified']=len(manifest)
    if a.postflight:
        collected=json.loads((OUT/'verification.json').read_text())
        if collected['exit_code'] or collected['arm']!=arm:raise RuntimeError('Collection was not verified')
        files=collected['files'];identities=collected['identities']+[collected['supervisor']]
        for name,expected in files.items():
            if digest(ROOT/'evidence'/name)!=expected:raise RuntimeError('Archived evidence changed: '+name)
        if digest(OUT/'evidence.tar.gz')!=collected['archive_sha256']:raise RuntimeError('Evidence archive changed')
        record.update(archive_sha256=collected['archive_sha256'],archive_bytes=collected['archive_bytes'])
    else:
        files={};identities=[]
        for path in sorted(CAMPAIGN.rglob('*')):
            if path.is_symlink():raise RuntimeError('Evidence symlink refused')
            if not path.is_file():continue
            if not performance and '-activations' in str(path.parent.name) and path.parent.name!=arm+'-activations':continue
            name=str(path.relative_to(ROOT/'evidence'));files[name]=digest(path)
            if path.name.endswith('result.json'):
                value=json.loads(path.read_text())
                candidates=[value.get(key) for key in ('supervisor','child','collector')]+value.get('owned_processes',[])
                identities.extend(v for v in candidates if v and 'pid' in v and 'start_ticks' in v)
    unique={(v['pid'],v['start_ticks']):v for v in identities}
    for pid,ticks in unique:
        live=o.identity(pid)
        if live and live['start_ticks']==ticks:raise RuntimeError('Recorded owned process remains: '+str(pid))
    record.update(owned_identities_absent=len(unique),files_verified=len(files))
    if not a.postflight:
        record.update(files=files,identities=identities)
        with tarfile.open(OUT/'evidence.tar.gz','w:gz') as tf:
            for name in files:tf.add(ROOT/'evidence'/name,arcname=name,recursive=False)
        record['archive_bytes']=(OUT/'evidence.tar.gz').stat().st_size
        if record['archive_bytes']>4*1024**3:raise RuntimeError('Bounded arm archive exceeds transport limit')
        record['archive_sha256']=digest(OUT/'evidence.tar.gz')
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();save('postflight.json' if a.postflight else 'verification.json',record);os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k not in ('files','identities')}),flush=True)
raise SystemExit(record['exit_code'])
