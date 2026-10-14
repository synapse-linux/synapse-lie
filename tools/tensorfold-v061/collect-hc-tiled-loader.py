# SPDX-License-Identifier: MIT
"""Archive the known owned HC layout campaign and independently check retirement."""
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
if a.attempt!='native-hc-tiled-collection-r1' or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known HC layout collection and a source capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
PRIOR=ROOT/'builds/native-router-qualification-r1/source';QUALIFIED=ROOT/'builds/native-router-qualification-r1/cuda'
CAMPAIGN=ROOT/'evidence/native-hc-tiled-loader-r2';BUILD=ROOT/'builds/native-hc-tiled-loader-r2'
SOURCE=BUILD/'source';CUDA=BUILD/'cuda';OUT=ROOT/'evidence'/a.attempt
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('hc_layout_collection_observer',PRIOR/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Immutable evidence, artifact and process-retirement verification only','postflight':a.postflight,
        'performance_accepted':False,'conversion_one_to_one_accepted':False,'model_forward_accepted':False}

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,value):
    with (OUT/name).open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
def fixture_report(arm):
    rows=[]
    for line in (CAMPAIGN/arm/'command.log').read_text().splitlines():
        try:value=json.loads(line)
        except (ValueError,TypeError):continue
        if isinstance(value,dict) and value.get('scope','').startswith('original-HC-'):rows.append(value)
    if len(rows)!=1 or rows[0]['exit_code'] or not rows[0]['all_fields_exact']:
        raise RuntimeError('C comparison report differs: '+arm)
    return rows[0]

try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    gate=json.loads((CAMPAIGN/'result.json').read_text())
    expected=['cpu-debug','cpu-release','cpu-asan','cuda-build','original-capture','all97-host-packing',
              'selected-device-loads','asan-fixture-build','all97-host-asan','selected-device-asan',
              'selected-device-memcheck','selected-device-initcheck','selected-device-racecheck','selected-device-synccheck']
    if gate['exit_code'] or not gate.get('ended_ns') or [row['name'] for row in gate['arms']]!=expected or any(row['exit_code'] for row in gate['arms']):
        raise RuntimeError('Layout qualification is incomplete')
    if gate['prefill_upmix_model_selected'] or not gate['sources_and_artifacts_preserved'] or not gate['reactive_runtime_preserved']:
        raise RuntimeError('Compiled production boundary differs')
    changes=sorted(('CMakeLists.txt','include/lie/weights.h','include/lie/qwen_hc_weights.h','include/lie/cuda_qwen_weights.h',
                    'src/models/qwen_hc_weights.c','src/models/qwen_model_weights.c','src/cuda_qwen_weights.c'))
    if gate['runtime_changes']!=changes or gate['preceding_runtime_files_verified']!=179 or gate['production_files_verified']!=183:
        raise RuntimeError('Runtime source coverage differs')
    fixture=CAMPAIGN/'original-layouts';report=json.loads((fixture/'result.json').read_text())
    if report['exit_code'] or report['hc_connections']!=97 or report['matrices_count']!=388 or report['files_count']!=1164:
        raise RuntimeError('Original layout coverage differs')
    if len(report['files'])!=1164 or digest(fixture/'result.json')!=gate['original_layout_report_sha256']:
        raise RuntimeError('Original layout report changed')
    for name,item in report['files'].items():
        path=Path(name)
        if path.is_absolute() or '..' in path.parts or (fixture/path).is_symlink() or digest(fixture/path)!=item['sha256'] or (fixture/path).stat().st_size!=item['bytes']:
            raise RuntimeError('Actual original layout changed: '+name)
    total=sum(v['bytes'] for v in report['files'].values())
    selected=sum(v['bytes'] for k,v in report['files'].items() if int(k.split('-')[1]) in (0,1,2,3,4,7,8,95,96))
    reports={}
    for arm in ('all97-host-packing','all97-host-asan',*expected[6:7],*expected[9:]):
        value=fixture_report(arm);host=arm.startswith('all97-')
        if value['fields']!=(1164 if host else 108) or value['bytes_compared']!=(total if host else selected):
            raise RuntimeError('Actual C field coverage differs: '+arm)
        reports[arm]=value
    record.update(original_layout_files_verified=1164,original_layout_bytes=total,comparison_reports=reports)
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    previous=json.loads((CAMPAIGN/'reference-before.json').read_text())
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    for key in ('Config','HostConfig','Image','Id'):
        if current[key]!=previous[key]:raise RuntimeError('Reference changed: '+key)
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(current['Mounts'])!=canonical(previous['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    for source in (Path(gate['capsule']),ROOT/'capsules/801f56ba21ff5eba',ROOT/'capsules/e9b64519004f7140',ROOT/'capsules'/a.capsule,PRIOR,SOURCE):
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,h in manifest.items():
            path=Path(name)
            if path.is_absolute() or '..' in path.parts or (source/path).is_symlink() or digest(source/path)!=h:
                raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('sources_verified',{})[str(source)]=len(manifest)
    if digest(SOURCE/'source-manifest.json')!=gate['compiled_source_manifest_sha256']:raise RuntimeError('Compiled source binding changed')
    record['compiled_source_manifest_sha256']=gate['compiled_source_manifest_sha256']
    for root,key in ((QUALIFIED,'preceding_artifacts_sha256'),(CUDA,'artifacts_sha256')):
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
