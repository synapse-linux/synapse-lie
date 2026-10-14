# SPDX-License-Identifier: MIT
"""Archive HC activation controls and verify raw bytes, source and retirement."""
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
names={'native-hc-prompt-qualification-collection-r1':'qualification','native-hc-prompt-state-native-collection-r1':'native',
       'native-hc-prompt-state-original-collection-r1':'original','native-hc-prompt-performance-collection-r1':'performance'}
if a.attempt not in names or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):p.error('Expected a known owned HC collection/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-hc-prompt-qualification-r2/source';BUILD=ROOT/'builds/native-hc-prompt-qualification-r2/cuda'
PREVIOUS=ROOT/'builds/native-hc-tiled-loader-r2/source';OLD_BUILD=ROOT/'builds/native-hc-tiled-loader-r2/cuda'
FROZEN=ROOT/'evidence/native-prefill-upmix-qualification-r1/original-fixtures'
kind=names[a.attempt];OUT=ROOT/'evidence'/a.attempt
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('hc_prompt_collection_observer',SOURCE/'tools/spark-run.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Immutable evidence, artifact and process-retirement verification only','postflight':a.postflight,'arm':kind,
        'conversion_one_to_one_accepted':False,'performance_accepted':False}
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,value):
    with (OUT/name).open('x') as f:f.write(json.dumps(value,indent=2)+'\n')
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease changed')
    qroot=ROOT/'evidence/native-hc-prompt-qualification-r2';qualification=json.loads((qroot/'result.json').read_text())
    expected_arms=['cpu-debug','cpu-release','cpu-asan','cuda-build','asan-driver-build','original-selfcheck-ordinary','original-selfcheck-asan',
                   *['original-selfcheck-'+v for v in ('memcheck','initcheck','racecheck','synccheck')]]
    if qualification['exit_code'] or not qualification.get('ended_ns') or [v['name'] for v in qualification['arms']]!=expected_arms or any(v['exit_code'] for v in qualification['arms']):raise RuntimeError('HC qualification is incomplete')
    if qualification['production_files_verified']!=192 or qualification['original_selfcheck_fields_exact']!=30 or qualification['guard_cases_passed']!=6 or not qualification['actual_selfcheck_passed'] or not qualification['process_device_cache_passed']:raise RuntimeError('HC preparation/guard gate differs')
    if digest(SOURCE/'source-manifest.json')!=qualification['compiled_source_manifest_sha256']:raise RuntimeError('Compiled source binding changed')
    record.update(compiled_source_manifest_sha256=qualification['compiled_source_manifest_sha256'],production_files_verified=192)
    for n,h in qualification['artifacts_sha256'].items():
        if digest(BUILD/n)!=h:raise RuntimeError('Qualified artifact changed')
    record['qualified_artifacts_sha256']=qualification['artifacts_sha256']
    preceding=json.loads((ROOT/'evidence/native-hc-tiled-loader-r2/result.json').read_text())
    for n,h in preceding['artifacts_sha256'].items():
        if digest(OLD_BUILD/n)!=h:raise RuntimeError('Preceding artifact changed')
    record['preceding_artifacts_sha256']=preceding['artifacts_sha256']
    paths=[qroot] if kind=='qualification' else [ROOT/'evidence'/('native-hc-prompt-128k-parity-r1' if kind=='performance' else 'native-hc-prompt-state-logits-r1')]
    if kind=='qualification':
        failed=ROOT/'evidence/native-hc-prompt-qualification-r1';failure=json.loads((failed/'result.json').read_text())
        if failure['exit_code']!=125 or not failure.get('ended_ns') or [v['exit_code'] for v in failure['arms']]!=[0,0,0,2]:raise RuntimeError('Initial driver build failure was not preserved')
        paths.insert(0,failed);record['preserved_initial_exit_code']=125
        frozen=json.loads((FROZEN/'result.json').read_text())
        manifest=json.loads((qroot/'field-manifest.json').read_text())
        if len(manifest)!=180 or digest(qroot/'field-manifest.json')!=qualification['field_manifest_sha256']:raise RuntimeError('Self-check raw witness binding differs')
        controls={}
        for suffix in ('ordinary','asan','memcheck','initcheck','racecheck','synccheck'):
            arm=qroot/('original-selfcheck-'+suffix);rows=[json.loads(line) for line in (arm/'command.log').read_text().splitlines() if line.startswith('{')]
            fields=[v for v in rows if v.get('event')=='field'];guards=[v for v in rows if v.get('event')=='guard'];complete=[v for v in rows if v.get('event')=='complete'];q=[v for v in rows if v.get('event')=='qualification']
            if len(fields)!=30 or len(guards)!=6 or len(complete)!=1 or complete[0].get('exit_code') or len(q)!=1 or not q[0]['passed'] or q[0]['unequal']:raise RuntimeError('Actual self-check output coverage differs')
            for field in fields:
                name='fields-'+suffix+'/rows-'+str(field['rows'])+'-'+field['name']+'.bin';ref='rows-'+str(field['rows'])+'-'+field['reference']+'.bin'
                raw=manifest[name];old=frozen['fixture_manifest'][ref]
                if not field['exact'] or field['first_mismatch']!=field['bytes'] or (raw['bytes'],raw['sha256'])!=(old['bytes'],old['sha256']) or digest(qroot/name)!=raw['sha256'] or digest(FROZEN/ref)!=old['sha256']:raise RuntimeError('Actual C self-check byte witness differs from unchanged original')
            if {(v['rows'],v['value']) for v in guards}!={(r,x) for r in (512,2048) for x in (1,8,2147483648)} or any(v['outputs_untouched']!=9 or not v['guard_preserved'] or not v['operands_uninitialized'] for v in guards):raise RuntimeError('Actual guarded dispatcher coverage differs')
            controls[suffix]={'fields':fields,'guards':guards,'qualification':q[0],'completion':complete[0],'command_log_sha256':digest(arm/'command.log')}
        record.update(raw_selfcheck_witnesses_verified=180,original_fields_exact=30,guard_cases_passed=6,comparison_reports=controls)
        for n,h in qualification['observer_artifacts_sha256'].items():
            if digest(ROOT/'builds/native-hc-prompt-qualification-r2'/n)!=h:raise RuntimeError('ASan driver changed')
    else:
        campaign=paths[0];gate=json.loads((campaign/'result.json').read_text())
        if gate['exit_code'] or not gate.get('ended_ns') or any(v['exit_code'] for v in gate['arms']) or gate['compiled_runtime_files_identical']!=192 or gate['qualified_artifacts_sha256']!=qualification['artifacts_sha256']:raise RuntimeError('Model control/source gate differs')
        record['campaign_exit_code']=gate['exit_code']
        if kind=='performance':
            if len(gate['arms'])!=2 or not gate['all_full_ids_equal'] or not gate['prefill_upmix_model_selected']:raise RuntimeError('Full-output performance controls differ')
        else:
            if len(gate['arms'])!=3 or not gate['all_fields_exact'] or gate['fields_compared']!=548 or not gate['all256_logits_equal'] or not gate['all256_outputs_equal'] or not gate['model_fusion_activation_qualified'] or gate['upmix_submissions']!=6144:raise RuntimeError('Full numerical/model-activation gate differs')
            manifest=json.loads((campaign/'activation-manifest.json').read_text())
            if len(manifest)!=1352:raise RuntimeError('Model raw witness coverage differs')
            for n,h in manifest.items():
                if digest(campaign/n)!=h:raise RuntimeError('Model activation bytes changed')
            for name in ('hc-created','hc-final'):
                path=campaign/'native-activations'/(name+'.json')
                key='hc_created_report_sha256' if name=='hc-created' else 'hc_final_report_sha256'
                if digest(path)!=gate[key]:raise RuntimeError('Owner selection report changed')
            observer=ROOT/'builds/native-hc-prompt-state-logits-r1/test-cuda-state-logits-capture'
            if digest(observer)!=gate['observer_executable_sha256']:raise RuntimeError('Model observer changed')
            record.update(activation_files_verified=1352,owner_upmix_submissions=6144)
    before=json.loads((qroot/'reference-before.json').read_text());current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    for key in ('Config','HostConfig','Image','Id'):
        if before[key]!=current[key]:raise RuntimeError('Reference configuration changed')
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(before['Mounts'])!=canonical(current['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    caps=[Path(qualification['capsule']),ROOT/'capsules/8da0d3b2344ad47b',ROOT/'capsules/7336b51df651e5b0',ROOT/'capsules/801f56ba21ff5eba',ROOT/'capsules'/a.capsule]
    if kind!='qualification':caps.append(Path(gate['capsule']))
    for source in (*caps,SOURCE,PREVIOUS):
        m=json.loads((source/'source-manifest.json').read_text())
        for n,h in m.items():
            if digest(source/n)!=h:raise RuntimeError('Immutable source changed')
        record.setdefault('sources_verified',{})[str(source)]=len(m)
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    if a.postflight:
        collected=json.loads((OUT/'verification.json').read_text())
        if collected['exit_code'] or collected['arm']!=kind:raise RuntimeError('Collection not verified')
        files=collected['files'];identities=collected['identities']+[collected['supervisor']]
        for n,h in files.items():
            if digest(ROOT/'evidence'/n)!=h:raise RuntimeError('Archived evidence changed')
        if digest(OUT/'evidence.tar.gz')!=collected['archive_sha256']:raise RuntimeError('Archive changed')
        record.update(archive_sha256=collected['archive_sha256'],archive_bytes=collected['archive_bytes'])
    else:
        if kind=='qualification':
            save('compiled-source.json',json.loads((SOURCE/'source-manifest.json').read_text()))
            blobs={n:(PREVIOUS/n).read_text() for n in qualification['runtime_changes']}
            save('preceding-runtime-blobs.json',blobs)
        files={};identities=[]
        for campaign in paths:
            for path in sorted(campaign.rglob('*')):
                if path.is_symlink():raise RuntimeError('Evidence symlink refused')
                if not path.is_file():continue
                if kind in ('native','original') and path.parent.name.endswith('-activations') and path.parent.name!=kind+'-activations':continue
                files[str(path.relative_to(ROOT/'evidence'))]=digest(path)
                if path.name.endswith('result.json'):
                    v=json.loads(path.read_text());possible=[v.get(k) for k in ('supervisor','child','collector')]+v.get('owned_processes',[])
                    identities.extend(x for x in possible if x and 'pid' in x and 'start_ticks' in x)
        if kind=='qualification':
            for n in ('compiled-source.json','preceding-runtime-blobs.json'):files[str((OUT/n).relative_to(ROOT/'evidence'))]=digest(OUT/n)
    unique={(v['pid'],v['start_ticks']):v for v in identities}
    for pid,ticks in unique:
        live=o.identity(pid)
        if live and live['start_ticks']==ticks:raise RuntimeError('Owned recorded process remains')
    record.update(owned_identities_absent=len(unique),files_verified=len(files))
    if not a.postflight:
        record.update(files=files,identities=identities)
        with tarfile.open(OUT/'evidence.tar.gz','w:gz') as tf:
            for n in files:tf.add(ROOT/'evidence'/n,arcname=n,recursive=False)
        record['archive_bytes']=(OUT/'evidence.tar.gz').stat().st_size
        if record['archive_bytes']>4*1024**3:raise RuntimeError('Archive exceeds bounded transport')
        record['archive_sha256']=digest(OUT/'evidence.tar.gz')
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();save('postflight.json' if a.postflight else 'verification.json',record);os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k not in ('files','identities','comparison_reports')}),flush=True);raise SystemExit(record['exit_code'])
