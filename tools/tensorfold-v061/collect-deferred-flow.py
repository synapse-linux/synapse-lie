# SPDX-License-Identifier: MIT
"""Archive deferred/shared/in-place/full-readout controls and verify actual raw witnesses and retirement."""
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
names={'native-deferred-flow-qualification-collection-r1':'qualification','native-deferred-flow-state-native-collection-r1':'native',
       'native-deferred-flow-state-original-collection-r1':'original','native-deferred-flow-performance-collection-r1':'performance'}
if a.attempt not in names or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):p.error('Expected a known owned deferred-flow collection/capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-deferred-flow-qualification-r2/source';BUILD=ROOT/'builds/native-deferred-flow-qualification-r2/cuda'
PREVIOUS=ROOT/'builds/native-hc-write-norm-qualification-r1/source';OLD_BUILD=ROOT/'builds/native-hc-write-norm-qualification-r1/cuda'
FROZEN=ROOT/'evidence/native-deferred-flow-qualification-r2/original-fixtures'
kind=names[a.attempt];OUT=ROOT/'evidence'/a.attempt
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('deferred_flow_collection_observer',SOURCE/'tools/spark-run.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
spec=importlib.util.spec_from_file_location('deferred_flow_evidence',ROOT/'capsules'/a.capsule/'tools/tensorfold-v061/deferred-flow-evidence.py')
checks=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks)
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
    qroot=ROOT/'evidence/native-deferred-flow-qualification-r2';qualification=json.loads((qroot/'result.json').read_text())
    checks.qualification(qualification)
    if digest(SOURCE/'source-manifest.json')!=qualification['compiled_source_manifest_sha256']:raise RuntimeError('Compiled source binding changed')
    record.update(compiled_source_manifest_sha256=qualification['compiled_source_manifest_sha256'],production_files_verified=200)
    for n,h in qualification['artifacts_sha256'].items():
        if digest(BUILD/n)!=h:raise RuntimeError('Qualified artifact changed')
    record['qualified_artifacts_sha256']=qualification['artifacts_sha256']
    preceding=json.loads((ROOT/'evidence/native-hc-write-norm-qualification-r1/result.json').read_text())
    for n,h in preceding['artifacts_sha256'].items():
        if digest(OLD_BUILD/n)!=h:raise RuntimeError('Preceding artifact changed')
    record['preceding_artifacts_sha256']=preceding['artifacts_sha256']
    paths=[qroot] if kind=='qualification' else [ROOT/'evidence'/('native-deferred-flow-128k-parity-r1' if kind=='performance' else 'native-deferred-flow-state-logits-r1')]
    if kind=='qualification':
        frozen=json.loads((FROZEN/'result.json').read_text())
        if digest(FROZEN/'result.json')!=qualification['frozen_original_report_sha256'] or frozen['exit_code']:
            raise RuntimeError('Frozen unchanged-original report differs')
        for items in (frozen['fixture_manifest'],frozen['compiler_manifest']):
            for n,item in items.items():
                if (FROZEN/n).stat().st_size!=item['bytes'] or digest(FROZEN/n)!=item['sha256']:
                    raise RuntimeError('Frozen original input/output/compiler changed')
        manifest=json.loads((qroot/'field-manifest.json').read_text())
        if len(manifest)!=282 or digest(qroot/'field-manifest.json')!=qualification['field_manifest_sha256']:raise RuntimeError('Self-check raw witness binding differs')
        controls={}
        for suffix in ('ordinary','asan','memcheck','initcheck','racecheck','synccheck'):
            arm=qroot/('original-selfcheck-'+suffix);rows=[json.loads(line) for line in (arm/'command.log').read_text().splitlines() if line.startswith('{')]
            fields=[v for v in rows if v.get('event')=='field'];guards=[v for v in rows if v.get('event')=='guard'];complete=[v for v in rows if v.get('event')=='complete'];q=[v for v in rows if v.get('event')=='qualification']
            if len(fields)!=47 or len(guards)!=60 or len(complete)!=1 or complete[0].get('exit_code') or len(q)!=1 or not q[0]['passed'] or q[0]['unequal']:raise RuntimeError('Actual self-check output coverage differs')
            for field in fields:
                name='fields-'+suffix+'/'+field['name']+'.bin';ref=field['reference']+'.bin'
                raw=manifest[name];old=frozen['fixture_manifest'][ref]
                if not field['exact'] or field['first_mismatch']!=field['bytes'] or (raw['bytes'],raw['sha256'])!=(old['bytes'],old['sha256']) or digest(qroot/name)!=raw['sha256'] or digest(FROZEN/ref)!=old['sha256']:raise RuntimeError('Actual C self-check byte witness differs from unchanged original')
            expected_guards={(r,m,rel,x) for r in (512,2048) for m in range(5) for rel in range(2) for x in (1,8,2147483648)}
            if {(v['rows'],v['mode'],v['released'],v['value']) for v in guards}!=expected_guards or any(v['outputs_untouched']!=4 or not v['guard_preserved'] or not v['operands_uninitialized'] for v in guards):
                raise RuntimeError('Actual five-mode guarded dispatcher coverage differs')
            expected_completion={'event':'complete','exit_code':0,'fields_exact':47,'private_draws':7,'comparison_rounds':10,'guard_cases':60,'device_decision_cached':True}
            if complete[0]!=expected_completion or not q[0]['checked'] or q[0]['cached'] or q[0]['mismatch'] or q[0]['backend_failed'] or q[0]['fields']!=47:
                raise RuntimeError('Private preparation/cache completion differs')
            controls[suffix]={'fields':fields,'guards':guards,'qualification':q[0],'completion':complete[0],'command_log_sha256':digest(arm/'command.log')}
        record.update(raw_selfcheck_witnesses_verified=282,original_fields_exact=47,guard_cases_passed=60,comparison_reports=controls,
                      deferred_control_reports=checks.deferred_controls(qroot,qualification))
        for n,h in qualification['observer_artifacts_sha256'].items():
            if digest(ROOT/'builds/native-deferred-flow-qualification-r2'/n)!=h:raise RuntimeError('ASan driver changed')
    else:
        campaign=paths[0];gate=json.loads((campaign/'result.json').read_text())
        if gate['exit_code'] or not gate.get('ended_ns') or any(v['exit_code'] for v in gate['arms']) or gate['compiled_runtime_files_identical']!=200 or gate['qualified_artifacts_sha256']!=qualification['artifacts_sha256']:raise RuntimeError('Model control/source gate differs')
        record['campaign_exit_code']=gate['exit_code']
        if kind=='performance':
            record.update(checks.performance_witnesses(campaign,gate,qualification))
            if len(gate['arms'])!=2 or not gate['all_full_ids_equal'] or not gate['prefill_upmix_model_selected'] or not gate.get('prefill_write_norm_model_selected') or gate.get('write_norm_submissions')!=6144:raise RuntimeError('Full-output performance controls differ')
            activation_path=ROOT/'evidence/native-deferred-flow-state-logits-r1/result.json'
            activation=json.loads(activation_path.read_text())
            checks.activation(activation,qualification)
            if digest(activation_path)!=gate.get('activation_report_sha256') or activation['exit_code'] or not activation.get('ended_ns') or not activation.get('all_fields_exact') or activation.get('fields_compared')!=548 or not activation.get('all256_logits_equal') or not activation.get('all256_outputs_equal') or not activation.get('model_fusion_activation_qualified') or activation.get('upmix_submissions')!=6144 or not activation.get('prefill_write_norm_model_selected') or activation.get('write_norm_submissions')!=6144 or activation.get('compiled_source_manifest_sha256')!=qualification['compiled_source_manifest_sha256'] or activation.get('native_executable_sha256')!=qualification['artifacts_sha256']['synapse-lie-bench']:
                raise RuntimeError('Performance control lacks the same-source full numerical activation binding')
        else:
            if len(gate['arms'])!=3 or not gate['all_fields_exact'] or gate['fields_compared']!=548 or not gate['all256_logits_equal'] or not gate['all256_outputs_equal'] or not gate['model_fusion_activation_qualified'] or gate['upmix_submissions']!=6144 or not gate['prefill_write_norm_model_selected'] or gate['write_norm_submissions']!=6144:raise RuntimeError('Full numerical/model-activation gate differs')
            manifest=json.loads((campaign/'activation-manifest.json').read_text())
            if len(manifest)!=1352:raise RuntimeError('Model raw witness coverage differs')
            for n,h in manifest.items():
                if digest(campaign/n)!=h:raise RuntimeError('Model activation bytes changed')
            for name in ('hc-created','hc-final'):
                path=campaign/'native-activations'/(name+'.json')
                key='hc_created_report_sha256' if name=='hc-created' else 'hc_final_report_sha256'
                if digest(path)!=gate[key]:raise RuntimeError('Owner selection report changed')
            for name in ('created','final'):
                path=campaign/'native-activations'/('write-norm-'+name+'.json')
                if digest(path)!=gate['write_norm_'+name+'_report_sha256']:
                    raise RuntimeError('Write/norm owner selection report changed')
            checks.activation(gate,qualification)
            record.update(checks.model_witnesses(campaign))
            deferred=campaign/'native-activations/deferred-flow.json'
            if checks.load(deferred)!=checks.SELECTIONS or digest(deferred)!=gate['deferred_flow_report_sha256']:
                raise RuntimeError('Actual deferred/no-logits dispatch report differs')
            record['deferred_flow_selections']=checks.SELECTIONS
            observer=ROOT/'builds/native-deferred-flow-state-logits-r1/test-cuda-state-logits-capture'
            if digest(observer)!=gate['observer_executable_sha256']:raise RuntimeError('Model observer changed')
            record.update(activation_files_verified=1352,owner_upmix_submissions=6144,owner_write_norm_submissions=6144)
    before=json.loads((qroot/'reference-before.json').read_text());current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    for key in ('Config','HostConfig','Image','Id'):
        if before[key]!=current[key]:raise RuntimeError('Reference configuration changed')
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(before['Mounts'])!=canonical(current['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    caps=[Path(qualification['capsule']),ROOT/'capsules/0d2e993ada8f73a4',ROOT/'capsules/7336b51df651e5b0',ROOT/'capsules/801f56ba21ff5eba',ROOT/'capsules'/a.capsule]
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
