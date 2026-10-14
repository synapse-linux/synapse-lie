# SPDX-License-Identifier: MIT
"""Archive the failed/corrected private HC RNG controls and verify retirement."""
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
for k in ('capsule','attempt'):p.add_argument('--'+k,required=True)
p.add_argument('--postflight',action='store_true');a=p.parse_args()
if a.attempt!='native-hc-check-rng-collection-r1' or len(a.capsule)!=16 or any(c not in '0123456789abcdef' for c in a.capsule):p.error('Expected the known private RNG collection and capsule')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE=ROOT/'builds/native-hc-tiled-loader-r2/source';QUALIFIED=ROOT/'builds/native-hc-tiled-loader-r2/cuda'
NAMES=('native-hc-check-rng-r1','native-hc-check-rng-r2','native-hc-rng-source-r1','native-hc-rng-source-r2')
OUT=ROOT/'evidence'/a.attempt
if a.postflight:OUT.resolve(strict=True)
else:OUT.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('hc_rng_collector_observer',SOURCE/'tools/spark-run.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'exit_code':125,'errors':[],
        'scope':'Immutable evidence, artifact and process-retirement verification only','postflight':a.postflight,
        'production_model_selection':False,'conversion_one_to_one_accepted':False,'performance_accepted':False}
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
    gates=[json.loads((ROOT/'evidence'/name/'result.json').read_text()) for name in NAMES]
    failed,gate=gates[:2]
    if failed['exit_code']!=125 or [v['exit_code'] for v in failed['arms']]!=[0,0,0,125] or not failed['ended_ns']:raise RuntimeError('Initial failure changed')
    if gate['exit_code'] or not gate['ended_ns'] or len(gate['arms'])!=10 or any(v['exit_code'] for v in gate['arms']):raise RuntimeError('Corrected qualification is incomplete')
    for v in gates[:2]:
        if v['production_files_changed'] or v['production_model_selection'] or not v['sources_and_artifacts_preserved']:raise RuntimeError('Production boundary differs')
    if any(v['exit_code'] or v['arm_exit_code'] for v in gates[2:]):raise RuntimeError('Installed header inspection failed')
    reports=[]
    for name,v in zip(NAMES[:2],gates[:2]):
        root=ROOT/'evidence'/name/'original-fixtures';report=json.loads((root/'result.json').read_text());reports.append(report)
        for filename,item in report['fixture_manifest'].items():
            path=Path(filename)
            if path.is_absolute() or '..' in path.parts or (root/path).is_symlink() or digest(root/path)!=item['sha256'] or (root/path).stat().st_size!=item['bytes']:raise RuntimeError('Raw witness changed: '+filename)
        if (report['cases_count'],report['packing_count'],report['frozen_fields_count'])!=(64,6,10):raise RuntimeError('Original field coverage differs')
    report=reports[1]
    if not report['all_fields_exact'] or report['exit_code'] or len(report['fixture_manifest'])!=141 or digest(ROOT/'evidence'/NAMES[1]/'original-fixtures/result.json')!=gate['fixture_report_sha256']:raise RuntimeError('Corrected strict gate differs')
    for collection in ('cases','packing','frozen_fields'):
        for old,new in zip(reports[0][collection],reports[1][collection]):
            key='sha256' if collection=='frozen_fields' else 'original_sha256'
            if old['name']!=new['name'] or old[key]!=new[key] or old['bytes']!=new['bytes'] or not new['exact']:raise RuntimeError('Fresh original witness changed')
            if collection=='cases' and (not new['counter_exact'] or new['original_offset_before']!=new['native_offset_before'] or new['original_offset_after']!=new['native_offset_after']):raise RuntimeError('Private counter differs')
    record.update(rng_fields_exact=64,counter_transitions_exact=64,packing_fields_exact=6,frozen_original_fields_exact=10,
                  fixture_files_verified=141,preserved_initial_exit_code=125)
    qualified=json.loads((ROOT/'evidence/native-hc-tiled-loader-r2/result.json').read_text())
    if gate['qualified_artifacts_sha256']!=qualified['artifacts_sha256'] or failed['qualified_artifacts_sha256']!=qualified['artifacts_sha256'] or gate['compiled_source_manifest_sha256']!=digest(SOURCE/'source-manifest.json'):raise RuntimeError('Qualified production binding changed')
    for name,h in qualified['artifacts_sha256'].items():
        if digest(QUALIFIED/name)!=h:raise RuntimeError('Qualified artifact changed: '+name)
    record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    caps=(Path(failed['capsule']),Path(gate['capsule']),ROOT/'capsules/0387fec33a0cef65',ROOT/'capsules/330154f14957d987',ROOT/'capsules'/a.capsule)
    for source in (*caps,ROOT/'capsules/801f56ba21ff5eba',SOURCE):
        manifest=json.loads((source/'source-manifest.json').read_text())
        for name,h in manifest.items():
            if digest(source/name)!=h:raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('sources_verified',{})[str(source)]=len(manifest)
    script='tools/tensorfold-v061/run-hc-check-rng.py'
    old,new=[json.loads((v/'source-manifest.json').read_text()) for v in caps[:2]]
    if sorted(k for k in old if old[k]!=new[k])!=[script] or (caps[0]/script).read_text().replace("'--fmad=false'","'--fmad=true'")!=(caps[1]/script).read_text():raise RuntimeError('Original FMA-only qualification change differs')
    for name,v in zip(NAMES[:2],gates[:2]):
        build=ROOT/'builds'/name
        for artifact,h in v['candidate_artifacts_sha256'].items():
            if digest(build/artifact)!=h:raise RuntimeError('Candidate artifact changed: '+artifact)
    record['candidate_artifacts_sha256']=gate['candidate_artifacts_sha256']
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    before=json.loads((ROOT/'evidence'/NAMES[1]/'reference-before.json').read_text())
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:raise RuntimeError('Reference active')
    for key in ('Config','HostConfig','Image','Id'):
        if current[key]!=before[key]:raise RuntimeError('Reference configuration changed')
    canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
    if canonical(current['Mounts'])!=canonical(before['Mounts']):raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU occupied')
    record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
    if a.postflight:
        prior=json.loads((OUT/'verification.json').read_text())
        if prior['exit_code']:raise RuntimeError('Collection was not verified')
        files=prior['files'];identities=prior['identities']+[prior['supervisor']]
        for name,h in files.items():
            if digest(ROOT/'evidence'/name)!=h:raise RuntimeError('Archived evidence changed: '+name)
        if digest(OUT/'evidence.tar.gz')!=prior['archive_sha256']:raise RuntimeError('Evidence archive changed')
        record.update(archive_sha256=prior['archive_sha256'],archive_bytes=prior['archive_bytes'])
    else:
        files={};identities=[]
        for name in NAMES:
            for path in sorted((ROOT/'evidence'/name).rglob('*')):
                if path.is_symlink():raise RuntimeError('Evidence symlink refused')
                if not path.is_file():continue
                files[str(path.relative_to(ROOT/'evidence'))]=digest(path)
                if path.name.endswith('result.json'):
                    value=json.loads(path.read_text());items=[value.get(k) for k in ('supervisor','child','collector')]+value.get('owned_processes',[])
                    identities.extend(x for x in items if x and 'pid' in x and 'start_ticks' in x)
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
        if record['archive_bytes']>4*1024**3:raise RuntimeError('Archive exceeds transport limit')
        record['archive_sha256']=digest(OUT/'evidence.tar.gz')
    record['exit_code']=0
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();save('postflight.json' if a.postflight else 'verification.json',record);os.close(fd)
print(json.dumps({k:v for k,v in record.items() if k not in ('files','identities')}),flush=True);raise SystemExit(record['exit_code'])
