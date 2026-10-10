# SPDX-License-Identifier: MIT
"""Independent postflight after the retired native MoE collector."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--collection',required=True)
p.add_argument('--observer-attempt',action='append',default=[],
               help='Also verify a collected selected-decode observer executable and immutable compiled sources')
p.add_argument('--qualification-attempt',action='append',default=[],help='Verify additional qualified CUDA artifacts and their immutable source capsule')
p.add_argument('--parity-attempt',action='append',default=[],help='Verify a collected paired full-output campaign and its bound native executable')
a=p.parse_args()
for name in (a.collection,*a.observer_attempt,*a.qualification_attempt,*a.parity_attempt):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.','..'):
        p.error('Expected a single owned collection or observer directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
OUT=ROOT/'evidence'/a.collection
CAP=ROOT/'capsules/40a0ef04e4f8f47d'
spec=importlib.util.spec_from_file_location('moe_postflight_observer',CAP/'tools/spark-run.py')
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
record={'started_ns':time.time_ns(),'exit_code':125,'errors':[]}
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    assert (record['lease']['device'],record['lease']['inode'])==(66306,35395086)
    record['lease_free_before_acquisition']=True
    v=json.loads((OUT/'verification.json').read_text());assert v['exit_code']==0
    identities={(v['collector']['pid'],v['collector']['start_ticks']):v['collector']}
    for name,digest in v['files'].items():
        path=ROOT/'evidence'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
        if path.name.endswith('result.json'):
            result=json.loads(path.read_text())
            candidates=[result.get(k) for k in ('supervisor','child','collector')]+result.get('owned_processes',[])
            for process in candidates:
                if process and 'pid' in process and 'start_ticks' in process:
                    identities[(process['pid'],process['start_ticks'])]=process
    for (pid,ticks),process in identities.items():
        current=o.identity(pid)
        assert not current or current['start_ticks']!=ticks,process
    record['owned_identities_absent_including_collector']=len(identities)
    current=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
    previous=json.loads((ROOT/'evidence/native-moe-decode-r2/reference-before.json').read_text())
    assert not current['State']['Running'] and not current['State']['Pid']
    for key in ('Config','HostConfig','Image','Id'):assert current[key]==previous[key],key
    canonical=lambda mounts:sorted(json.dumps(m,sort_keys=True,separators=(',',':')) for m in mounts)
    assert canonical(current['Mounts'])==canonical(previous['Mounts'])
    assert not o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
    qualified=json.loads((ROOT/'evidence/native-moe-policy-r2/result.json').read_text())
    assert qualified['exit_code']==0
    for name,digest in qualified['artifacts_sha256'].items():
        assert hashlib.sha256((ROOT/'builds/native-moe-policy-r2/cuda'/name).read_bytes()).hexdigest()==digest,name
    record['qualified_artifacts_sha256']=qualified['artifacts_sha256']
    additional={}
    for name in a.qualification_attempt:
        relative=name+'/result.json';assert relative in v['files'],relative
        q=json.loads((ROOT/'evidence'/relative).read_text())
        assert q['exit_code']==0 and len(q['arms'])==10 and all(arm['exit_code']==0 for arm in q['arms']),name
        assert q['production_changes']==['src/cuda_qmm_contract.c'] and q['production_files_unchanged']==178 and q['reactive_runtime_preserved'],name
        source=Path(q['capsule']);assert source.parent==ROOT/'capsules' and source.name in v['capsules'],source
        manifest=json.loads((source/'source-manifest.json').read_text())
        for path,digest in manifest.items():assert hashlib.sha256((source/path).read_bytes()).hexdigest()==digest,path
        for path,digest in q['artifacts_sha256'].items():assert hashlib.sha256((ROOT/'builds'/name/'cuda'/path).read_bytes()).hexdigest()==digest,path
        additional[name]={'artifacts_sha256':q['artifacts_sha256'],'source_files_verified':len(manifest),'reactive_runtime_preserved':True}
    record['additional_qualifications_verified']=additional
    observers={}
    for name in a.observer_attempt:
        relative=name+'/result.json'
        assert relative in v['files'],relative
        observed=json.loads((ROOT/'evidence'/relative).read_text())
        assert observed['exit_code']==0 and all(arm['exit_code']==0 for arm in observed['arms']),name
        source=Path(observed['capsule']);assert source.parent==ROOT/'capsules',source
        manifest=json.loads((source/'source-manifest.json').read_text())
        assert source.name in v['capsules'],source.name
        for path,digest in manifest.items():
            assert hashlib.sha256((source/path).read_bytes()).hexdigest()==digest,path
        build_name=observed.get('reused_build',{}).get('attempt',name)
        assert build_name and all(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in build_name) and build_name not in ('.','..')
        subdir=observed.get('reused_build',{}).get('build_subdir','release');assert subdir in ('release','cuda'),subdir
        executable=ROOT/'builds'/build_name/subdir/'test-cuda-forward-capture'
        digest=hashlib.sha256(executable.read_bytes()).hexdigest()
        assert digest==observed['artifacts_sha256']['test-cuda-forward-capture'],name
        if 'reused_build' in observed:
            assert digest==observed['reused_build']['executable_sha256'],name
            build_source=Path(observed['reused_build']['capsule'])
            assert build_source.parent==ROOT/'capsules' and build_source.name in v['capsules'],build_source
            build_manifest=json.loads((build_source/'source-manifest.json').read_text())
            compiled=[path for path in manifest if path.startswith(('src/','include/','kernels/')) or path in ('CMakeLists.txt','tools/cuda-bench.c','tests/cuda_forward_capture.c')]
            for path in compiled:
                assert manifest[path]==build_manifest[path],path
                assert hashlib.sha256((build_source/path).read_bytes()).hexdigest()==manifest[path],path
            assert len(compiled)==observed['reused_build']['compiled_files_identical'],name
        observers[name]={'executable':str(executable),'sha256':digest,'source_files_verified':len(manifest)}
    record['observer_artifacts_verified']=observers
    parity={}
    for name in a.parity_attempt:
        relative=name+'/result.json';assert relative in v['files'],relative
        q=json.loads((ROOT/'evidence'/relative).read_text())
        assert q['exit_code'] in (0,125) and len(q['arms'])==2 and all(arm['exit_code']==0 for arm in q['arms']),name
        executable=Path(q['arms'][0]['argv'][0]);assert executable.parent.parent.parent==ROOT/'builds',executable
        assert hashlib.sha256(executable.read_bytes()).hexdigest()==q['native_executable_sha256'],name
        parity[name]={'executable':str(executable),'sha256':q['native_executable_sha256'],'quality_qualified':q['all_full_ids_equal'],'controller_exit':q['exit_code']}
    record['parity_artifacts_verified']=parity
    old=ROOT/'builds/native-forward-norm-r1/release/synapse-lie-bench'
    record['previous_native_executable_sha256']=hashlib.sha256(old.read_bytes()).hexdigest()
    assert record['previous_native_executable_sha256']=='7b96b3066cc8d8b3def86aa77d20f68320f5a128add114871bb93db7121ca63a'
    record['archive_sha256']=hashlib.sha256((OUT/'evidence.tar.gz').read_bytes()).hexdigest()
    assert record['archive_sha256']==v['archive_sha256']
    record.update(exit_code=0,gpu_free=True,reference_stopped=True,reference_configuration_preserved=True,
                  files_verified=len(v['files']),capsules_verified=len(v['capsules']))
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();os.close(fd)
    with (OUT/'postflight.json').open('x') as output:output.write(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
