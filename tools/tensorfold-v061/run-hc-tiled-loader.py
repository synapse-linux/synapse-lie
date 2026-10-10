# SPDX-License-Identifier: MIT
"""Qualify original HC layouts and C17 loading/accounting on dedicated .158."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import time

p=argparse.ArgumentParser(description=__doc__)
for key in ('capsule','attempt'):p.add_argument('--'+key,required=True)
a=p.parse_args()
for value in (a.capsule,a.attempt):
    if not value or value in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        p.error('Expected a single owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba';CANDIDATE=ROOT/'capsules/e9b64519004f7140'
PRIOR=ROOT/'builds/native-router-qualification-r1/source';QUALIFIED=ROOT/'builds/native-router-qualification-r1/cuda'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;SOURCE=BUILD/'source';CUDA=BUILD/'cuda'
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')

o=module('owned_tiled_observer',PRIOR/'tools/spark-run.py');r=module('owned_tiled_runner',PRIOR/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),'scope':
        'All97 original HC tiled/fragment packing and selected GPU weight-owner loads; no model numerical forward or performance acceptance',
        'exit_code':125,'errors':[],'arms':[],'prefill_upmix_model_selected':False}
before=None;gate=None;manifests={}
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Lease identity changed')
    for source in (CAP,BASE,CANDIDATE,PRIOR):
        m=json.loads((source/'source-manifest.json').read_text());manifests[str(source)]=m
        for name,h in m.items():
            if digest(source/name)!=h:raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('source_files_verified',{})[str(source)]=len(m)
    gate=json.loads((ROOT/'evidence/native-router-qualification-r1/result.json').read_text())
    if gate['exit_code'] or len(gate['arms'])!=13 or any(v['exit_code'] for v in gate['arms']) or digest(PRIOR/'source-manifest.json')!=gate['compiled_source_manifest_sha256']:
        raise RuntimeError('Qualified production binding differs')
    for name,h in gate['artifacts_sha256'].items():
        if digest(QUALIFIED/name)!=h:raise RuntimeError('Qualified artifact changed')
    record['preceding_artifacts_sha256']=gate['artifacts_sha256']
    prior_candidate=json.loads((ROOT/'evidence/native-prefill-upmix-qualification-r1/result.json').read_text())
    if prior_candidate['exit_code'] or prior_candidate['primitive_fields_exact']!=30:raise RuntimeError('Preceding numerical candidate is unqualified')
    if o.reference_processes() or o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU/reference already active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must remain stopped')
    free=os.statvfs(ROOT)
    if free.f_bavail*free.f_frsize<8*1024**3:raise RuntimeError('Insufficient persistent qualification space')
    BUILD.mkdir(exist_ok=False);shutil.copytree(PRIOR,SOURCE);manifest=dict(manifests[str(PRIOR)])
    for source in (CANDIDATE,CAP):
        for name,h in manifests[str(source)].items():
            target=SOURCE/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((source/name).read_bytes());manifest[name]=h
    old=manifests[str(PRIOR)];runtime=[name for name in old if name.startswith(('src/','include/','kernels/')) or name in ('CMakeLists.txt','tools/cuda-bench.c')]
    changed=sorted(name for name in runtime if manifest[name]!=old[name])
    expected=sorted(('CMakeLists.txt','include/lie/weights.h','include/lie/qwen_hc_weights.h','include/lie/cuda_qwen_weights.h',
                     'src/models/qwen_hc_weights.c','src/models/qwen_model_weights.c','src/cuda_qwen_weights.c'))
    if len(runtime)!=179 or changed!=expected:raise RuntimeError('Changes extend beyond HC weight ownership/accounting')
    (SOURCE/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    record.update(compiled_source=str(SOURCE),compiled_source_manifest_sha256=digest(SOURCE/'source-manifest.json'),
                  runtime_changes=changed,preceding_runtime_files_verified=len(runtime),
                  production_files_verified=len([n for n in manifest if n.startswith(('src/','include/','kernels/')) or n in ('CMakeLists.txt','tools/cuda-bench.c')]),
                  original_cuda_numerical_files_unchanged=True,reactive_runtime_preserved=True)
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,CANDIDATE,PRIOR,QUALIFIED,SOURCE,MODEL.parents[1])]+[
        (str(path),str(path),True) for path in (OUT,BUILD,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
         'TENSORFOLD_NO_UPDATE_CHECK':'1','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),
         'MAX_JOBS':'2','ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    def arm(name,argv,gpu=False,budget=6144):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,PRIOR,proof,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),
                   gpu=gpu,budget_mib=budget,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('HC tiled qualification failed: '+name)
    def commands(name,items):
        script='import json,subprocess,sys\ncommands='+repr(items)+'\nfor argv in commands:\n code=subprocess.run(argv).returncode\n print(json.dumps({"argv":argv,"exit_code":code}),flush=True)\n if code:sys.exit(code)\n'
        arm(name,['python3','-B','-c',script])
    targets=['test-affine4-tiled','test-cuda-weight-owner','test-qwen-model-weights','test-qwen-hc-weights','test-qwen-graph-owner',
             'test-weights','test-hc','test-hc-prefill-upmix-contract','test-round','test-flow','test-generation']
    pattern='^(affine4-tiled-contract-cpu|cuda-weight-owner-cpu-fixture|qwen-model-weight-catalogue-cpu|qwen-hc-weights-cpu|qwen-graph-owner-cpu|weights-synthetic|hc-contract-cpu|hc-prefill-upmix-contract-cpu|reactive-round-cpu|reactive-flow|reactive-generation-cpu)$'
    for mode,sanitizer in (('Debug',False),('Release',False),('ASAN',True)):
        directory=BUILD/('cpu-'+mode.lower())
        commands('cpu-'+mode.lower(),[
            ['cmake','-S',str(SOURCE),'-B',str(directory),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DBUILD_TESTING=ON',
             '-DCMAKE_BUILD_TYPE='+('Debug' if sanitizer else mode),'-DLIE_SANITIZERS='+('ON' if sanitizer else 'OFF')],
            ['cmake','--build',str(directory),'--parallel','2','--target',*targets],
            ['ctest','--test-dir',str(directory),'--output-on-failure','-R',pattern]])
    commands('cuda-build',[
        ['cmake','-S',str(SOURCE),'-B',str(CUDA),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON',
         '-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
        ['cmake','--build',str(CUDA),'--parallel','2','--target','synapse-lie-bench','test-cuda-hc-tiled-weights','test-cuda-layer-guards',
         'test-cuda-forward-capture','test-cuda-qsa-score','test-cuda-moe']])
    record['artifacts_sha256']={name:digest(CUDA/name) for name in ('synapse-lie-bench','test-cuda-hc-tiled-weights','test-cuda-layer-guards',
                                                                       'test-cuda-forward-capture','test-cuda-qsa-score','test-cuda-moe')}
    oracle=OUT/'original-layouts'
    arm('original-capture',['python3','-B',str(CAP/'tools/tensorfold-v061/capture-original-hc-layouts.py'),
        '--source-root',str(BASE),'--model',str(MODEL),'--output',str(oracle)],True)
    original=json.loads((oracle/'result.json').read_text())
    if original['exit_code'] or original['hc_connections']!=97 or original['files_count']!=1164 or original['matrices_count']!=388:
        raise RuntimeError('Original HC corpus coverage differs')
    command=[str(CUDA/'test-cuda-hc-tiled-weights'),str(MODEL),str(oracle)]
    arm('all97-host-packing',command+['host'])
    arm('selected-device-loads',command+['device'],True)
    # C fixture/parser/lifetimes are instrumented; unchanged CUDA primitives
    # retain their separate numerical qualification and device sanitizer gates.
    script="""import shlex,subprocess,sys
from pathlib import Path
source=Path(SOURCE_VALUE);cuda=Path(CUDA_VALUE);build=Path(BUILD_VALUE)
def expand(items):
    for item in items:
        if item.startswith('@'):yield from expand(shlex.split((cuda/item[1:]).read_text()))
        else:yield item
obj=build/'hc-tiled-asan.o';exe=build/'hc-tiled-asan'
argv=['cc','-O1','-g','-Wall','-Wextra','-Werror','-std=c17','-D_POSIX_C_SOURCE=200809L','-fsanitize=address,undefined',
      '-fno-omit-frame-pointer','-I'+str(source/'include'),'-I/usr/local/cuda/include','-c',str(source/'tests/cuda_hc_tiled_weights.c'),'-o',str(obj)]
subprocess.run(argv,check=True)
old=list(expand(shlex.split((cuda/'CMakeFiles/test-cuda-hc-tiled-weights.dir/link.txt').read_text())))
link=[];i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(exe)]);i+=2;continue
    if item=='CMakeFiles/test-cuda-hc-tiled-weights.dir/tests/cuda_hc_tiled_weights.c.o':link.append(str(obj))
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(cuda/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(cuda/item))
    else:link.append(item)
    i+=1
link.extend(['-fsanitize=address,undefined']);subprocess.run(link,check=True)
""".replace('SOURCE_VALUE',repr(str(SOURCE))).replace('CUDA_VALUE',repr(str(CUDA))).replace('BUILD_VALUE',repr(str(BUILD)))
    arm('asan-fixture-build',['python3','-B','-c',script])
    arm('all97-host-asan',[str(BUILD/'hc-tiled-asan'),str(MODEL),str(oracle),'host'])
    arm('selected-device-asan',[str(BUILD/'hc-tiled-asan'),str(MODEL),str(oracle),'device'],True)
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        arm('selected-device-'+tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99',*command,'device'],True)
    for filename,item in original['files'].items():
        if (oracle/filename).stat().st_size!=item['bytes'] or digest(oracle/filename)!=item['sha256']:
            raise RuntimeError('Original layout witness changed')
    record.update(original_layout_files_verified=1164,all97_host_fields_exact=True,selected108_device_fields_exact=True,
                  original_layout_report_sha256=digest(oracle/'result.json'),exit_code=0)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
            canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        for source,m in manifests.items():
            for name,h in m.items():
                if digest(Path(source)/name)!=h:raise RuntimeError('Immutable source changed after qualification')
        if (SOURCE/'source-manifest.json').exists():
            if digest(SOURCE/'source-manifest.json')!=record['compiled_source_manifest_sha256']:
                raise RuntimeError('Compiled source manifest changed after qualification')
            for name,h in json.loads((SOURCE/'source-manifest.json').read_text()).items():
                if digest(SOURCE/name)!=h:raise RuntimeError('Compiled source changed after qualification')
        if gate:
            for name,h in gate['artifacts_sha256'].items():
                if digest(QUALIFIED/name)!=h:raise RuntimeError('Preceding qualified artifact changed')
        for name,h in record.get('artifacts_sha256',{}).items():
            if digest(CUDA/name)!=h:raise RuntimeError('New qualified artifact changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True,sources_and_artifacts_preserved=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
