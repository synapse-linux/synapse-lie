# SPDX-License-Identifier: MIT
"""Build the complete native model and qualify original HC preparation/guards."""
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
        p.error('Expected one owned directory name')
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules'/a.capsule;BASE=ROOT/'capsules/801f56ba21ff5eba'
TESTS=ROOT/'capsules/8da0d3b2344ad47b';RNG=ROOT/'capsules/7336b51df651e5b0'
PRIOR=ROOT/'builds/native-hc-tiled-loader-r2/source';QUALIFIED=ROOT/'builds/native-hc-tiled-loader-r2/cuda'
FROZEN=ROOT/'evidence/native-prefill-upmix-qualification-r1/original-fixtures'
OUT=ROOT/'evidence'/a.attempt;OUT.mkdir(exist_ok=False)
BUILD=ROOT/'builds'/a.attempt;SOURCE=BUILD/'source';CUDA=BUILD/'cuda'
CACHE=ROOT/'cache/tensorfold-v061-baseline-r1'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')

o=module('owned_hc_prompt_observer',PRIOR/'tools/spark-run.py');r=module('owned_hc_prompt_runner',PRIOR/'tools/spark-container.py')
fd=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
record={'started_ns':time.time_ns(),'supervisor':o.identity(os.getpid()),'capsule':str(CAP),
        'scope':'Complete native source/CUDA rebuild, original private HC self-check/byte witnesses and guarded prompt dispatcher; no model forward or performance acceptance',
        'exit_code':125,'errors':[],'arms':[],'model_fusion_activation_qualified':False}
before=None;gate=None;manifests={}
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=o.check_lease(fd,ROOT/'coordination/gpu.lock')
    if (record['lease']['device'],record['lease']['inode'])!=(66306,35395086):raise RuntimeError('Persistent lease identity changed')
    for source in (CAP,BASE,TESTS,RNG,PRIOR):
        m=json.loads((source/'source-manifest.json').read_text());manifests[str(source)]=m
        for name,h in m.items():
            if digest(source/name)!=h:raise RuntimeError('Immutable source changed: '+name)
        record.setdefault('source_files_verified',{})[str(source)]=len(m)
    gate=json.loads((ROOT/'evidence/native-hc-tiled-loader-r2/result.json').read_text())
    if gate['exit_code'] or len(gate['arms'])!=14 or any(v['exit_code'] for v in gate['arms']) or gate['production_files_verified']!=183:
        raise RuntimeError('Preceding full-source model build/qualification differs')
    if digest(PRIOR/'source-manifest.json')!=gate['compiled_source_manifest_sha256']:raise RuntimeError('Preceding source binding differs')
    for name,h in gate['artifacts_sha256'].items():
        if digest(QUALIFIED/name)!=h:raise RuntimeError('Preceding qualified artifact changed')
    record['preceding_artifacts_sha256']=gate['artifacts_sha256']
    rng_gate=json.loads((ROOT/'evidence/native-hc-check-rng-r2/result.json').read_text())
    if rng_gate['exit_code'] or len(rng_gate['arms'])!=10 or any(v['exit_code'] for v in rng_gate['arms']) or rng_gate['rng_fields_exact']!=64 or rng_gate['packing_fields_exact']!=6:
        raise RuntimeError('Native private generator qualification differs')
    frozen=json.loads((FROZEN/'result.json').read_text())
    if frozen['exit_code'] or not frozen['native_original_selfcheck_passed'] or len(frozen['fixture_manifest'])!=66:
        raise RuntimeError('Frozen unchanged-original self-check coverage differs')
    for name,item in frozen['fixture_manifest'].items():
        if (FROZEN/name).stat().st_size!=item['bytes'] or digest(FROZEN/name)!=item['sha256']:raise RuntimeError('Frozen original bytes changed')
    record['frozen_original_report_sha256']=digest(FROZEN/'result.json')
    if o.reference_processes() or o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU/reference already active')
    before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-before.json',before)
    if before['State']['Running'] or before['State']['Pid']:raise RuntimeError('Reference must stay stopped')
    fs=os.statvfs(ROOT);record['free_disk_bytes_before']=fs.f_bavail*fs.f_frsize
    if record['free_disk_bytes_before']<12*1024**3:raise RuntimeError('Insufficient persistent evidence space')
    BUILD.mkdir(exist_ok=False);shutil.copytree(PRIOR,SOURCE);manifest=dict(manifests[str(PRIOR)])
    for source in (RNG,TESTS,CAP):
        for name,h in manifests[str(source)].items():
            target=SOURCE/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((source/name).read_bytes());manifest[name]=h
    runtime=lambda names:sorted(n for n in names if n.startswith(('src/','include/','kernels/')) or n in ('CMakeLists.txt','tools/cuda-bench.c'))
    old=manifests[str(PRIOR)];old_runtime=runtime(old);changed=sorted(n for n in old_runtime if old[n]!=manifest[n])
    expected=sorted(('CMakeLists.txt','include/lie/cuda_linear_layer.h','include/lie/cuda_attn_layer.h','include/lie/cuda_head.h','include/lie/cuda_qwen_graph.h',
                     'src/cuda_linear_contract.c','src/cuda_linear_layer.c','src/cuda_attn_layer_contract.c','src/cuda_attn_layer.c','src/cuda_head_contract.c','src/cuda_head.c','src/cuda_qwen_graph_contract.c','src/cuda_qwen_graph.c'))
    if len(old_runtime)!=183 or changed!=expected or len(runtime(manifest))!=192:raise RuntimeError('Runtime changes extend beyond explicit HC integration')
    added=sorted(set(runtime(manifest))-set(old_runtime))
    expected_added=sorted(('include/lie/cuda_hc_check_rng.h','src/cuda_hc_check_rng_contract.c','kernels/cuda/hc_check_rng.cu',
                           'include/lie/cuda_hc_prompt.h','src/cuda_hc_prompt_contract.c','src/cuda_hc_prompt.c','src/cuda_hc_selfcheck.c','src/cuda_hc_selfcheck_internal.h','kernels/cuda/hc_selfcheck.cu'))
    if added!=expected_added:raise RuntimeError('Unexpected additional runtime source')
    (SOURCE/'source-manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
    record.update(compiled_source=str(SOURCE),compiled_source_manifest_sha256=digest(SOURCE/'source-manifest.json'),
                  preceding_runtime_files_verified=183,production_files_verified=192,runtime_changes=changed,runtime_additions=added,
                  original_numerical_kernels_preserved=True,reactive_runtime_preserved=True)
    mounts=[(str(path),str(path),False) for path in (CAP,BASE,TESTS,RNG,PRIOR,QUALIFIED,SOURCE,FROZEN)]+[(str(path),str(path),True) for path in (OUT,BUILD,CACHE)]
    env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TENSORFOLD_NO_UPDATE_CHECK':'1',
         'TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2',
         'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
    def arm(name,argv,gpu=False):
        proof=OUT/name;proof.mkdir();record['arms'].append({'name':name,'argv':argv});save('result.json',record)
        code=r.run(ROOT,PRIOR,proof,argv,mounts=mounts,env=env if gpu else dict(env,CUDA_VISIBLE_DEVICES=''),
                   gpu=gpu,budget_mib=6144,timeout=3600,lease_fd=fd,thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code']=code;save('result.json',record)
        if code:raise RuntimeError('HC prompt qualification failed: '+name)
    def commands(name,items):
        body='import json,subprocess,sys\ncommands='+repr(items)+'\nfor argv in commands:\n code=subprocess.run(argv).returncode\n print(json.dumps({"argv":argv,"exit_code":code}),flush=True)\n if code:sys.exit(code)\n'
        arm(name,['python3','-B','-c',body])
    targets=['test-qwen-graph-owner','test-linear-layer','test-attn-layer','test-model-io','test-hc','test-hc-prompt','test-hc-selfcheck-owner',
             'test-hc-check-rng-contract','test-hc-prefill-upmix-contract','test-round','test-flow','test-generation']
    pattern='^(qwen-graph-owner-cpu|linear-layer-contract-cpu|attn-layer-contract-cpu|model-io-contract-cpu|hc-contract-cpu|hc-prompt-contract-cpu|hc-selfcheck-owner-cpu|hc-check-rng-contract-cpu|hc-prefill-upmix-contract-cpu|reactive-round-cpu|reactive-flow|reactive-generation-cpu)$'
    for mode,sanitizer in (('Debug',False),('Release',False),('ASAN',True)):
        directory=BUILD/('cpu-'+mode.lower())
        commands('cpu-'+mode.lower(),[
            ['cmake','-S',str(SOURCE),'-B',str(directory),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DBUILD_TESTING=ON',
             '-DCMAKE_BUILD_TYPE='+('Debug' if sanitizer else mode),'-DLIE_SANITIZERS='+('ON' if sanitizer else 'OFF')],
            ['cmake','--build',str(directory),'--parallel','2','--target',*targets],
            ['ctest','--test-dir',str(directory),'--output-on-failure','-R',pattern]])
    artifacts=('synapse-lie-bench','test-cuda-hc-prompt-qualification','test-cuda-hc-tiled-weights','test-cuda-layer-guards','test-cuda-forward-capture','test-cuda-qsa-score','test-cuda-moe')
    commands('cuda-build',[
        ['cmake','-S',str(SOURCE),'-B',str(CUDA),'-DLIE_CORE_ONLY=ON','-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON',
         '-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=ON','-DCMAKE_BUILD_TYPE=Release'],
        ['cmake','--build',str(CUDA),'--parallel','2','--target',*artifacts]])
    record['artifacts_sha256']={name:digest(CUDA/name) for name in artifacts};save('result.json',record)
    script="""import json,shlex,subprocess,sys
from pathlib import Path
source=Path(SOURCE_VALUE);cuda=Path(CUDA_VALUE);build=Path(BUILD_VALUE)
def expand(items):
    for item in items:
        if item.startswith('@'):yield from expand(shlex.split((cuda/item[1:]).read_text()))
        else:yield item
obj=build/'hc-prompt-asan.o';exe=build/'hc-prompt-asan'
argv=['cc','-O1','-g','-Wall','-Wextra','-Werror','-std=c17','-D_POSIX_C_SOURCE=200809L','-fsanitize=address,undefined',
      '-fno-omit-frame-pointer','-I'+str(source/'include'),'-I/usr/local/cuda/include','-c',str(source/'tests/cuda_hc_prompt_qualification.c'),'-o',str(obj)]
commands=[argv]
old=list(expand(shlex.split((cuda/'CMakeFiles/test-cuda-hc-prompt-qualification.dir/link.txt').read_text())))
link=[];i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(exe)]);i+=2;continue
    if item=='CMakeFiles/test-cuda-hc-prompt-qualification.dir/tests/cuda_hc_prompt_qualification.c.o':link.append(str(obj))
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(cuda/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(cuda/item))
    else:link.append(item)
    i+=1
link.extend(['-fsanitize=address,undefined']);commands.append(link)
for argv in commands:
    code=subprocess.run(argv).returncode;print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
    if code:sys.exit(code)
""".replace('SOURCE_VALUE',repr(str(SOURCE))).replace('CUDA_VALUE',repr(str(CUDA))).replace('BUILD_VALUE',repr(str(BUILD)))
    arm('asan-driver-build',['python3','-B','-c',script])
    record['observer_artifacts_sha256']={'hc-prompt-asan':digest(BUILD/'hc-prompt-asan')}
    for suffix,exe in (('ordinary',CUDA/'test-cuda-hc-prompt-qualification'),('asan',BUILD/'hc-prompt-asan')):
        destination=OUT/('fields-'+suffix);destination.mkdir()
        arm('original-selfcheck-'+suffix,[str(exe),str(FROZEN),str(destination)],True)
    for tool in ('memcheck','initcheck','racecheck','synccheck'):
        destination=OUT/('fields-'+tool);destination.mkdir()
        arm('original-selfcheck-'+tool,['compute-sanitizer','--tool',tool,'--error-exitcode','99',str(CUDA/'test-cuda-hc-prompt-qualification'),str(FROZEN),str(destination)],True)
    witnesses={}
    for directory in sorted(OUT.glob('fields-*')):
        files=list(directory.glob('*.bin'))
        if len(files)!=30:raise RuntimeError('Actual self-check witness coverage differs')
        for path in files:witnesses[str(path.relative_to(OUT))]={'bytes':path.stat().st_size,'sha256':digest(path)}
    save('field-manifest.json',witnesses)
    record.update(original_selfcheck_fields_exact=30,actual_selfcheck_passed=True,guard_cases_passed=6,process_device_cache_passed=True,
                  raw_witnesses_verified=len(witnesses),field_manifest_sha256=digest(OUT/'field-manifest.json'),exit_code=0)
except BaseException as error:record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    try:
        o.check_lease(fd,ROOT/'coordination/gpu.lock')
        after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0];save('reference-after.json',after)
        if after['State']['Running'] or after['State']['Pid']:raise RuntimeError('Reference state changed')
        if before:
            for key in ('Config','HostConfig','Image','Id'):
                if before[key]!=after[key]:raise RuntimeError('Reference configuration changed: '+key)
            canonical=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
            if canonical(before['Mounts'])!=canonical(after['Mounts']):raise RuntimeError('Reference mounts changed')
        for source,m in manifests.items():
            for name,h in m.items():
                if digest(Path(source)/name)!=h:raise RuntimeError('Immutable source changed after qualification')
        if (SOURCE/'source-manifest.json').exists():
            if digest(SOURCE/'source-manifest.json')!=record['compiled_source_manifest_sha256']:raise RuntimeError('New source manifest changed')
            for name,h in json.loads((SOURCE/'source-manifest.json').read_text()).items():
                if digest(SOURCE/name)!=h:raise RuntimeError('Compiled source changed')
        if gate:
            for name,h in gate['artifacts_sha256'].items():
                if digest(QUALIFIED/name)!=h:raise RuntimeError('Preceding artifact changed')
        for name,h in record.get('artifacts_sha256',{}).items():
            if digest(CUDA/name)!=h:raise RuntimeError('New artifact changed')
        for name,h in record.get('observer_artifacts_sha256',{}).items():
            if digest(BUILD/name)!=h:raise RuntimeError('Observer artifact changed')
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True,sources_and_artifacts_preserved=True)
    except BaseException as error:
        record['errors'].append({'phase':'postflight','type':type(error).__name__,'message':str(error)});record['exit_code']=125
    record['ended_ns']=time.time_ns();save('result.json',record);os.close(fd)
print(json.dumps(record),flush=True);raise SystemExit(record['exit_code'])
