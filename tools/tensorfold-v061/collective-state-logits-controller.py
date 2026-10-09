# SPDX-License-Identifier: MIT
"""Leased .158 actual five-stream C1 State/logit diagnostic; never a timing run."""

from pathlib import Path
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules/native-integrated-ecf60aaf-r1'
BASE = ROOT/'capsules/801f56ba21ff5eba'
PRIOR = ROOT/'evidence/mlx-current-correctness-67cbe72f-r1'
PROMPTS = {
    8192: ('evidence/tensorfold-v061-c-entry-r3/inputs/context_8192_t0.tokens',
           '19aea64c0714ecc60ee86d77620a3b3ae679403ee93134c919890f119e0f5374'),
    65536: ('evidence/tensorfold-v061-c-entry-r3/inputs/context_65536_t0.tokens',
            '557ecc3f757d20c7bc82831d9f9fc65fcead63255faa41121b6acced75cb811b'),
}
REUSE_SOURCE = ROOT/'capsules/mlx-collective-c1-r1-source'
REUSE_BUILD = ROOT/'build/mlx-collective-c1-r1'
REUSE_OUT = ROOT/'evidence/mlx-collective-state-logits-8k-r1'
REUSE_MANIFEST_SHA = '7ff4205a12291bf0011089cdb8403e4bb7fb7340337aeb16846b101d23ca1646'
REUSE_BINARY_SHA = 'bbe16a2260d26b38af468e455f0afb1c11279c9630d3b4e62af611abcde57d14'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
LOCK = ROOT/'coordination/gpu.lock'
OUT = None
SOURCE = None
BUILD = None
OVERLAY = {'CMakeLists.txt','src/cuda_qwen_collective.c','tools/cuda-bench.c',
           'tools/cuda-bench-original.h','tools/cuda-bench-collective.h'}


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


def model_stats():
    return {p.name: (p.stat().st_dev, p.stat().st_ino, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(MODEL.iterdir()) if p.is_file()}


def expected_fields():
    names = {f'logits-{i:03d}.bin' for i in range(256)}
    for kind in ('prefill', 'decode'):
        for layer in range(48):
            if layer % 4 != 3:
                names.update({f'{kind}-layer-{layer:02d}-recurrent.bin',
                              f'{kind}-layer-{layer:02d}-conv.bin'})
    for kind in ('prefill', 'decode'):
        for layer in range(3, 48, 4):
            for field in ('k', 'v', 'ks', 'vs', 'ikc', 'pooled'):
                names.add(f'{kind}-layer-{layer:02d}-{field}.bin')
        names.update({kind+'-ple-tail.bin', kind+'-history.bin'})
    for layer in range(48):
        if layer % 4 != 3:
            for field in ('k','v','g','beta'):
                names.add(f'decode-pending-layer-{layer:02d}-{field}.bin')
    if len(names) != 692:
        raise RuntimeError('Actual C1 collective field-name plan is incomplete')
    return names


def stage_source(payload):
    baseline=payload['remote_baseline']
    paths=[p for name in ('src','include','kernels') for p in (ROOT/name).rglob('*') if p.is_file()]
    paths.extend(ROOT/name for name in ('CMakeLists.txt','tools/cuda-bench.c',
                 'tools/cuda-bench-original.h','tools/cuda-bench-collective.h'))
    current={str(p.relative_to(ROOT)):digest(p) for p in paths}
    if len(current)!=732 or current!=baseline:
        raise RuntimeError('Remote source baseline differs from read-only preflight')
    if SOURCE.exists() or BUILD.exists():
        raise RuntimeError('Owned source/build attempt already exists')
    SOURCE.mkdir()
    for name in ('cmake','src','include','kernels','tools'):
        shutil.copytree(ROOT/name,SOURCE/name,symlinks=False)
    third='third_party/cpython-f6650f9ad7-json-float'
    (SOURCE/'third_party').mkdir()
    shutil.copytree(ROOT/third,SOURCE/third,symlinks=False)
    (SOURCE/'CMakeLists.txt').write_bytes((ROOT/'CMakeLists.txt').read_bytes())
    if set(payload['overlay'])!=OVERLAY or set(payload['overlay_sha256'])!=OVERLAY:
        raise RuntimeError('Source overlay differs from reviewed scope')
    for name in sorted(OVERLAY):
        raw=base64.b64decode(payload['overlay'][name],validate=True)
        if hashlib.sha256(raw).hexdigest()!=payload['overlay_sha256'][name]:
            raise RuntimeError('Overlay digest differs: '+name)
        (SOURCE/name).write_bytes(raw)
    manifest={str(p.relative_to(SOURCE)):digest(p)
              for p in SOURCE.rglob('*') if p.is_file()}
    for name in OVERLAY:
        if manifest[name]!=payload['overlay_sha256'][name]:
            raise RuntimeError('Staged source changed: '+name)
    save('compiled-source-manifest.json',manifest)
    BUILD.mkdir()
    return {'files':len(manifest),'manifest_sha256':digest(OUT/'compiled-source-manifest.json'),
            'overlay_sha256':payload['overlay_sha256']}


def reuse_source(payload):
    if not REUSE_SOURCE.is_dir() or not REUSE_BUILD.is_dir() or not REUSE_OUT.is_dir():
        raise RuntimeError('Pinned C1 source/build/evidence is missing')
    prior=json.loads((REUSE_OUT/'run.json').read_text())
    if prior['exit_code']!=0 or prior['compiled_source']['manifest_sha256']!=REUSE_MANIFEST_SHA or \
       prior['native_binary_sha256']!=REUSE_BINARY_SHA or prior['source_commit']!=payload['engine_source_commit']:
        raise RuntimeError('Pinned C1 model build provenance differs')
    manifest_file=REUSE_OUT/'compiled-source-manifest.json'
    if digest(manifest_file)!=REUSE_MANIFEST_SHA or digest(REUSE_BUILD/'synapse-lie-bench')!=REUSE_BINARY_SHA:
        raise RuntimeError('Pinned C1 source manifest or binary differs')
    manifest=json.loads(manifest_file.read_text())
    if len(manifest)!=1070 or set(payload['overlay_sha256'])!=OVERLAY:
        raise RuntimeError('Pinned C1 compiled-source inventory differs')
    for name,sha in manifest.items():
        if digest(REUSE_SOURCE/name)!=sha:
            raise RuntimeError('Pinned C1 source changed: '+name)
    for name,sha in payload['overlay_sha256'].items():
        if manifest[name]!=sha:
            raise RuntimeError('Current local overlay differs from pinned C1 build: '+name)
    (OUT/'compiled-source-manifest.json').write_bytes(manifest_file.read_bytes())
    return {'files':len(manifest),'manifest_sha256':REUSE_MANIFEST_SHA,
            'overlay_sha256':payload['overlay_sha256'],'reused_build_sha256':REUSE_BINARY_SHA}


BUILD_SCRIPT = r'''
from pathlib import Path
import json,os,shlex,subprocess,sys
root=Path(os.environ['LIE_CAPTURE_BUILD_ROOT'])
build=Path(os.environ['LIE_CAPTURE_BUILD_TREE'])
out=Path(os.environ['LIE_CAPTURE_BUILD_OUT'])
reuse=os.environ.get('LIE_CAPTURE_REUSE')=='1'
commands=([['cmake','-S',str(root),'-B',str(build),'-DLIE_CORE_ONLY=ON',
           '-DLIE_TARGET_PLATFORM=dgx-spark','-DLIE_CUDA_KERNELS=ON',
           '-DCMAKE_CUDA_ARCHITECTURES=121','-DBUILD_TESTING=OFF','-DCMAKE_BUILD_TYPE=Release'],
          ['cmake','--build',str(build),'--parallel','2','--target','synapse-lie-bench']] if not reuse else [])
commands.append(['cc','-O1','-g','-Wall','-Wextra','-Werror','-std=gnu17','-UNDEBUG',
           '-DLIE_CAPTURE_PROMPT='+os.environ['LIE_CAPTURE_PROMPT'],
           '-I'+str(root/'include'),'-I'+str(root/'src'),'-I/usr/local/cuda/include',
           '-c',str(out/'observer.c'),'-o',str(out/'observer.o')])
results=[]
stages=('observer-compile',) if reuse else ('configure','model-build','observer-compile')
for stage,argv in zip(stages,commands):
    code=subprocess.run(argv,cwd=build).returncode
    results.append({'stage':stage,'command':argv,'exit_code':code})
    (out/'build-commands.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'stage':stage,'exit_code':code}),flush=True)
    if code:sys.exit(code)
def expanded(items):
    for item in items:
        if item.startswith('@'):
            yield from expanded(shlex.split((build/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((build/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
link=[];inserted=0;output=0;i=0
while i<len(old):
    item=old[i]
    if item.startswith('-Wl,--dependency-file='):i+=1;continue
    if item=='-o':link.extend(['-o',str(out/'observed-bench')]);output+=1;i+=2;continue
    if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':
        link.extend([str(build/item),str(out/'observer.o')]);inserted+=1
    elif item.startswith('lib') and item.endswith('.a'):link.append(str(build/item))
    elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(build/item))
    elif item=='/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart.so':
        cuda_runtime=Path('/usr/local/cuda/targets/sbsa-linux/lib/libcudart.so')
        if not cuda_runtime.is_file():raise RuntimeError('CUDA runtime missing in observer container')
        link.append(str(cuda_runtime))
    else:link.append(item)
    i+=1
if inserted!=1 or output!=1:raise RuntimeError('Current benchmark link shape differs')
link.extend(['-Wl,--wrap=lie_cuda_qwen_collective_step',
             '-Wl,--wrap=lie_cuda_sampling_streams_begin'])
code=subprocess.run(link,cwd=build).returncode
results.append({'stage':'observer-link','command':link,'exit_code':code})
(out/'build-commands.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps({'stage':'observer-link','exit_code':code}),flush=True)
sys.exit(code)
'''


def main():
    global OUT,SOURCE,BUILD
    payload = json.load(sys.stdin)
    attempt = payload.get('attempt')
    if not isinstance(attempt,str) or not re.fullmatch(r'r[1-9][0-9]*',attempt):
        raise RuntimeError('Invalid diagnostic attempt')
    prompt = payload.get('prompt_tokens')
    if type(prompt)!=int or prompt not in PROMPTS:
        raise RuntimeError('Prompt is outside pinned diagnostic inputs')
    input_path,input_sha=PROMPTS[prompt]
    reuse=prompt!=8192
    OUT = ROOT/'evidence'/('mlx-collective-state-logits-'+str(prompt//1024)+'k-'+attempt)
    SOURCE = REUSE_SOURCE if reuse else ROOT/'capsules'/('mlx-collective-c1-'+attempt+'-source')
    BUILD = REUSE_BUILD if reuse else ROOT/'build'/('mlx-collective-c1-'+attempt)
    if hashlib.sha256(payload['observer_c'].encode()).hexdigest() != payload['observer_sha256'] or \
       hashlib.sha256(payload['original_capture_py'].encode()).hexdigest() != payload['original_capture_sha256']:
        raise RuntimeError('Diagnostic payload hash differs from reviewed source')
    o = module('current_mlx_observer', CAP/'tools/spark-run.py')
    r = module('current_mlx_container', CAP/'tools/spark-container.py')
    record = {'schema':'synapse-lie.collective-state-logits-diagnostic.v1',
              'started_ns':time.time_ns(), 'supervisor':o.identity(os.getpid()),
              'scope':f'Physical {prompt}, output 256, patched upstream streams=5/depth=0 MultiDecoder versus LIE collective five slots, SSD PLE, KV8, chunk2048; raw State/logit/pending equality only, timings unusable',
              'exit_code':125, 'arms':[], 'errors':[], 'observer_sha256':payload['observer_sha256'],
              'original_capture_sha256':payload['original_capture_sha256'],
              'source_commit':payload['source_commit']}
    fd = os.open(LOCK, os.O_RDWR | os.O_NOFOLLOW)
    admitted = False
    before = None
    stats = None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record['lease'] = o.check_lease(fd, LOCK)
        if (record['lease']['device'],record['lease']['inode']) != (66306,35395086):
            raise RuntimeError('Dedicated original lease identity changed')
        if os.uname().machine != 'aarch64' or os.environ.get('SSH_CONNECTION','').split()[2] != '192.168.5.158':
            raise RuntimeError('Unexpected SSH host')
        if OUT.exists():
            raise RuntimeError('Diagnostic evidence directory already exists')
        OUT.mkdir()
        admitted = True
        input_file=ROOT/input_path
        if digest(input_file) != input_sha or len(input_file.read_text().split()) != prompt:
            raise RuntimeError('Physical prompt identity differs')
        client = PRIOR/'client-root'
        if digest(client/'adapters/tensorfold/profile-v061.json') != '1180484a91b49a50c711f13041fe7e95142a483f70f013d0871c237a4659705e' or \
           digest(client/'adapters/tensorfold/lie_tensorfold_path.py') != 'f1d459bbb5ed0719aa7da457ab711ff3080e23e70bf24e4f25a6ef061fa5f31e':
            raise RuntimeError('Pinned original client changed')
        if o.reference_processes():raise RuntimeError('Reference process is active')
        before=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
        if before['State']['Running'] or before['State']['Pid']:
            raise RuntimeError('Reference container is active')
        save('reference-before.json',before)
        if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU compute client already active')
        stats=model_stats()
        save('model-stat-before.json',stats)
        record['compiled_source']=reuse_source(payload) if reuse else stage_source(payload)
        (OUT/'observer.c').write_text(payload['observer_c'])
        (OUT/'capture-original.py').write_text(payload['original_capture_py'])
        (OUT/'prompt.tokens').write_bytes(input_file.read_bytes())
        for kind in ('native','original'):(OUT/(kind+'-activations')).mkdir()
        record.update(prompt_sha256=input_sha,physical_prompt_tokens=prompt,output_tokens=256)
        save('run.json',record)
        mounts=[(str(path),str(path),False) for path in
                (CAP,BASE,SOURCE,client,MODEL.parents[1])]
        mounts.extend([(str(BUILD),str(BUILD),not reuse),(str(OUT),str(OUT),True),
                       (str(CACHE),str(CACHE),True)])
        env={'LC_ALL':'C','PYTHONDONTWRITEBYTECODE':'1','HF_HUB_OFFLINE':'1',
             'TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
             'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'0',
             'TENSORFOLD_NO_UPDATE_CHECK':'1','TENSORFOLD_MEMORY_RESERVE_GIB':'2',
             'TENSORFOLD_VISION_WORKSPACE_MIB':'0','TENSORFOLD_IMAGE_TOKENS':'16384',
             'TENSORFOLD_VIDEO_TOKENS':'16384','TORCH_EXTENSIONS_DIR':str(CACHE/'torch'),
             'TRITON_CACHE_DIR':str(CACHE/'triton'),'MAX_JOBS':'2'}

        def arm(name, argv, gpu, budget, timeout, additions=None):
            proof=OUT/name;proof.mkdir()
            print(json.dumps({'event':'arm-start','name':name}),flush=True)
            code=r.run(ROOT,CAP,proof,argv,mounts=mounts,env=dict(env,**(additions or {})),
                       gpu=gpu,budget_mib=budget,timeout=timeout,lease_fd=fd,
                       thermal_profile='fan-controller-firmware-margin-v1')
            record['arms'].append({'name':name,'exit_code':code})
            save('run.json',record)
            print(json.dumps({'event':'arm-end','name':name,'exit_code':code}),flush=True)
            if code:
                log=proof/'command.log'
                if log.is_file():print(log.read_text(errors='replace')[-12000:],flush=True)
                raise RuntimeError('Diagnostic arm failed: '+name)

        arm('observer-build',['python3','-B','-c',BUILD_SCRIPT],False,4096,3600,
            {'CUDA_VISIBLE_DEVICES':'-1','LIE_CAPTURE_BUILD_ROOT':str(SOURCE),
             'LIE_CAPTURE_BUILD_TREE':str(BUILD),'LIE_CAPTURE_BUILD_OUT':str(OUT),
             'LIE_CAPTURE_PROMPT':str(prompt),'LIE_CAPTURE_REUSE':'1' if reuse else '0'})
        observed=OUT/'observed-bench'
        record['native_binary_sha256']=digest(BUILD/'synapse-lie-bench')
        record['observed_binary_sha256']=digest(observed)
        save('run.json',record)
        native=[str(observed),'--model',str(MODEL),'--tokens',str(OUT/'prompt.tokens'),
                '--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048',
                '--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','16',
                '--memory-budget-mib','112640','--temperature','1','--top-k','20','--top-p','.95',
                '--seed','1234','--sampling','device','--gdn-flow','collective','--mtp-depth','0',
                '--mtp-copy','0','--mtp-confidence','.6','--mode','ar',
                '--ple-on-ssd','--warmups','0',
                '--repetitions','1','--timeout','1800']
        arm('native',native,True,112640,2400,
            {'LIE_STATE_LOGITS_CAPTURE_DIR':str(OUT/'native-activations')})
        original=['python3','-B',str(OUT/'capture-original.py'),'--adapter-root',str(client),
                  '--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),
                  '--prompt-tokens',str(prompt),'--output-tokens','256','--prefill-rows','2048',
                  '--temperature','1','--top-k','20','--top-p','.95','--seed','1234']
        arm('original',original,True,112640,2400)

        expected=expected_fields()
        native_root=OUT/'native-activations';original_root=OUT/'original-activations'
        coverage={'expected':len(expected),
                  'native_missing':sorted(expected-{p.name for p in native_root.iterdir()}),
                  'original_missing':sorted(expected-{p.name for p in original_root.iterdir()}),
                  'native_extra':sorted({p.name for p in native_root.iterdir()}-expected),
                  'original_extra':sorted({p.name for p in original_root.iterdir()}-expected)}
        save('field-coverage.json',coverage)
        if any(coverage[k] for k in coverage if k!='expected'):
            raise RuntimeError('Actual C1 native/original field coverage differs')
        fields=[];raw_hashes={}
        for name in sorted(expected):
            left,right=native_root/name,original_root/name
            if left.stat().st_size != right.stat().st_size or not left.stat().st_size:
                raise RuntimeError('Captured field size differs: '+name)
            h0=hashlib.sha256();h1=hashlib.sha256();first=None;offset=0
            with left.open('rb') as a,right.open('rb') as b:
                while True:
                    x=a.read(1024*1024);y=b.read(1024*1024)
                    if not x:break
                    if len(x)!=len(y):raise RuntimeError('Captured field changed during comparison: '+name)
                    h0.update(x);h1.update(y)
                    if first is None and x!=y:first=offset+next(i for i,(u,v) in enumerate(zip(x,y)) if u!=v)
                    offset+=len(x)
            if offset!=left.stat().st_size:raise RuntimeError('Captured field changed size: '+name)
            fields.append({'name':name,'bytes':offset,'exact':first is None,'first_byte_mismatch':first,
                           'native_sha256':h0.hexdigest(),'original_sha256':h1.hexdigest()})
            raw_hashes['native-activations/'+name]=h0.hexdigest()
            raw_hashes['original-activations/'+name]=h1.hexdigest()
        save('field-comparison.json',{'fields':fields,'compared':len(fields),
            'exact':sum(x['exact'] for x in fields),'all_exact':all(x['exact'] for x in fields),
            'timings_usable':False})
        save('raw-hashes.json',raw_hashes)
        native_rows=[json.loads(line) for line in (OUT/'native.jsonl').read_text().splitlines()]
        nr=next(x for x in native_rows if x.get('event')=='request')
        orig=json.loads((OUT/'original.json').read_text())['requests'][0]
        ids_equal=nr['ids']==orig['ids'] and len(nr['ids'])==256
        capture=json.loads((OUT/'original-capture.json').read_text())
        if capture['counts']!={'logits':256,'prefill':1,'decode':1,'pending_layers':36} or \
           capture.get('executor')!='MultiDecoder' or capture.get('slots')!=5:
            raise RuntimeError('Original five-stream capture count or routing differs')
        save('output-comparison.json',{'native_ids_sha256':hashlib.sha256(json.dumps(nr['ids']).encode()).hexdigest(),
             'original_ids_sha256':hashlib.sha256(json.dumps(orig['ids']).encode()).hexdigest(),
             'ids_equal':ids_equal,'count':len(nr['ids'])})
        record.update(fields_compared=len(fields),exact_fields=sum(x['exact'] for x in fields),
                      all_fields_exact=all(x['exact'] for x in fields),output_ids_equal=ids_equal,
                      logits_exact=sum(x['exact'] for x in fields if x['name'].startswith('logits-')))
        if native_rows[-1].get('exit_code')!=0 or nr['outcome'] or not ids_equal:
            raise RuntimeError('Diagnostic output control differs')
        record['exit_code']=0
    except BaseException as error:
        record['errors'].append({'type':type(error).__name__,'message':str(error)})
    finally:
        if admitted:
            try:
                o.check_lease(fd,LOCK)
                after=json.loads(o.query(['docker','inspect',o.REFERENCE_CONTAINER]))[0]
                save('reference-after.json',after)
                if after['State']['Running'] or after['State']['Pid']:
                    raise RuntimeError('Reference running state changed')
                if before:
                    for key in ('Config','HostConfig','Image','Id'):
                        if before[key]!=after[key]:raise RuntimeError('Reference changed: '+key)
                    canon=lambda xs:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in xs)
                    if canon(before['Mounts'])!=canon(after['Mounts']):raise RuntimeError('Reference mounts changed')
                if stats is not None and stats!=model_stats():
                    raise RuntimeError('Installed model file stats changed')
                if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
                    raise RuntimeError('GPU clients remain after diagnostic')
                if 'native_binary_sha256' in record:
                    if digest(BUILD/'synapse-lie-bench')!=record['native_binary_sha256'] or \
                       digest(OUT/'observed-bench')!=record['observed_binary_sha256']:
                        raise RuntimeError('Current native diagnostic binaries changed')
                if 'compiled_source' in record:
                    if digest(OUT/'compiled-source-manifest.json')!=record['compiled_source']['manifest_sha256']:
                        raise RuntimeError('Compiled source manifest changed')
                    for name,sha in json.loads((OUT/'compiled-source-manifest.json').read_text()).items():
                        if digest(SOURCE/name)!=sha:raise RuntimeError('Compiled source changed: '+name)
                record.update(reference_stopped=True,model_stats_unchanged=True,gpu_free=True,
                              qualified_binary_unchanged='native_binary_sha256' in record,
                              compiled_source_unchanged='compiled_source' in record)
            except BaseException as error:
                record['errors'].append({'phase':'postflight','type':type(error).__name__,
                                         'message':str(error)})
                record['exit_code']=125
            record['ended_ns']=time.time_ns()
            save('run.json',record)
        os.close(fd)
    print(json.dumps(record),flush=True)
    raise SystemExit(record['exit_code'])


if __name__=='__main__':main()
