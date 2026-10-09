# SPDX-License-Identifier: MIT
"""Leased .158 serial-component State/logit diagnostic; never a timing run."""

from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import sys
import time

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules/native-integrated-ecf60aaf-r1'
BASE = ROOT/'capsules/801f56ba21ff5eba'
BUILD = ROOT/'build/modelopt-source-c5a0f0dd'
PRIOR = ROOT/'evidence/mlx-current-correctness-67cbe72f-r1'
INPUT = ROOT/'evidence/tensorfold-v061-c-entry-r3/inputs/context_8192_t0.tokens'
ARTIFACTS = ROOT/'evidence/native-original-530a5a66-r1/original-artifacts'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CACHE = ROOT/'cache/tensorfold-v061-baseline-r1'
LOCK = ROOT/'coordination/gpu.lock'
OUT = None
BINARY_SHA = '343ab50809e206fdf7d13e99ba5c53a4e5b959462312ceacc138281d66633052'
INPUT_SHA = '19aea64c0714ecc60ee86d77620a3b3ae679403ee93134c919890f119e0f5374'
OBSERVER_SHA = '9e591ef066eab23eb1e63cd86625c7885525a57a99eb83d3f6be25fec5822edf'
ORIGINAL_CAPTURE_SHA = '19bae4f9bedd84e968fe208818c82ccfd1eaa963f5618f240cc4a6ab6101cfd0'
HEADERS = {'src/cuda_qwen_collective_internal.h':'ee6444b67da8d0bdbaca410397e6d6df399bbd8679e8aecd0e23fbbd7b6db30f',
           'src/cuda_sampling_streams_internal.h':'59afc9252d26f432b3ad038aa63466e676599ecc11f48251ee67f62ff60c2fce',
           'tools/cuda-bench.c':'577e8019f9d343db35c68c2bf67516f85844ff0c9b7dd5863dfbc6576072c1a0'}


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
    for kind in ('prefill', 'decode', 'decode-input'):
        for layer in range(48):
            if layer % 4 != 3:
                names.update({f'{kind}-layer-{layer:02d}-recurrent.bin',
                              f'{kind}-layer-{layer:02d}-conv.bin'})
    for kind in ('prefill', 'decode'):
        for layer in range(3, 48, 4):
            for field in ('k', 'v', 'ks', 'vs', 'ikc', 'pooled'):
                names.add(f'{kind}-layer-{layer:02d}-{field}.bin')
        names.update({kind+'-ple-tail.bin', kind+'-history.bin'})
    if len(names) != 620:
        raise RuntimeError('Current serial field-name plan is incomplete')
    return names


BUILD_SCRIPT = r'''
from pathlib import Path
import json,os,shlex,subprocess,sys
root=Path(os.environ['LIE_CAPTURE_BUILD_ROOT'])
build=Path(os.environ['LIE_CAPTURE_BUILD_TREE'])
out=Path(os.environ['LIE_CAPTURE_BUILD_OUT'])
commands=[['cc','-O1','-g','-Wall','-Wextra','-Werror','-std=gnu17','-UNDEBUG',
           '-I'+str(root/'include'),'-I'+str(root/'src'),'-I/usr/local/cuda/include',
           '-c',str(out/'observer.c'),'-o',str(out/'observer.o')]]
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
link.extend(['-Wl,--wrap=lie_qcol_serial_commit',
             '-Wl,--wrap=lie_cuda_gdn_serial_guard_enqueue',
             '-Wl,--wrap=lie_cuda_sampling_streams_begin'])
commands.append(link)
results=[]
for stage,argv in zip(('compile','link'),commands):
    code=subprocess.run(argv,cwd=build).returncode
    results.append({'stage':stage,'command':argv,'exit_code':code})
    (out/'build-commands.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'stage':stage,'exit_code':code}),flush=True)
    if code:sys.exit(code)
'''


def main():
    global OUT
    payload = json.load(sys.stdin)
    attempt = payload.get('attempt')
    if not isinstance(attempt,str) or not re.fullmatch(r'r[1-9][0-9]*',attempt):
        raise RuntimeError('Invalid diagnostic attempt')
    OUT = ROOT/'evidence'/('mlx-current-state-logits-8k-'+attempt)
    if hashlib.sha256(payload['observer_c'].encode()).hexdigest() != OBSERVER_SHA or \
       hashlib.sha256(payload['original_capture_py'].encode()).hexdigest() != ORIGINAL_CAPTURE_SHA:
        raise RuntimeError('Diagnostic payload hash differs from reviewed source')
    o = module('current_mlx_observer', CAP/'tools/spark-run.py')
    r = module('current_mlx_container', CAP/'tools/spark-container.py')
    record = {'schema':'synapse-lie.current-state-logits-diagnostic.v1',
              'started_ns':time.time_ns(), 'supervisor':o.identity(os.getpid()),
              'scope':'Physical 8192, output 256, upstream streams=1/depth=0 serial component versus LIE serial, SSD PLE, KV8, chunk2048; not the recipe streams=5 path; raw State/logit equality only, timings unusable',
              'exit_code':125, 'arms':[], 'errors':[], 'observer_sha256':OBSERVER_SHA,
              'original_capture_sha256':ORIGINAL_CAPTURE_SHA}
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
        for name,sha in HEADERS.items():
            if digest(ROOT/name) != sha:raise RuntimeError('Current source differs: '+name)
        if digest(BUILD/'synapse-lie-bench') != BINARY_SHA:
            raise RuntimeError('Current integrated benchmark executable changed')
        if digest(INPUT) != INPUT_SHA or len(INPUT.read_text().split()) != 8192:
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
        (OUT/'observer.c').write_text(payload['observer_c'])
        (OUT/'capture-original.py').write_text(payload['original_capture_py'])
        (OUT/'prompt.tokens').write_bytes(INPUT.read_bytes())
        for kind in ('native','original'):(OUT/(kind+'-activations')).mkdir()
        record.update(native_binary_sha256=BINARY_SHA,prompt_sha256=INPUT_SHA,
                      runtime_source_sha256=HEADERS,physical_prompt_tokens=8192,output_tokens=256)
        save('run.json',record)
        mounts=[(str(path),str(path),False) for path in
                (CAP,BASE,BUILD,ROOT/'include',ROOT/'src',client,ARTIFACTS,MODEL.parents[1])]
        mounts.extend([(str(OUT),str(OUT),True),(str(CACHE),str(CACHE),True)])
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

        arm('observer-build',['python3','-B','-c',BUILD_SCRIPT],False,4096,1800,
            {'CUDA_VISIBLE_DEVICES':'','LIE_CAPTURE_BUILD_ROOT':str(ROOT),
             'LIE_CAPTURE_BUILD_TREE':str(BUILD),'LIE_CAPTURE_BUILD_OUT':str(OUT)})
        observed=OUT/'observed-bench'
        record['observed_binary_sha256']=digest(observed)
        save('run.json',record)
        native=[str(observed),'--model',str(MODEL),'--tokens',str(OUT/'prompt.tokens'),
                '--output',str(OUT/'native.jsonl'),'--context','262144','--chunk','2048',
                '--output-tokens','256','--concurrency','1','--kv-bits','8','--io-workers','16',
                '--memory-budget-mib','112640','--temperature','1','--top-k','20','--top-p','.95',
                '--seed','1234','--sampling','device','--gdn-flow','serial','--mtp-depth','0',
                '--mtp-copy','0','--mode','ar','--graphs','1','--prefix-cache','fresh',
                '--original-artifacts',str(ARTIFACTS),'--ple-on-ssd','--warmups','0',
                '--repetitions','1','--timeout','1800']
        arm('native',native,True,112640,2400,
            {'LIE_STATE_LOGITS_CAPTURE_DIR':str(OUT/'native-activations')})
        original=['python3','-B',str(OUT/'capture-original.py'),'--adapter-root',str(client),
                  '--source-root',str(BASE),'--model',str(MODEL),'--output',str(OUT),
                  '--prompt-tokens','8192','--output-tokens','256','--prefill-rows','2048',
                  '--temperature','1','--top-k','20','--top-p','.95','--seed','1234']
        arm('original',original,True,112640,2400)

        expected=expected_fields()
        native_root=OUT/'native-activations';original_root=OUT/'original-activations'
        if {p.name for p in native_root.iterdir()} != expected or \
           {p.name for p in original_root.iterdir()} != expected:
            raise RuntimeError('Native/original field coverage differs from current serial plan')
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
        if capture['counts']!={'logits':256,'prefill':1,'decode':1,'linear_inputs':36}:
            raise RuntimeError('Original serial capture count differs')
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
                if stats!=model_stats():raise RuntimeError('Installed model file stats changed')
                if o.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip():
                    raise RuntimeError('GPU clients remain after diagnostic')
                if digest(BUILD/'synapse-lie-bench')!=BINARY_SHA:
                    raise RuntimeError('Qualified native binary changed')
                record.update(reference_stopped=True,model_stats_unchanged=True,gpu_free=True,
                              qualified_binary_unchanged=True)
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
