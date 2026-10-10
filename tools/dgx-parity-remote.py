# SPDX-License-Identifier: MIT
"""Fixed SSH entry point for owned .158 parity evidence and source capsules."""
from pathlib import Path
import ast
import argparse
import base64
import hashlib
import io
import json
import shlex
import subprocess
import tarfile

ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
HERE=Path(__file__).resolve().parents[1]
CONTROLLERS=('run-qsa-prefix-capture.py','run-gdn-prefix-capture.py','run-attn-hc-prefix-capture.py','run-moe-prefix-capture.py','run-router-weights.py','run-router-qualification.py','run-router-prefix-parity.py','run-router-128k-capture.py','run-router-128k-parity.py','run-state-logits-parity.py','run-prefill-upmix-qualification.py','run-hc-tiled-loader.py','run-hc-check-rng.py','run-hc-prompt-qualification.py','run-hc-write-norm-qualification.py','run-deferred-flow-qualification.py','run-deferred-flow-state-logits.py','run-deferred-flow-128k-parity.py','run-hc-write-norm-state-logits.py','run-hc-write-norm-128k-parity.py','run-hc-prompt-state-logits.py','run-hc-prompt-128k-parity.py','inspect-hc-rng-source.py','run-hc-tiled-state-logits.py','run-hc-tiled-128k-parity.py','run-gdn-prefetch.py','collect-prefix-parity.py','collect-state-logits.py','collect-prefill-upmix.py','collect-hc-check-rng.py','collect-hc-prompt.py','collect-hc-write-norm.py','collect-deferred-flow.py','collect-hc-tiled-loader.py','collect-hc-tiled-model.py','collect-gdn-tree.py')

CONTROLLERS += ('run-gdn-tree-build.py', 'run-gdn-tree-qualification.py', 'run-gdn-prefill-restore.py')
CONTROLLERS += ('collect-gdn-prefill.py', 'run-gdn-prefill-state-logits.py', 'run-gdn-prefill-128k-parity.py', 'collect-gdn-prefill-model.py')
CONTROLLERS += ('run-gdn-io-build.py',)
CONTROLLERS += ('run-gdn-multi-qualification.py', 'collect-gdn-multi.py')
CONTROLLERS += ('run-gdn-cycle-build.py', 'run-window-shift-qualification.py')
CONTROLLERS += ('run-current-performance.py',)
CONTROLLERS += ('collect-window-shift.py',)
CONTROLLERS += ('run-gdn-cycle-qualification.py',)
CONTROLLERS += ('run-cuda-event-observer.py', 'run-qwen-cycle-model-build.py', 'run-qwen-cycle-model-parity.py', 'run-qwen-cycle-performance.py', 'run-qwen-cycle-model-cpu.py', 'run-gdn-cycle-partitions.py')

CONTROLLERS += ('run-output-slices-build.py', 'verify-output-slices-build.py', 'run-output-slices-model.py', 'run-qsa-selector.py', 'run-qsa-selector-sdk.py', 'run-qsa-selector-model.py', 'run-qsa-pool-window.py', 'run-qsa-pool-model.py')
CONTROLLERS += ('run-attn-multi-build.py', 'run-attn-multi-equal-input.py')
CONTROLLERS += ('run-qwen-multi-graph-build.py', 'run-qwen-multi-graph-model.py')
CONTROLLERS += ('run-qwen-path-build.py', 'run-qwen-path-model.py')
CONTROLLERS += ('run-qwen-prefill-build.py', 'run-qwen-prefill-model.py', 'run-qwen-prefill-sdk-repair.py', 'verify-qwen-prefill-model.py', 'run-original-cache-cuda.py')
CONTROLLERS += ('run-qwen-dynamic-build.py', 'run-qwen-dynamic-model.py')
CONTROLLERS += ('run-qwen-dynamic-model-r2.py',)
CONTROLLERS += ('verify-qwen-dynamic-model.py',)
CONTROLLERS += ('run-qwen-dynamic-head-build.py', 'run-qwen-dynamic-head-model.py', 'verify-qwen-dynamic-head-model.py', 'run-qwen-dynamic-head-model-r2.py', 'run-qwen-dynamic-head-model-r3.py', 'verify-qwen-dynamic-head-model-r2.py')
ADAPTER_FILES=('adapters/tensorfold/lie_tensorfold_path.py', 'adapters/tensorfold/profile-v061.json')

# Data arrives as JSON on stdin, never as code or interpolated shell text.
REMOTE=r'''
from pathlib import Path
import base64,hashlib,io,json,subprocess,sys,tarfile
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
request=json.load(sys.stdin)
def owned(name):
    assert name and name not in ('.','..') and all(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name)
    return name
def capsule(name):
    assert len(name)==16 and all(c in '0123456789abcdef' for c in name)
    return ROOT/'capsules'/name
action=request['action']
if action=='status':
    root=ROOT/'evidence'/owned(request['attempt']);assert root.is_dir() and not root.is_symlink()
    current=json.loads((root/'result.json').read_text())
    def identity(item):
        if not item:return None
        try:
            raw=Path('/proc')/str(item['pid'])/'stat';data=raw.read_text();values=data[data.rfind(')')+2:].split()
            ticks=int(values[19]);return {'pid':item['pid'],'start_ticks':ticks,'state':values[0],'same_identity':ticks==item['start_ticks']}
        except FileNotFoundError:return {'pid':item['pid'],'same_identity':False,'missing':True}
    packet={'attempt':request['attempt'],'supervisor':identity(current.get('supervisor')),
            'recorded_exit_code':current['exit_code'],'ended_ns':current.get('ended_ns'),'errors':current['errors'],
            'arms':[{'name':v['name'],'exit_code':v.get('exit_code')} for v in current['arms']]}
    if current['arms']:
        name=owned(current['arms'][-1]['name']);job_root=root/'arms'/name;start=job_root/'start.json'
        if not start.exists():job_root=root/name;start=job_root/'start.json'
        if start.exists():
            proof=json.loads(start.read_text());cid=proof['container']
            assert len(cid)==64 and all(c in '0123456789abcdef' for c in cid)
            inspected=subprocess.run(['docker','inspect',cid],capture_output=True,timeout=10)
            if inspected.returncode==0:
                data=json.loads(inspected.stdout)[0]
                assert data['Id']==cid and data['Config']['Labels'].get('org.synapse.lie.job')==str(job_root)
                logs=subprocess.run(['docker','logs','--tail','40',cid],capture_output=True,timeout=10)
                raw=logs.stdout+logs.stderr;assert len(raw)<=1024*1024
                top=subprocess.run(['docker','top',cid,'-eo','pid,ppid,etime,time,pcpu,pmem,args'],capture_output=True,timeout=10)
                assert len(top.stdout)<=1024*1024
                packet.update(container=cid,container_state=data['State'],child=identity(proof.get('child')),
                              log_tail=raw.decode(errors='replace'),log_exit_code=logs.returncode,
                              owned_container_processes=top.stdout.decode(errors='replace'),top_exit_code=top.returncode)
                observations=job_root/'observations.jsonl'
                if observations.is_file() and not observations.is_symlink() and observations.stat().st_size<=16*1024*1024:
                    lines=observations.read_text().splitlines()
                    if lines:
                        sample=json.loads(lines[-1]);fan=sample.get('fan') or {}
                        packet['latest_telemetry']={'gpu_c':sample.get('gpu_c'),
                            'gpu_utilization':sample.get('gpu_utilization'),
                            'fan_level':fan.get('level'),'fan_maximum':fan.get('maximum'),
                            'fan_hottest_c':fan.get('hottest_c'),
                            'gpu_thermal_margin_c':sample.get('gpu_thermal_margin_c'),
                            'violations':sample.get('violations')}
            else:packet['container_inspect_exit_code']=inspected.returncode
    print(json.dumps(packet))
elif action=='download':
    root=ROOT/'evidence'/owned(request['attempt']);assert root.is_dir() and not root.is_symlink()
    proof=json.loads((root/'verification.json').read_text());assert proof['exit_code']==0
    assert proof['scope']=='Immutable evidence, artifact and process-retirement verification only'
    archive=root/'evidence.tar.gz';assert archive.is_file() and not archive.is_symlink()
    assert archive.stat().st_size==proof['archive_bytes']<=4*1024*1024*1024
    h=hashlib.sha256()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    assert h.hexdigest()==proof['archive_sha256']
    header={'archive_bytes':proof['archive_bytes'],'archive_sha256':proof['archive_sha256'],'files_verified':proof['files_verified']}
    sys.stdout.buffer.write((json.dumps(header)+'\n').encode());sys.stdout.buffer.flush()
    with archive.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):sys.stdout.buffer.write(block)
elif action=='read':
    root=ROOT/'evidence'/owned(request['attempt']);assert root.is_dir() and not root.is_symlink()
    result={};total=0
    for p in sorted(root.rglob('*')):
        if p.suffix not in ('.json','.jsonl','.log') or not p.is_file() or p.is_symlink():continue
        assert p.resolve().is_relative_to(root.resolve())
        n=p.stat().st_size;assert n<=16*1024*1024
        total+=n;assert total<=64*1024*1024
        raw=p.read_bytes();result[str(p.relative_to(root))]={'sha256':hashlib.sha256(raw).hexdigest(),'data':base64.b64encode(raw).decode()}
    print(json.dumps({'exit_code':0,'attempt':request['attempt'],'files':result}))
elif action=='upload':
    name=request['capsule'];target=capsule(name);assert not target.exists()
    raw=base64.b64decode(request['archive'],validate=True);assert len(raw)<=3*1024*1024
    assert hashlib.sha256(raw).hexdigest()==request['archive_sha256']
    members={}
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
        for m in tf.getmembers():
            p=Path(m.name);assert m.isfile() and not p.is_absolute() and '..' not in p.parts and m.name not in members
            assert m.name in ('source-manifest.json','CMakeLists.txt') or \
                   (p.parts[0] in ('tools','tests','kernels','src','include') and p.suffix in ('.py','.c','.h','.cu','.cuh')) or \
                   m.name in ('adapters/tensorfold/lie_tensorfold_path.py','adapters/tensorfold/profile-v061.json')
            assert m.size<=1024*1024;members[m.name]=tf.extractfile(m).read()
    assert 2<=len(members)<=25
    manifest=json.loads(members['source-manifest.json']);assert set(manifest)==set(members)-{'source-manifest.json'}
    for p,h in manifest.items():assert hashlib.sha256(members[p]).hexdigest()==h,p
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]==name
    target.mkdir()
    for p,data in members.items():
        path=target/p;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    archive=ROOT/'capsules'/(name+'.tar.gz');assert not archive.exists();archive.write_bytes(raw)
    print(json.dumps({'exit_code':0,'capsule':name,'verified_files':len(manifest)}))
elif action=='launch':
    cap=capsule(request['capsule']);attempt=owned(request['attempt']);controller=request['controller']
    assert controller in ('run-current-performance.py',) or controller in ('verify-qwen-dynamic-model.py', 'run-qwen-dynamic-head-build.py', 'run-qwen-dynamic-head-model.py', 'verify-qwen-dynamic-head-model.py', 'run-qwen-dynamic-head-model-r2.py', 'run-qwen-dynamic-head-model-r3.py', 'verify-qwen-dynamic-head-model-r2.py') or controller in ('run-qwen-dynamic-model-r2.py', 'run-qwen-dynamic-model.py', 'run-qwen-dynamic-build.py', 'verify-qwen-prefill-model.py', 'run-original-cache-cuda.py', 'run-qwen-prefill-sdk-repair.py', 'run-qwen-prefill-model.py', 'run-qwen-prefill-build.py', 'run-qwen-path-model.py', 'run-qwen-path-build.py', 'run-qwen-multi-graph-build.py', 'run-qwen-multi-graph-model.py') or controller in ('run-attn-multi-equal-input.py', 'run-attn-multi-build.py', 'run-output-slices-build.py', 'verify-output-slices-build.py', 'run-output-slices-model.py', 'run-qsa-selector.py', 'run-qsa-selector-sdk.py', 'run-qsa-selector-model.py', 'run-qsa-pool-window.py', 'run-qsa-pool-model.py') or controller in ('run-qsa-prefix-capture.py','run-gdn-prefix-capture.py','run-attn-hc-prefix-capture.py','run-moe-prefix-capture.py','run-router-weights.py','run-router-qualification.py','run-router-prefix-parity.py','run-router-128k-capture.py','run-router-128k-parity.py','run-state-logits-parity.py','run-prefill-upmix-qualification.py','run-hc-tiled-loader.py','run-hc-check-rng.py','run-hc-prompt-qualification.py','run-hc-write-norm-qualification.py','run-deferred-flow-qualification.py','run-deferred-flow-state-logits.py','run-deferred-flow-128k-parity.py','run-hc-write-norm-state-logits.py','run-hc-write-norm-128k-parity.py','run-hc-prompt-state-logits.py','run-hc-prompt-128k-parity.py','inspect-hc-rng-source.py','run-hc-tiled-state-logits.py','run-hc-tiled-128k-parity.py','run-gdn-prefetch.py','collect-prefix-parity.py','collect-state-logits.py','collect-prefill-upmix.py','collect-hc-check-rng.py','collect-hc-prompt.py','collect-hc-write-norm.py','collect-deferred-flow.py','collect-hc-tiled-loader.py','collect-hc-tiled-model.py','collect-gdn-tree.py') or controller in ('run-gdn-tree-build.py', 'run-gdn-tree-qualification.py', 'run-gdn-prefill-restore.py', 'collect-gdn-prefill.py', 'run-gdn-prefill-state-logits.py', 'run-gdn-prefill-128k-parity.py', 'collect-gdn-prefill-model.py', 'run-gdn-io-build.py', 'run-gdn-multi-qualification.py', 'collect-gdn-multi.py', 'run-gdn-cycle-build.py', 'run-window-shift-qualification.py', 'collect-window-shift.py', 'run-gdn-cycle-qualification.py', 'run-cuda-event-observer.py', 'run-qwen-cycle-model-build.py', 'run-qwen-cycle-model-parity.py', 'run-qwen-cycle-performance.py', 'run-qwen-cycle-model-cpu.py', 'run-gdn-cycle-partitions.py')
    manifest=json.loads((cap/'source-manifest.json').read_text())
    for p,h in manifest.items():assert hashlib.sha256((cap/p).read_bytes()).hexdigest()==h,p
    filename='tools/tensorfold-v061/'+controller;assert filename in manifest
    argv=['python3','-B',str(cap/filename),'--capsule',cap.name,'--attempt',attempt]
    if request.get('postflight'):
        assert controller in ('collect-prefix-parity.py','collect-state-logits.py','collect-prefill-upmix.py','collect-hc-check-rng.py','collect-hc-prompt.py','collect-hc-write-norm.py','collect-deferred-flow.py','collect-hc-tiled-loader.py','collect-hc-tiled-model.py','collect-gdn-tree.py','collect-gdn-prefill.py','collect-gdn-prefill-model.py', 'collect-gdn-multi.py', 'collect-window-shift.py')
        argv.append('--postflight')
    code=subprocess.run(argv).returncode
    sys.exit(code)
else:raise ValueError('Unsupported owned action')
'''


def name(value):
    if not value or value in ('.','..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        raise argparse.ArgumentTypeError('Expected a single owned directory name')
    return value


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('action',choices=('read','status','upload','launch','download'))
p.add_argument('--attempt',type=name)
p.add_argument('--capsule',type=name)
p.add_argument('--controller',choices=CONTROLLERS)
p.add_argument('--postflight',action='store_true',help='Verify an existing owned evidence collection')
p.add_argument('--source',action='append',default=[],help='Explicit first-party diagnostic source relative to this worktree')
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
destination=a.output.resolve()
if not destination.is_relative_to(HERE/'evidence'):p.error('Output must be inside this worktree evidence directory')
destination.mkdir(parents=True,exist_ok=True)
request={'action':a.action}
if a.action=='upload':
    if not 1<=len(a.source)<=24:p.error('Provide1..24 explicit source files, never a worktree export')
    data={}
    for relative in a.source:
        path=Path(relative)
        supported = relative in ADAPTER_FILES or relative=='CMakeLists.txt' or \
            (path.parts and path.parts[0] in ('tools','tests','kernels','src','include') and path.suffix in ('.py','.c','.h','.cu','.cuh'))
        if path.is_absolute() or '..' in path.parts or not supported:
            p.error('Unsupported source path')
        source=(HERE/path).resolve()
        if not source.is_relative_to(HERE) or source.is_symlink():p.error('Source must belong to this worktree')
        raw=source.read_bytes()
        if len(raw)>1024*1024 or (relative!='adapters/tensorfold/profile-v061.json' and b'SPDX-License-Identifier:' not in raw[:1024]):p.error('Expected bounded licensed source')
        data[relative]=raw
    # Explicit __file__ sibling imports must be in the same immutable capsule.
    # This is preparation validation only; runtime/source-root imports remain
    # bound by each leased controller's independently recorded source manifests.
    for relative,raw in data.items():
        if Path(relative).suffix!='.py':continue
        for node in ast.walk(ast.parse(raw,filename=relative)):
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr!='with_name':continue
            owner=node.func.value
            if not isinstance(owner,ast.Call) or not isinstance(owner.func,ast.Name) or owner.func.id!='Path':continue
            if len(owner.args)!=1 or not isinstance(owner.args[0],ast.Name) or owner.args[0].id!='__file__':continue
            if len(node.args)!=1 or not isinstance(node.args[0],ast.Constant) or not isinstance(node.args[0].value,str) or not node.args[0].value.endswith('.py'):continue
            dependency=str(Path(relative).with_name(node.args[0].value))
            if dependency not in data:p.error('Missing explicit diagnostic sibling source: '+dependency)
    manifest={path:hashlib.sha256(raw).hexdigest() for path,raw in data.items()}
    cap=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:16]
    data['source-manifest.json']=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w:gz') as tf:
        for path,raw in data.items():
            entry=tarfile.TarInfo(path);entry.size=len(raw);entry.mode=0o644;tf.addfile(entry,io.BytesIO(raw))
    raw=buf.getvalue();archive=destination/(cap+'.tar.gz')
    if archive.exists():p.error('Preserve the existing local source archive')
    archive.write_bytes(raw)
    request.update(capsule=cap,archive=base64.b64encode(raw).decode(),archive_sha256=hashlib.sha256(raw).hexdigest())
    (destination/'source.json').write_text(json.dumps({'capsule':cap,'manifest':manifest,'archive_bytes':len(raw),'archive_sha256':request['archive_sha256']},indent=2)+'\n')
elif a.action=='launch':
    if not a.capsule or not a.attempt or not a.controller:p.error('Launch requires capsule, attempt and known controller')
    if a.postflight and a.controller not in ('collect-prefix-parity.py','collect-state-logits.py','collect-prefill-upmix.py','collect-hc-check-rng.py','collect-hc-prompt.py','collect-hc-write-norm.py','collect-deferred-flow.py','collect-hc-tiled-loader.py','collect-hc-tiled-model.py','collect-gdn-tree.py','collect-gdn-prefill.py','collect-gdn-prefill-model.py', 'collect-gdn-multi.py', 'collect-window-shift.py'):p.error('Postflight requires an owned evidence collector')
    request.update(capsule=a.capsule,attempt=a.attempt,controller=a.controller,postflight=a.postflight)
else:
    if not a.attempt:p.error('Read requires an existing owned attempt')
    request['attempt']=a.attempt
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=8','paperboy@192.168.5.158','python3 -B -c '+shlex.quote(REMOTE)]
if a.action=='download':
    with (destination/'download-stderr.log').open('xb') as error:
        process=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=error)
        try:
            process.stdin.write(json.dumps(request).encode());process.stdin.close()
            line=process.stdout.readline(65536)
            if not line or not line.endswith(b'\n'):raise RuntimeError('Missing bounded archive header')
            header=json.loads(line);size=header['archive_bytes']
            if type(size)!=int or not 0<size<=4*1024*1024*1024:raise RuntimeError('Unexpected evidence archive size')
            digest=hashlib.sha256();total=0
            with (destination/'evidence.tar.gz').open('xb') as handle:
                for block in iter(lambda:process.stdout.read(1024*1024),b''):
                    total+=len(block)
                    if total>size:raise RuntimeError('Evidence stream exceeds verified size')
                    digest.update(block);handle.write(block)
            code=process.wait()
        finally:
            process.stdout.close()
            if process.poll() is None:
                # This is solely our SSH transport child, never a GPU worker.
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
            if not process.stdin.closed:process.stdin.close()
    if code or total!=size or digest.hexdigest()!=header['archive_sha256']:
        raise RuntimeError('Evidence archive transport verification failed')
    proof=dict(header,exit_code=0,attempt=a.attempt)
    (destination/'download-receipt.json').write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(proof));raise SystemExit(0)
result=subprocess.run(argv,input=json.dumps(request).encode(),capture_output=True)
(destination/(a.action+'-stderr.log')).write_bytes(result.stderr)
if a.action=='read' and result.returncode==0:
    packet=json.loads(result.stdout)
    for relative,item in packet['files'].items():
        path=Path(relative)
        if path.is_absolute() or '..' in path.parts:raise RuntimeError('Unexpected proof path')
        raw=base64.b64decode(item['data'],validate=True)
        if hashlib.sha256(raw).hexdigest()!=item['sha256']:raise RuntimeError('Proof transport hash differs')
        target=destination/'raw'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.read_bytes()!=raw:raise RuntimeError('Preserve the previous observation in a new output directory')
        target.write_bytes(raw)
    proof={'exit_code':0,'attempt':a.attempt,'files_verified':len(packet['files']),
           'files_sha256':{path:item['sha256'] for path,item in packet['files'].items()}}
else:
    (destination/(a.action+'-stdout.log')).write_bytes(result.stdout)
    proof={'exit_code':result.returncode,'action':a.action,'capsule':request.get('capsule'),'attempt':request.get('attempt')}
(destination/(a.action+'-receipt.json')).write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps({k:v for k,v in proof.items() if k!='files_sha256'}))
if a.action=='status' and result.returncode==0:
    packet=json.loads(result.stdout)
    summary={key:value for key,value in packet.items() if key not in ('owned_container_processes','log_tail')}
    processes=[]
    for line in packet.get('owned_container_processes','').splitlines()[1:]:
        fields=line.split()
        if len(fields)>=7:processes.append(' '.join(fields[:6])+ ' '+Path(fields[6]).name)
    if processes:summary['owned_process_summary']=processes
    if packet.get('log_tail'):summary['log_tail']=packet['log_tail'][-2000:]
    print(json.dumps(summary))
elif a.action!='read' and result.stdout:print(result.stdout.decode()[-2000:])
raise SystemExit(result.returncode)
