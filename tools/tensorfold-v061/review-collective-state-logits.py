# SPDX-License-Identifier: MIT
"""Review a completed five-stream C1 run and independently inspect .158 closure."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REMOTE = r'''
from pathlib import Path
import fcntl,hashlib,json,os,re,subprocess,sys
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
p=json.load(sys.stdin)
assert re.fullmatch(r'mlx-collective-state-logits-(?:8|64)k-r[1-9][0-9]*',p['attempt'])
assert os.uname().machine=='aarch64' and os.environ.get('SSH_CONNECTION','').split()[2]=='192.168.5.158'
out=root/'evidence'/p['attempt']
run=json.loads((out/'run.json').read_text())
source=Path(run['compiled_source']['source_path'])
build=Path(run['compiled_source']['build_path'])
assert source.resolve().is_relative_to(root.resolve()) and build.resolve().is_relative_to(root.resolve())
lock=root/'coordination/gpu.lock'
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def command(argv):return subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=20)
fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW)
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    st=os.fstat(fd);lease_free=(st.st_dev,st.st_ino)==(66306,35395086)
    gpu=command(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'])
    gpu_free=gpu.returncode==0 and not gpu.stdout.strip()
    ref=command(['docker','inspect',p['reference_id']])
    ref_data=json.loads(ref.stdout)[0] if ref.returncode==0 else {}
    reference_stopped=ref_data.get('Id')==p['reference_id'] and not ref_data['State']['Running'] and not ref_data['State']['Pid']
    containers_present=[]
    for cid in p['containers']:
        if command(['docker','inspect',cid]).returncode==0:containers_present.append(cid)
    own_live=[];groups_live=[];owned={(int(x['pid']),int(x['start_ticks'])) for x in p['identities']}
    groups={int(x) for x in p['groups']}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal():continue
        try:
            raw=(proc/'stat').read_text();fields=raw[raw.rfind(')')+2:].split()
            pid=int(proc.name);state=fields[0];group=int(fields[2]);start=int(fields[19])
            if state!='Z' and (pid,start) in owned:own_live.append({'pid':pid,'start_ticks':start})
            if state!='Z' and group in groups:groups_live.append({'pid':pid,'group':group,'start_ticks':start})
        except (FileNotFoundError,ProcessLookupError,PermissionError):pass
    model=Path(p['model'])
    stats={x.name:[x.stat().st_dev,x.stat().st_ino,x.stat().st_size,x.stat().st_mtime_ns]
           for x in model.iterdir() if x.is_file()}
    model_unchanged=stats==p['model_stats']
    manifest=json.loads((out/'compiled-source-manifest.json').read_text())
    source_unchanged=len(manifest)==run['compiled_source']['files'] and sha(out/'compiled-source-manifest.json')==p['manifest_sha256'] and all(sha(source/name)==value for name,value in manifest.items())
    binary_unchanged=sha(build/'synapse-lie-bench')==p['native_binary_sha256'] and sha(out/'observed-bench')==p['observed_binary_sha256']
    result={'schema':'synapse-lie.collective-c1-independent-postflight.v2',
            'attempt':p['attempt'],'own_live':own_live,'groups_live':groups_live,
            'containers_present':containers_present,'lease_free':lease_free,'gpu_free':gpu_free,
            'reference_stopped':reference_stopped,'model_unchanged':model_unchanged,
            'source_unchanged':source_unchanged,'binary_unchanged':binary_unchanged,
            'source_files':len(manifest),'checked_identities':len(owned),
            'container_ids':p['containers']}
    result['passed']=not own_live and not groups_live and not containers_present and all(result[k] for k in ('lease_free','gpu_free','reference_stopped','model_unchanged','source_unchanged','binary_unchanged'))
    print(json.dumps(result))
finally:
    os.close(fd)
'''


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--prompt-tokens',type=int,choices=(8192,65536),required=True)
parser.add_argument('--attempt',required=True)
args=parser.parse_args()
if not re.fullmatch(r'r[1-9][0-9]*',args.attempt):
    parser.error('attempt must match r[1-9][0-9]*')
name=f'mlx-collective-state-logits-{args.prompt_tokens//1024}k-{args.attempt}'
out=ROOT/'evidence'/name
raw=out/'collection/raw'
receipt=json.loads((out/'collection/read-receipt.json').read_text())
assert receipt['exit_code']==0 and receipt['files_verified']>=26 and receipt['attempt']==name
for relative,value in receipt['files_sha256'].items():
    assert sha(raw/relative)==value,relative
run=json.loads((raw/'run.json').read_text())
assert run['exit_code']==0 and not run['errors'] and run['physical_prompt_tokens']==args.prompt_tokens
assert run['arms']==[{'name':x,'exit_code':0} for x in ('observer-build','native','original')]
local_manifest=json.loads((out/'source-manifest.json').read_text())
remote_manifest=json.loads((raw/'compiled-source-manifest.json').read_text())
transport=json.loads((out/'source-transport.json').read_text())
canonical=lambda value:json.dumps(value,sort_keys=True,separators=(',',':')).encode()
assert local_manifest==remote_manifest and len(remote_manifest)==run['compiled_source']['files']
assert hashlib.sha256(canonical(local_manifest)).hexdigest()==transport['source_manifest_sha256']==run['compiled_source']['source_manifest_sha256']
assert transport['source_archive_sha256']==run['compiled_source']['source_archive_sha256']
assert run['fields_compared']==run['exact_fields']==692 and run['all_fields_exact'] and run['output_ids_equal']
fields=json.loads((raw/'field-comparison.json').read_text())
assert fields['compared']==fields['exact']==len(fields['fields'])==692 and fields['all_exact'] and fields['timings_usable'] is False
hashes=json.loads((raw/'raw-hashes.json').read_text())
assert len(hashes)==1384
for field in fields['fields']:
    item=field['name']
    assert field['exact'] and field['first_byte_mismatch'] is None and field['bytes']>0
    assert field['native_sha256']==field['original_sha256']==hashes['native-activations/'+item]==hashes['original-activations/'+item]
assert all(not v for k,v in json.loads((raw/'field-coverage.json').read_text()).items() if k!='expected')
compare=json.loads((raw/'output-comparison.json').read_text())
assert compare['ids_equal'] and compare['count']==256 and compare['native_ids_sha256']==compare['original_ids_sha256']
capture=json.loads((raw/'original-capture.json').read_text())
assert capture['physical_prompt_tokens']==args.prompt_tokens and capture['executor']=='MultiDecoder' and capture['slots']==5
assert capture['counts']=={'logits':256,'prefill':1,'decode':1,'pending_layers':36}
assert capture['output_tokens']==256 and capture['prefill_rows']==2048 and capture['vision']=='off'
assert capture['sampling']=={'temperature':1.0,'top_k':20,'top_p':.95,'seed':1234}
header=json.loads((raw/'original-header.json').read_text().splitlines()[0])
assert header['event']=='loaded' and header['source_pin']=='17c73e189f5e6a5304cda7ea37f086f9c49b4788'
assert header['recipe_pin']=='4c0dea8ebe93a1d445d6a716b5a38995ff6e9362'
assert (header['context'],header['cache_slots'],header['slots'],header['depth'],header['kv'],header['prefill_rows'],header['vision'])==(262144,262145,5,0,'int8',2048,False)
native_rows=[json.loads(x) for x in (raw/'native.jsonl').read_text().splitlines()]
plan=next(x for x in native_rows if x['event']=='plan')
assert (plan['context'],plan['kv_bits'],plan['ple_storage'],plan['gdn_flow'])==(262144,8,'ssd','collective')
request=next(x for x in native_rows if x['event']=='request')
original=json.loads((raw/'original.json').read_text())['requests'][0]
assert request['ids']==original['ids'] and len(request['ids'])==256
assert native_rows[-1]['exit_code']==0 and request['outcome']==0 and original['outputs']==256
build=json.loads((raw/'build-commands.json').read_text())
assert [x['stage'] for x in build]==['configure','model-build','observer-compile','observer-link'] and all(x['exit_code']==0 for x in build)
assert any('-DLIE_CAPTURE_PROMPT='+str(args.prompt_tokens) in x['command'] for x in build)
identities=[run['supervisor']];groups={run['supervisor']['group']};containers=[];arms={}
for arm in ('observer-build','native','original'):
    start=json.loads((raw/arm/'start.json').read_text())
    result=json.loads((raw/arm/'result.json').read_text())
    assert result['exit_code']==result['container_exit_code']==0 and result['container_removed'] and not result['errors']
    assert start['container']==result['container'] and start['child']==result['child']
    containers.append(start['container']);identities.extend((start['child'],*result['owned_processes']))
    groups.update(x['group'] for x in (start['child'],*result['owned_processes']))
    observations=[json.loads(x) for x in (raw/arm/'observations.jsonl').read_text().splitlines()]
    assert observations and all(not x['violations'] for x in observations)
    arms[arm]={'samples':len(observations),'max_gpu_c':max(x['gpu_c'] for x in observations),'exit_code':result['exit_code']}
native_start=json.loads((raw/'native/start.json').read_text())
original_start=json.loads((raw/'original/start.json').read_text())
assert native_start['argv'][native_start['argv'].index('--tokens')+1].endswith('/'+name+'/prompt.tokens')
for flag,value in (('--output-tokens','256'),('--context','262144'),('--chunk','2048'),
                   ('--concurrency','1'),('--kv-bits','8'),('--gdn-flow','collective'),
                   ('--mtp-depth','0'),('--temperature','1'),('--top-k','20'),
                   ('--top-p','.95'),('--seed','1234')):
    assert native_start['argv'][native_start['argv'].index(flag)+1]==value,(flag,value)
assert '--ple-on-ssd' in native_start['argv']
for flag,value in (('--prompt-tokens',str(args.prompt_tokens)),('--output-tokens','256'),
                   ('--prefill-rows','2048'),('--temperature','1'),('--top-k','20'),
                   ('--top-p','.95'),('--seed','1234')):
    assert original_start['argv'][original_start['argv'].index(flag)+1]==value,(flag,value)
reference=json.loads((raw/'reference-before.json').read_text())
model_stats=json.loads((raw/'model-stat-before.json').read_text())
payload={'attempt':name,'reference_id':reference['Id'],'containers':containers,
         'identities':identities,'groups':sorted(groups),
         'model':'/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534',
         'model_stats':model_stats,'manifest_sha256':run['compiled_source']['manifest_sha256'],
         'native_binary_sha256':run['native_binary_sha256'],
         'observed_binary_sha256':run['observed_binary_sha256']}
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10',
      '-o','ConnectionAttempts=1','paperboy@192.168.5.158','python3 -B -c '+shlex.quote(REMOTE)]
remote=subprocess.run(argv,input=json.dumps(payload),text=True,capture_output=True,timeout=120)
(out/'postflight-stderr.log').write_text(remote.stderr)
assert remote.returncode==0,remote.stderr
post=json.loads(remote.stdout)
(out/'independent-postflight.json').write_text(json.dumps(post,indent=2)+'\n')
assert post['passed'],post
review={'schema':'synapse-lie.collective-c1-local-review.v3','scope':f'C1 physical {args.prompt_tokens}/output256, SSD PLE, KV8, chunk2048; current-source rebuild, instrumented values only, no timing claim',
        'source_commit':run['source_commit'],'engine_source_manifest_sha256':run['compiled_source']['manifest_sha256'],
        'matched_fields':692,'exact_logits':256,'matched_output_ids':256,
        'telemetry_violations':0,'arms':arms,'collection_files_verified':receipt['files_verified'],
        'independent_postflight_sha256':sha(out/'independent-postflight.json'),
        'field_comparison_sha256':sha(raw/'field-comparison.json'),
        'run_sha256':sha(raw/'run.json'),'passed':True}
(out/'local-review.json').write_text(json.dumps(review,indent=2)+'\n')
print(json.dumps({'attempt':name,'passed':True,'matched_fields':692,'matched_output_ids':256,
                  'postflight_sha256':review['independent_postflight_sha256']}))
