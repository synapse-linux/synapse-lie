#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One bounded .155 GLM GPU command from a frozen plan; preserve every result."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import subprocess
import time
ROOT=Path(__file__).resolve().parents[1]
LONG_SCHEMA='synapse-lie.glm53-gpu155-long-window.v1'
PROFILE_SCHEMA='synapse-lie.glm53-gpu155-long-profile.v1'
CANDIDATE_LONG_SCHEMA='synapse-lie.glm53-gpu155-long-dpp-cap256.v1'
CAP128_LONG_SCHEMA='synapse-lie.glm53-gpu155-long-dpp-cap128.v1'
CHUNK_COMPARE_SCHEMA='synapse-lie.glm53-gpu155-kyojin-chunk-128k.v1'
CHUNK_STARTUP_DIAGNOSTIC_SCHEMA='synapse-lie.glm53-gpu155-kyojin-chunk-startup-diagnostic.v1'
SCORE_TILE128K_SCHEMA='synapse-lie.glm53-gpu155-index-score-tile128k.v1'
FLAT_HC2_ALIAS_SCHEMA='synapse-lie.glm53-gpu155-flat-hc2-alias-128k.v1'
LONG_MODEL='/run/media/paperboy/models/models/gguf/antirez/glm-5.3-flash-gguf/GLM-5.3-Flash-Q2.gguf'
LONG_BINARY_SHA256='039086e355ce4e85e5b94bbdc6c442db5c3b854827e4c1416c1a6412756c3b66'
CANDIDATE_LONG_EXE='.deps/glm53-index-dpp-cap256-candidate-r1/synapse-lie-bench'
CANDIDATE_LONG_SHA256='6caffe506d309da53163c1411822b17ec85cdbff8f64161405b084594b317b0c'
CAP128_LONG_EXE='.deps/glm53-index-dpp-cap128-candidate-r1/synapse-lie-bench'
CAP128_LONG_SHA256='c0a1d1f66293f83f2dd01228bcf84719b843820970b21bbed051bb8f0556f06d'
CHUNK_COMPARE_EXE='.deps/glm53-kyojin-chunk-capacity-r1/synapse-lie-bench'
CHUNK_COMPARE_SHA256='b4e0ad8abf0e5c1c6a56e602d7a2357a4b001916c54368097af33a86c02bb848'
CHUNK_STARTUP_DIAGNOSTIC_SHA256='f516f2947bd3cfb4467b8a139f4f5ad9418e32e6f05e5a5c35084d943c9595e4'
SCORE_TILE128K_EXE='.deps/glm53-index-score-tile128k-kyojin-r1/synapse-lie-bench'
SCORE_TILE128K_SHA256='492df5910230a084337ffb35c53ef19f43b1570f706ff21be158afe3f48b4d59'
FLAT_HC2_ALIAS_EXE='.deps/glm53-flat-hc2-alias-kyojin-r1/synapse-lie-bench'
FLAT_HC2_ALIAS_SHA256='92a3f9f7b9b129c8ce5282cef47e77e5281e421c767416ebc912f9a0f60429dc'
PROFILE_TOOL='/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so'
PROFILE_SDK='/opt/rocm/lib/librocprofiler-sdk.so'
MODEL_FIELDS=('st_dev','st_ino','st_size','st_mtime_ns','st_ctime_ns','st_atime_ns')
LONG_POINTS={
    131072: (131200,'evidence/glm53-existing-bench-input-131072-r1/physical-ids.json',
             'c28c9f84ee5f7e501fe251964443439083d7459aad294d8d907ba3c5374e2f39'),
    262144: (262272,'evidence/glm53-existing-bench-input-262144-r1/physical-ids.json',
             '857b7d22cb0630597d2def243434ae2191acea8576d87bea323d3a73a7a9a4df'),
}

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def profile_environment(run_id):
    return {
        'LC_ALL':'C','TZ':'UTC','ROCPROFILER_LIBRARY_CTOR':'1',
        'LD_PRELOAD':f'{PROFILE_TOOL}:{PROFILE_SDK}',
        'ROCP_TOOL_LIBRARIES':PROFILE_TOOL,
        'ROCPROF_OUTPUT_FILE_NAME':f'{run_id}-trace',
        'ROCPROF_OUTPUT_PATH':str(ROOT/'evidence'/run_id),
        'ROCPROF_OUTPUT_FORMAT':'csv','ROCPROF_KERNEL_TRACE':'1',
        'ROCPROF_STATS':'1',
    }
def identity(pid):
    try:
        s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start=int(s[19]),group=int(s[2]),state=s[0])
    except FileNotFoundError:return None

def read_thermal_sensors(root=Path('/sys/class/hwmon')):
    """Return all CPU package and AMD GPU temperature readings in Celsius."""
    cpu=[];gpu=[]
    for device in sorted(root.glob('hwmon*')):
        try:name=(device/'name').read_text().strip()
        except OSError:continue
        target=cpu if name=='k10temp' else gpu if name=='amdgpu' else None
        if target is None:continue
        for sensor in sorted(device.glob('temp*_input')):
            try:target.append(int(sensor.read_text().strip())/1000.0)
            except (OSError,ValueError):continue
    return cpu,gpu

def validate_command(p):
    """Keep the historic short-window contract; pin the new long C1 workload."""
    assert p['host']=='192.168.5.155'
    command=p['command'];exe=(ROOT/command[0]).resolve()
    if p['schema'] in (LONG_SCHEMA,PROFILE_SCHEMA,CANDIDATE_LONG_SCHEMA,CAP128_LONG_SCHEMA,
                       CHUNK_COMPARE_SCHEMA,CHUNK_STARTUP_DIAGNOSTIC_SCHEMA,
                       SCORE_TILE128K_SCHEMA,FLAT_HC2_ALIAS_SCHEMA):
        assert 1<=p['timeout_seconds']<=3900
        assert p['run_id'] and '/' not in p['run_id'] and p['run_id'] not in ('.','..')
        point=p['prompt_tokens'];assert point in LONG_POINTS
        if p['schema']==CAP128_LONG_SCHEMA:
            assert exe==ROOT/CAP128_LONG_EXE
            assert p['executable_sha256']==CAP128_LONG_SHA256
        elif p['schema']==SCORE_TILE128K_SCHEMA:
            assert point==131072
            assert exe==ROOT/SCORE_TILE128K_EXE
            assert p['executable_sha256']==SCORE_TILE128K_SHA256
            assert p.get('chunk_tokens')==2048
        elif p['schema']==FLAT_HC2_ALIAS_SCHEMA:
            assert point==131072
            assert exe==ROOT/FLAT_HC2_ALIAS_EXE
            assert p['executable_sha256']==FLAT_HC2_ALIAS_SHA256
            assert p.get('chunk_tokens')==2048
        elif p['schema'] in (CHUNK_COMPARE_SCHEMA,CHUNK_STARTUP_DIAGNOSTIC_SCHEMA):
            assert point==131072
            assert exe==ROOT/CHUNK_COMPARE_EXE
            expected_sha=(CHUNK_STARTUP_DIAGNOSTIC_SHA256
                          if p['schema']==CHUNK_STARTUP_DIAGNOSTIC_SCHEMA
                          else CHUNK_COMPARE_SHA256)
            assert p['executable_sha256']==expected_sha
            assert type(p['chunk_tokens']) is int and p['chunk_tokens'] in (2048,4096)
        elif p['schema']==CANDIDATE_LONG_SCHEMA:
            assert p['prompt_tokens']==262144
            assert exe==ROOT/CANDIDATE_LONG_EXE
            assert p['executable_sha256']==CANDIDATE_LONG_SHA256
        else:
            assert exe.is_relative_to(ROOT/'run') and exe.name=='lossless-head64'
            assert p['executable_sha256']==LONG_BINARY_SHA256
        capacity,tokens_file,tokens_sha256=LONG_POINTS[point]
        assert p['models']=={LONG_MODEL:p['models'][LONG_MODEL]}
        assert set(p['models'][LONG_MODEL])==set(MODEL_FIELDS)
        assert all(type(p['models'][LONG_MODEL][field]) is int for field in MODEL_FIELDS)
        assert p['source'][tokens_file]==tokens_sha256
        assert p['source']['tools/run-glm53-gpu-155.py']
        assert 0<p['cpu_limit_celsius']<=98
        gpu_limit=p.get('gpu_limit_celsius',p['cpu_limit_celsius'])
        assert type(gpu_limit) is int and 0<gpu_limit<=105
        chunk=(p['chunk_tokens'] if p['schema'] in
               (CHUNK_COMPARE_SCHEMA,CHUNK_STARTUP_DIAGNOSTIC_SCHEMA,
                SCORE_TILE128K_SCHEMA,FLAT_HC2_ALIAS_SCHEMA) else 2048)
        expected=[command[0],'--suite','core','--model',LONG_MODEL,
                  '--tokens-file',tokens_file,'--context',str(capacity),
                  '--chunk',str(chunk),'--users','1','--tg','128',
                  '--warmups','0','--repetitions','1','--timeout-ms','3600000',
                  '--kv-cache-ram-mb','0','--output',
                  f"evidence/{p['run_id']}/bench.jsonl"]
        assert command==expected,'Long-context command differs from frozen C1 contract'
        if p['schema']==PROFILE_SCHEMA:
            assert point==262144,'Only the measured 256K point is profiled'
            assert p.get('instrumentation')=='rocprofiler-kernel-csv'
            assert p.get('headline_eligible') is False
            assert p.get('environment')==profile_environment(p['run_id'])
            assert set(p.get('external_source',{}))=={PROFILE_TOOL,PROFILE_SDK}
        else:
            assert p.get('environment',{})=={},'No environment overrides in long-context run'
            assert not p.get('external_source')
    else:
        assert p['schema']=='synapse-lie.glm53-gpu155-window.v1'
        assert p['timeout_seconds']<=1200
        assert exe.is_relative_to(ROOT/'.deps') and exe.name in (
            'test_glm53_numeric_gpu','test_glm53_kda_gpu','synapse-lie-glm53',
            'test_glm53_dsa_gpu','test_glm53_index_wmma_gpu','synapse-lie-bench')
    return exe

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);a=parser.parse_args()
    plan_path=Path(a.plan).resolve();p=json.loads(plan_path.read_text())
    exe=validate_command(p)
    out=ROOT/'evidence'/p['run_id'];assert not out.exists(),'Evidence already exists'
    out.mkdir(parents=True)
    def save(name,obj):
        with (out/name).open('x') as f:
            json.dump(obj,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    def probe():
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        assert boot==p['boot'],'Wrong .155 boot'
        kfd=Path('/dev/kfd')
        render_dir=Path('/dev/dri')
        render_nodes=sorted(render_dir.glob('renderD*')) if render_dir.is_dir() else []
        assert kfd.exists() and stat.S_ISCHR(kfd.stat().st_mode) and os.access(kfd,os.R_OK|os.W_OK), 'ROCm KFD device is absent or inaccessible'
        accessible_render=[str(node) for node in render_nodes if node.is_char_device() and os.access(node,os.R_OK|os.W_OK)]
        assert accessible_render, 'DRM render device is absent or inaccessible'
        owners=sorted(int(x) for x in os.listdir('/sys/class/kfd/kfd/proc'))
        cpu_temps,gpu_temps=read_thermal_sensors()
        gpu_limit=p.get('gpu_limit_celsius',p['cpu_limit_celsius'])
        assert cpu_temps and max(cpu_temps)<=p['cpu_limit_celsius'],('CPU thermal guard',cpu_temps)
        assert gpu_temps and max(gpu_temps)<=gpu_limit,('GPU thermal guard',gpu_temps)
        return dict(at=now(),boot=boot,kfd_device=str(kfd),render_devices=accessible_render,
                    kfd_clients=owners,cpu_celsius=cpu_temps,gpu_celsius=gpu_temps,
                    cpu_limit_celsius=p['cpu_limit_celsius'],gpu_limit_celsius=gpu_limit)
    pre=probe();save('preflight.json',pre);assert not pre['kfd_clients']
    for name,h in p['source'].items():assert digest(ROOT/name)==h,name
    for name,h in p.get('external_source',{}).items():assert digest(Path(name))==h,name
    command=p['command']
    assert digest(exe)==p['executable_sha256'];command=[str(exe),*command[1:]]
    for item in p.get('host_checks',[]):assert json.loads((ROOT/item).read_text())['exit_code']==0,item
    models={}
    fields=MODEL_FIELDS
    for name,expected in p.get('models',{}).items():
        st=os.stat(name);actual={f:getattr(st,f) for f in fields};assert actual==expected;models[name]=actual
    epoch=Path(p['epoch']);lock=epoch/'gpu.lock';registry=epoch/'runs.jsonl'
    fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW) # Existing acknowledged inode only.
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        st=os.fstat(fd);lease=dict(device=st.st_dev,inode=st.st_ino);assert lease==p['lease']
        assert (lock.stat().st_dev,lock.stat().st_ino)==(st.st_dev,st.st_ino)
        previous=[json.loads(x) for x in registry.read_text().splitlines()]
        assert previous[-1]['event']=='release' and digest(registry)==p['previous_registry_sha256'],'Registry advanced'
        current=probe();assert not current['kfd_clients']
        def event(obj):
            with registry.open('a') as f:f.write(json.dumps(obj,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
        admit=dict(event='admit',run_id=p['run_id'],at=now(),boot=p['boot'],lease=lease,supervisor=identity(os.getpid()),plan_sha256=digest(plan_path),preflight=current)
        save('admission.json',admit);event(admit)
        reason=None;cpu=[];gpu=[]
        with (out/'command.stdout').open('xb') as stdout,(out/'command.stderr').open('xb') as stderr:
            child=subprocess.Popen(command,cwd=ROOT,stdout=stdout,stderr=stderr,start_new_session=True,env=os.environ|p.get('environment',{}))
            ident=identity(child.pid);save('child.json',ident);start=time.monotonic()
            try:
                while child.poll() is None:
                    obs=probe();cpu+=obs['cpu_celsius'];gpu+=obs['gpu_celsius']
                    assert all(pid==child.pid for pid in obs['kfd_clients']),'Foreign KFD owner observed'
                    if time.monotonic()-start>p['timeout_seconds']:raise TimeoutError('GLM GPU window timeout')
                    time.sleep(0.1)
            except BaseException as exc:
                reason=repr(exc)
                if child.poll() is None:
                    live=identity(child.pid);assert live and ident and live['start']==ident['start']
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=3)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL)
            rc=child.wait()
        save('command.json',dict(command=command,environment=p.get('environment',{}),
                                 instrumentation=p.get('instrumentation','none'),
                                 exit_code=rc,guard_reason=reason,
                                 cpu_peak=max(cpu) if cpu else None,
                                 gpu_peak=max(gpu) if gpu else None,finished=now()))
        assert identity(child.pid) is None
        groups=[x for d in Path('/proc').iterdir() if d.name.isdecimal() if (x:=identity(int(d.name))) and x['group']==child.pid];assert not groups
        after=probe();save('postflight.json',after)
        # KFD driver teardown may outlive the already-reaped process briefly.
        # Only observe that exact retired child; never treat foreign owners as free.
        if after['kfd_clients']==[child.pid]:
            until=time.monotonic()+3
            while after['kfd_clients']==[child.pid] and time.monotonic()<until:
                time.sleep(0.1);after=probe()
            save('postflight-recheck.json',after)
        assert not after['kfd_clients']
        for name,expected in models.items():
            st=os.stat(name);assert {f:getattr(st,f) for f in fields}==expected,('Changed model identity',name)
        artifacts={x.name:digest(x) for x in out.iterdir() if x.is_file()}
        assert all(digest(out/name)==h for name,h in artifacts.items())
        save('collection.json',dict(at=now(),artifacts=artifacts,verified=True,model_stats_unchanged=True))
        release=dict(event='release',run_id=p['run_id'],at=now(),boot=p['boot'],lease=lease,actual_exit_code=rc,child_retired=True,group_retired=True,kfd_clients=[],collection_sha256=digest(out/'collection.json'))
        save('release.json',release);event(release);fcntl.flock(fd,fcntl.LOCK_UN)
        print(json.dumps(release));return 0 if rc==0 and reason is None else 1
    finally:os.close(fd)
if __name__=='__main__':raise SystemExit(main())
