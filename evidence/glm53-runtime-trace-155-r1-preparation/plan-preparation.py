# SPDX-License-Identifier: MIT
import datetime,hashlib,json,os,re,subprocess
from pathlib import Path
r=Path.cwd();old=json.loads((r/'config/glm53-optimized-model-functional-155-r1-plan.json').read_text())
d=r/'evidence/glm53-runtime-trace-155-r1-preparation';d.mkdir()
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
epoch=Path(old['epoch']);reg=epoch/'runs.jsonl'
last=json.loads(reg.read_text().splitlines()[-1]);assert last['event']=='release' and last['run_id']==old['run_id']
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip();assert boot==old['boot']
lines=Path('/proc/net/fib_trie').read_text().splitlines()
ips=sorted({re.search(r'(\d+\.\d+\.\d+\.\d+)',lines[i-1]).group(1) for i,l in enumerate(lines) if '/32 host LOCAL' in l})
assert old['host'] in ips
fm=subprocess.run(['findmnt','-n','-o','UUID','--target',old['epoch']],capture_output=True,text=True);assert fm.returncode==0 and fm.stdout.strip()==old['filesystem_UUID']
assert not os.listdir('/sys/class/kfd/kfd/proc')
st=(epoch/'gpu.lock').stat();assert {'device':st.st_dev,'inode':st.st_ino}==old['lease']
for f,h in old['source'].items():assert H(r/f)==h,f
for path,expected in old['models'].items():
 st=os.stat(path);assert {f:getattr(st,f) for f in expected}==expected
p=dict(old);p['run_id']='glm53-runtime-trace-155-r1';p['previous_run_id']=old['run_id'];p['previous_registry_sha256']=H(reg)
p['source']=dict(old['source'])
deps=['/opt/rocm/bin/rocprofv3','/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so','/opt/rocm/lib/librocprofiler-sdk.so']
for x in deps:p['source'][x]=H(x)
p['source']['config/glm53-optimized-model-functional-qualification.json']=H(r/'config/glm53-optimized-model-functional-qualification.json')
p['command']=list(old['command']);oi=p['command'].index('--output')+1;p['command'][oi]='evidence/'+p['run_id']+'/bench.jsonl'
p['environment']=dict(old.get('environment',{}))|{'ROCPROFILER_LIBRARY_CTOR':'1','LD_PRELOAD':'/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so:/opt/rocm/lib/librocprofiler-sdk.so','ROCP_TOOL_LIBRARIES':'/opt/rocm/lib/rocprofiler-sdk/librocprofiler-sdk-tool.so','ROCPROF_OUTPUT_FILE_NAME':'glm53-trace','ROCPROF_OUTPUT_PATH':str(r/'evidence'/p['run_id']),'ROCPROF_OUTPUT_FORMAT':'csv','ROCPROF_HIP_RUNTIME_API_TRACE':'1','ROCPROF_KERNEL_TRACE':'1','ROCPROF_MEMORY_COPY_TRACE':'1','ROCPROF_MEMORY_ALLOCATION_TRACE':'1','ROCPROF_STATS':'1'}
p['scope']='Unchanged original-weight functional workload with installed ROCm tracing; attribution only, not performance qualification'
p['runtime_trace']={'installed_tool':deps[0],'tool_version':'1.1.0','kernel_dispatch':True,'hip_runtime_api':True,'memory_copies':True,'memory_allocations':True,'counter_collection':False,'PC_sampling':False,'numerical_source_changed':False,'benchmark_source_changed':False,'executable_changed':False,'repeated_control_for_new_runtime_trace_only':True,'instrumented_timings_not_performance_results':True}
p['preparation_directory']=str(d.relative_to(r))
meta={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'host':p['host'],'local_IPs':ips,'boot':boot,'filesystem_UUID':fm.stdout.strip(),'original_lease':p['lease'],'registry_last':last,'registry_sha256':H(reg),'source_count':len(p['source']),'global_KFD':[],'GPU_started':False,'model_payload_access':False,'dependencies_installed':False,'peer_confirmation_required':False}
with (d/'host-metadata.json').open('x') as f:json.dump(meta,f,indent=2);f.write('\n')
p['source'][str((d/'host-metadata.json').relative_to(r))]=H(d/'host-metadata.json')
pp=r/'config/glm53-runtime-trace-155-r1-plan.json'
with pp.open('x') as f:json.dump(p,f,indent=2);f.write('\n')
print(json.dumps({'plan':str(pp.relative_to(r)),'sha256':H(pp),'source_count':len(p['source']),'executable_sha256':p['executable_sha256'],'host':p['host'],'peer_confirmation_required':False}))
