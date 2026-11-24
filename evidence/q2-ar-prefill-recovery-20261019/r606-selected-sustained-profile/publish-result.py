# SPDX-License-Identifier: MIT
"""Publish measured selected-build costs and the separate used/reserved resource audit."""
import collections,csv,hashlib,importlib.util,json,math,statistics,struct
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];q=read(root/'independent-review.json');v=read(H/'verification.json')
assert q['passed']and v['passed']and v['exact_CPU_replay']and v['artifact_hashes_verified']==44
assert read(H/'independent-exact-CPU-replay.json')['exact_saved_review_replayed']
assert read(H/'external-check.json')['passed']and sha(root/'strong-closure.json')==v['strong_sha256']and sha(root/'release.json')==v['release_sha256']
static=read(H/'prefill-static-audit.json');assert static['passed']and len(static['full_function_audits'])==3
descriptors=[]
for f in static['full_function_audits']:
    assert sha(R/f['module'])==f['module_sha256']and sha(H/f['disassembly'])==f['disassembly_sha256']
    m=f['metadata'];assert m['.wavefront_size']==32
    with(R/f['module']).open('rb')as stream:
        e=ELFFile(stream);symbols=e.get_section_by_name('.symtab').get_symbol_by_name(m['.symbol']);assert len(symbols)==1
        s=symbols[0];sec=e.get_section(s['st_shndx']);offset=s['st_value']-sec['sh_addr'];data=sec.data()[offset:offset+64]
        assert len(data)==64;resource1=struct.unpack_from('<I',data,48)[0];reserved=((resource1&63)+1)*8
    assert m['.vgpr_count']<=reserved
    actual=[]
    for profile in q['profiles']:
        path=root/profile['trace_path'];assert sha(path)==profile['trace_sha256']
        observed=set()
        with path.open()as stream:
            for row in csv.DictReader(stream):
                if row['Kernel_Name']==f['reached_name']:observed.add((int(row['VGPR_Count']),int(row['LDS_Block_Size']),int(row['Scratch_Size'])))
        assert len(observed)==1;count,LDS,scratch=observed.pop();assert count==reserved and scratch==m['.private_segment_fixed_size']
        actual.append(dict(depth=profile['depth'],profiler_reserved_VGPR=count,profiler_LDS_bytes=LDS,scratch=scratch))
    descriptors.append(dict(reached_name=f['reached_name'],metadata_used_VGPR=m['.vgpr_count'],descriptor_reserved_VGPR=reserved,
        compute_pgm_rsrc1=hex(resource1),metadata_LDS_bytes=m['.group_segment_fixed_size'],observed=actual))
assembly=read(H/'device-assembly-resource-lines.json');lines='\n'.join(assembly['lines'])
assert '.amdhsa_next_free_vgpr 241'in lines and '; NumVgprs: 211'in lines and '; NumVGPRsForWavesPerEU: 241'in lines
assert read(H/'device-assembly-exit.json')['actual_exit_code']==0
assert descriptors[0]['metadata_used_VGPR']==211 and descriptors[0]['descriptor_reserved_VGPR']==248
module_rows=read(H/'descriptor-all-prefill-functions.json')
assert any(x['used']==220 and x['reserved']==248 and x['LDS']==49152 for x in module_rows)
pin='f58b06dce1f9c15707c5f808fd002e18c2accf7e'
sources=dict(compiler_pin=pin,compiler='AMD clang22.0.0git',
    assembler_policy='https://github.com/ROCm/llvm-project/blob/'+pin+'/llvm/lib/Target/AMDGPU/AMDGPUAsmPrinter.cpp#L988-L999',
    descriptor_contract='https://rocm.docs.amd.com/projects/llvm-project/en/docs-7.2.3/LLVM/llvm/html/AMDGPUUsage.html',
    distinction='Compiler metadata used count,compiler waves-per-EU reservation and descriptor allocation are distinct. No occupancy improvement or defect follows from used-count reduction alone.',
    source_interpretation='Pinned compiler emits reservation as maximum of usage and its waves-per-EU minimum. Re-emitted assembly independently records211used/241requested;descriptor and both traces show248allocated.',
    no_compiler_or_binary_patch=True,actual_occupancy_measured=False,performance_cause_proven=False)
put(H/'resource-depth.json',dict(passed=True,functions=descriptors,compiler_policy=sources,assembly_sha256=sha(H/'selected-source-device.s'),selected_binary_changed=False))
spec=importlib.util.spec_from_file_location('saved_helpers',root/'stage-helpers.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
summaries=[];families=[];kernels=[];steps=[]
for profile in q['profiles']:
    n=profile['depth'];d=profile['decode'];pf=profile['prefill'];assert profile['actual_decode_steps']==128
    sample_durations=collections.defaultdict(list);sample_families=collections.defaultdict(list);phase=None
    with(root/profile['trace_path']).open()as stream:events=list(csv.DictReader(stream))
    for row in sorted(events,key=lambda r:(int(r['Start_Timestamp']),int(r['End_Timestamp']))):
        name=row['Kernel_Name']
        if '::EmbedKernel('in name:phase='prefill'if int(row['Grid_Size_X'])//256==2048 else'decode'
        if phase is not None:
            duration=int(row['End_Timestamp'])-int(row['Start_Timestamp']);assert duration>0
            sample_durations[phase,name].append(duration);sample_families[phase,helper.family(name)].append(duration)
    def stats(values):
        assert values;ordered=sorted(values)
        return dict(dispatches=len(values),mean_dispatch_us=sum(values)/len(values)/1e3,p95_dispatch_us=ordered[math.ceil(len(values)*.95)-1]/1e3)
    spans=sum(x['span_ns']for x in profile['steps']);assert spans<=d['span_ns']and not d['overlap_ns']
    summary=dict(depth=n,actual_decode_steps=128,prefill_chunks=profile['prefill_chunks'],
        kernel_ms_per_decode=d['kernel_ns']/128e6,span_ms_per_decode=d['span_ns']/128e6,gap_ms_per_decode=d['gap_ns']/128e6,
        within_step_gap_ms_per_decode=sum(s['gap_ns']for s in profile['steps'])/128e6,
        between_steps_total_ms=(d['span_ns']-spans)/1e6,first_step_kernel_ms=profile['first_step']['kernel_ns']/1e6,
        remaining127_kernel_ms_per_decode=profile['remaining127_steps']['kernel_ns']/127e6,
        prefill_kernel_ms_per2048chunk=pf['kernel_ns']/profile['prefill_chunks']/1e6,
        actual_step_divisor_proof=profile['divisor_proof'],unclassified_duration_ns=profile['unclassified_duration_ns'])
    summaries.append(summary)
    for phase,total,divisor in [('prefill',pf,profile['prefill_chunks']),('decode',d,128)]:
        for name,x in total['families'].items():
            values=sample_families[phase,name];assert sum(values)==x['kernel_ns']
            families.append(dict(depth=n,phase=phase,family=name,kernel_ms=x['kernel_ns']/1e6,mean_ms_per_unit=x['kernel_ns']/divisor/1e6,share_percent=x['kernel_ns']/total['kernel_ns']*100,unit='2048inputchunk'if phase=='prefill'else'actualARstep',dispatches_per_unit=len(values)/divisor,**stats(values)))
        for name,x in total['kernels'].items():
            values=sample_durations[phase,name];assert sum(values)==x['kernel_ns']and len(values)==x['calls']
            kernels.append(dict(depth=n,phase=phase,name=name,calls=x['calls'],kernel_ms=x['kernel_ns']/1e6,mean_ms_per_unit=x['kernel_ns']/divisor/1e6,share_percent=x['kernel_ns']/total['kernel_ns']*100,**stats(values)))
    for s in profile['steps']:steps.append(dict(depth=n,index=s['index'],kernel_ms=s['kernel_ns']/1e6,span_ms=s['span_ns']/1e6,gap_ms=s['gap_ns']/1e6))
def csvfile(name,rows):
    with(D/name).open('w',newline='')as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
csvfile('SELECTED-SUSTAINED-PROFILE-R606-FAMILIES.csv',families)
csvfile('SELECTED-SUSTAINED-PROFILE-R606-KERNELS.csv',kernels)
csvfile('SELECTED-SUSTAINED-PROFILE-R606-STEPS.csv',steps)
peaks={}
for f in root.glob('*.observations.json'):
    for row in read(f):
        for k,value in row.get('sensors',{}).items():
            if 'temp' in k and k.endswith('_input'):peaks[k]=max(peaks.get(k,-100000),int(value))
result=dict(schema='lie.qwen.selected-sustained-profile.v1',passed=True,actual_model_profiles=2,selected='R584',
    actual_binary=read(H/'build-proof.json')['binary'],plan_sha256=sha(H/'window-plan.json'),summaries=summaries,
    source_rows_classified=sum(x['trace_rows']-x['startup_rows']for x in q['profiles']),all256_steps_independently_counted=True,
    stage_families=families,top_prefill_resource_depth=descriptors,compiler_policy=sources,
    actual_model_performance_comparison=False,profiled_times_are_not_throughput=True,new_kernel=False,new_precision_narrowing=False,
    normal_default_changed=False,MTP_paused=True,artifact_hashes_verified=44,exact_CPU_replay=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],external_two_scans_passed=True,
    external_scans_precede_CPU_replay=True,leases=[],ports=[],lease_policy=p['lease_policy'],waived_lock_or_port_checks_claimed=False,
    temperature_peaks_mC=peaks,CPU_limit_C=100,local_CPU_limit_C=98,no_owned_GPU_work_remaining=True,
    next='P01 selected SSM input prefill155..158ms/chunk: audit a native128x128 tile retaining BN128/BK2 and original paired-row epilogue,WM4/WN2,versus current256x128/WM8/WN1. Preserve acceptedQ8Bbuffer,full original encoded weights,F16 rounding,K16FMA,SSMstate. Qualify used+reservedVGPR/LDS together and all operator arrays before model timing. Existing128x64 smalltile negative is not evidence for this distinct128x128 tile.',
    goal_complete=False,future_grant=False)
put(H/'result.json',result);put(R/'docs/development/validation/qwen-selected-sustained-profile-2026-10-30.json',result)
table='\n'.join(f"| {x['depth']//1024}K | {x['kernel_ms_per_decode']:.4f} | {x['gap_ms_per_decode']:.4f} | {x['first_step_kernel_ms']:.4f} | {x['remaining127_kernel_ms_per_decode']:.4f} |"for x in summaries)
fam='\n'.join(f"| {name} | "+' | '.join(f"{next(v for v in families if v['depth']==n and v['phase']=='prefill'and v['family']==name)['mean_ms_per_unit']:.3f}"for n in(2048,8192))+' |'for name in ['routed experts and preparation','dense Q8/F16 matrix projection','HC projection and mixing','GDN and PLE recurrent state','attention and indexer'])
(D/'SELECTED-SUSTAINED-PROFILE-R606.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# Selected-build sustained AR and prefill costs — R606

Two actual original-Q2 model traces on the selected R584 captured binary pass.
Same physical corpus, C1 AR, PP/chunk2048, TG128, no MTP, capacity262273/yarn2,
RAM/live/SSD cache off. Each context is one cold original-prefix request; 8K
includes four2048input chunks. Profiler times are diagnostics, not comparable
unprofiled PP/TG benchmarks, a speedup, task quality or a hardware ceiling.

## Actual decode-step attribution

Each of256steps is independently bound to one n1 Embed,48router and36GDN
calls. Every model kernel is classified; phase union/gap/sum closes exactly.

| Context | Kernel ms/step | Empty ms/step | First-step kernel ms | Remaining127 mean kernel ms |
|---|---:|---:|---:|---:|
'''+table+'''

The empty column includes gaps between kernels and steps; almost all observed
gap is inside a step. The earlier one-step intake does not characterize this
complete request. This comparison does not identify a scheduler fix or prove
that all observed empty time exists without instrumentation.

## Prefill costs per2048input chunk

| Family | At2K ms/chunk | Across8K ms/chunk |
|---|---:|---:|
'''+fam+'''

The largest individual kernel is the selected Q8 SSM input projection:
155.273/158.258ms per2048chunk,36calls/chunk. Its original weights are Q8_0;
the matrix operand computation uses the established F16 reconstruction and
unchanged ordered F32 accumulation/SSM epilogue. It is not an F16 model file.
Routed Q2 is149.937/149.578ms and routed IQ2 feature work130.385/129.702ms.
Dense and HC together remain a major requested fixed-path prefill target.

## Used registers are not reserved registers

Full ELF body audits bind the three largest prefill functions to the exact
profiled executable's36static images. Only the native vector module was also
captured as loaded storage; no extra loaded-prefill-module claim is made.

The selected SSM body uses211VGPR by compiler metadata and references registers
only through v210. Its kernel descriptor reserves248VGPR and both actual traces
also report248. The original220used-VGPR SSM body reserves248as well. Thus the
old used-count reduction did not prove a lower actual register reservation.
The selected body retains49,152bytes LDS and zero scratch. Actual occupancy
and the cause of any timing difference remain unmeasured.

A separate GPU-masked local assembly diagnostic, with the installed pinned compiler
and normal flags, emits next_free_vgpr241 and NumVGPRsForWavesPerEU241 alongside
NumVgprs211. Encoding rounds that reservation to248. The compiler explicitly
[separates used registers from its waves-per-EU reservation](https://github.com/ROCm/llvm-project/blob/f58b06dce1f9c15707c5f808fd002e18c2accf7e/llvm/lib/Target/AMDGPU/AMDGPUAsmPrinter.cpp#L988-L999).
This is evidence of compiler policy, not a proven compiler/runtime bug. Neither
the descriptor nor selected binary was patched. Reported compiler occupancy4
is a compile-time estimate, not a measured hardware occupancy result.

The next source hypothesis is a distinct native128x128/BK2,WM4/WN2 prefill
tile, preserving BN128weight reuse, the paired-row epilogue and accepted Q8 B
address path. It may reduce both LDS and live accumulators. Extra activation
traffic and complete fused-state cost must be priced and measured. The earlier
128x64small-tile negative does not qualify or reject this shape. This new tile
is not implemented or admitted by this report. No unchanged Q8 AR retry follows.

Both model commands, masked preflight, frozen review and driver exit0. All44
artifact hashes and exact local CPU replay pass. Two external retirement scans
precede CPU replay and verify owned PID/start/groups absent, KFD empty, unchanged
model metadata and exact registry/release links. Locks and ports are waived;
none are claimed checked. No own GPU job/future grant remains. CPU100C remote,
CPU98C local; no model payload hash, remote build, installation or tuning.

[All families](SELECTED-SUSTAINED-PROFILE-R606-FAMILIES.csv),
[all kernels](SELECTED-SUSTAINED-PROFILE-R606-KERNELS.csv),
[all256steps](SELECTED-SUSTAINED-PROFILE-R606-STEPS.csv).
[Receipt](../../../../../development/validation/qwen-selected-sustained-profile-2026-10-30.json).
''')
state=H.parent/'CURRENT.json';x=read(state)
for k in('active_gpu_window','active_runtime'):x[k]=None
x['previous_goal_turn_classification']='progress:actualR605GPUgate/50hash/replay/closure and R601full256K result committed;no status-only turn'
x['current_goal_turn_classification']='progress:two actual selected-build TG128profiles/256step attribution,44hash/replay/closure and descriptor-vs-used register finding'
last=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=44,future_grant=False)
for k in('latest_release','latest_actual_release','latest_remote_window','latest_window'):x[k]=last
for k in('last_completed_block','latest_completed_block'):x[k]='R606selected-build sustained128-step AR/prefill attribution and actual resource reservation audit closed'
x['r606']=dict(receipt='docs/development/validation/qwen-selected-sustained-profile-2026-10-30.json',actual_GPU_profiles=2,all256_steps_classified=True,metadata_used_VGPR=211,descriptor_reserved_VGPR=248,normal_default_changed=False)
for k in('next_action','next_available_safe_action','next'):x[k]=result['next']
x['owned_gpu_work_remaining']=False;x['goal_complete']=False;x['goal_achieved']=False
put(state,x)
print(json.dumps(dict(passed=True,actual_GPU_profiles=2,artifact_hashes_verified=44,summaries=summaries,SSM_used_VGPR=211,SSM_reserved_VGPR=248)))
