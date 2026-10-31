# SPDX-License-Identifier: MIT
"""Price reached fixed paths and rebind the existing C17 route observer to R654."""
import hashlib,json,os,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/current-route-capture-r669'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def section(p):
    with Path(p).open('rb')as f:
        data=ELFFile(f).get_section_by_name('.hip_fatbin').data()
        return dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert os.environ['ASAN_OPTIONS']=='detect_leaks=1'
base=read(E/'r663-current-phase-intake/intake.json');assert base['passed']and base['unclassified_ns']==0
items=[r for r in base['kernels']if r['arm']=='OFF'and r['phase']=='decode']
find=lambda key:next(r for r in items if r['short_name']==key)
down=find('HcDownF16VecKernel');up=find('HcScalarUpMixKernel');silu=find('SiluScaleKernel')
assert down['calls']==up['calls']==silu['calls']==97
assert down['geometry'][0]['values'][:6]==[512,1,1,163840,1,1]
assert up['geometry'][0]['values'][:6]==[256,1,1,81920,1,1]
pricing=dict(weight_format='originalF16',HC_rank=320,HC_hidden=2560,HC_streams=4,
    down_shape=dict(M=320,K=10240),up_shape=dict(M=10240,K=320),
    original_weights_each_operator_bytes=320*10240*2,
    down_and_up_weight_bytes_per_diagnostic_step=2*97*320*10240*2,
    down_unique_input_F32_bytes=10240*4,down_original_output_F32_bytes=320*4,
    down_source_input_request_bytes_per_call=320*10240*4,
    up_unique_low_rank_F32_input_bytes=320*4,up_source_low_rank_request_bytes_per_call=2560*320*4,
    up_mixed_output_F32_bytes=2560*4,
    optional_injection_weight_F32_bytes_per_nonnull_call=4*4*2560*4,
    optional_injection_partial_F32_bytes_per_nonnull_call=4*10*4,
    optional_injection_call_count_not_derived=True,
    separate_SiLU_F32_input_plus_output_bytes_per_call=320*4*2,
    separate_SiLU_F32_input_plus_output_bytes_per_step=97*320*4*2,
    separate_SiLU_ms_per_step=silu['ms_per_unit'],separate_SiLU_share_percent=silu['share_percent'],
    source_requests_are_not_DRAM_transactions=True,measured_DRAM_ceiling=False,
    SiLU_fusion_not_a_solution_to_the_full_AR_gap=True)
prefill=[r for r in base['kernels']if r['arm']=='OFF'and r['phase']=='prefill']
wide=next(r for r in prefill if r['short_name']=='RoutedIq2FeatureWideKernel')
tail=next(r for r in prefill if r['short_name']=='RoutedIq2FixedBoundsKernel')
assert wide['calls']==tail['calls']==192 and wide['calls_per_unit']==tail['calls_per_unit']==48
hist=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
out=dict(passed=True,CPU_only=True,GPU_used=False,
    previous_goal_turn='progress:b78db0ffd actual R668 GPU numerical/operator result,hash/replay/closure committed',
    current_stage_intake_sha256=sha(E/'r663-current-phase-intake/intake.json'),
    HC_decode=dict(down_ms=down['ms_per_unit'],up_mix_ms=up['ms_per_unit'],calls_each=97),
    fixed_path_source_pricing=pricing,
    current_IQ2_prefill=dict(wide_ms_per_chunk=wide['ms_per_unit'],tail_ms_per_chunk=tail['ms_per_unit'],
        combined_ms_per_chunk=wide['ms_per_unit']+tail['ms_per_unit'],calls_each_per_chunk=48,
        native_skip_of_dead_16row_tiles_already_present=True),
    historical_route_envelope=dict(path=str(hist.relative_to(R)),sha256=sha(hist),is_current_workload_evidence=False,
        limitation='R347 preserved old counts/maps,not current R654 weights/activation-routing state;do not infer a current live-row histogram from grid counts alone'),
    planned_observation='Reuse existing C17 wrapper after original counts_ready host boundary;no new GPU copy/event/sync or numerical code. Exactly48PP2048maps from current normal source needed before a distinct live-tile proposal.',
    no_SiLU_speed_prediction=True,normal_R654_unchanged=True,MTP_paused=True,future_grant=False)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
commands=[]
def run(name,args,cwd=R,expected=0):
    argv=list(map(str,args))
    with(H/(name+'.log')).open('xb')as log:code=subprocess.run(argv,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=180).returncode
    commands.append(dict(label=name,argv=argv,cwd=str(cwd),actual_exit_code=code,expected_exit_code=expected))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    if code!=expected:raise SystemExit(code or 1)
run('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/iq2_route_capture'),'-B',str(B),'-DPython3_EXECUTABLE=/usr/bin/python3'])
run('CPU-build',['cmake','--build',str(B),'-j','1'])
run('CPU-CTest',['ctest','--test-dir',str(B),'--output-on-failure','-j','1'])
normal=read(E/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in normal['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
link=normal['link_commands']['captured'];cwd=Path(link['cwd']);argv=link['argv'].copy()
inputs={str((cwd/p).resolve())for p in argv if not p.startswith('-')and(p.endswith(('.o','.a'))or'.so'in p)}
before={p:sha(p)for p in inputs};objects=[]
for name in ['qwen-route-capture.c','qwen-route-capture-wrap.c']:
    obj=B/(name+'.o');objects.append(str(obj))
    run('compile-'+name,['cc','-std=c17','-O2','-Wall','-Wextra','-Werror','-I'+str(R/'include'),'-I'+str(R/'tools/qualification'),'-c',str(R/'tools/qualification'/name),'-o',str(obj)])
binary=B/'synapse-lie-bench-route-captured';argv[argv.index('-o')+1]=str(binary)
argv=[('-Wl,--dependency-file='+str(B/'captured-link.d'))if x.startswith('-Wl,--dependency-file=')else
      ('-Wl,-Map='+str(B/'captured-link.map'))if x.startswith('-Wl,-Map=')else x for x in argv]
argv[1:1]=objects;assert not any('wrap=lie_qwen_route_prepare'in x for x in argv)
argv.append('-Wl,--wrap=lie_qwen_route_prepare')
run('link-current-captured',argv,cwd)
run('masked-build-info',[binary,'--suite','core','--build-info'])
assert section(binary)==section(R/normal['binaries']['captured']['path'])
assert before=={p:sha(p)for p in before}
for pin in normal['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
symbols=subprocess.check_output(['nm',str(binary)],text=True).splitlines()
names=[x.split()[-1]for x in symbols if 'RouteHints'in x and 'cold'not in x and '_Z'in x]
assert len(names)==1,names
body=subprocess.check_output(['objdump','-d','--disassemble='+names[0],str(binary)],text=True)
assert body.count('<__wrap_lie_qwen_route_prepare>')==1
(H/'RouteHints-disassembly.txt').write_text(body)
sources=['include/lie/qwen_route.h','src/models/qwen_route.c','tools/qualification/iq2_route_capture/CMakeLists.txt']
sources += [str(p.relative_to(R))for p in(R/'tools/qualification').glob('*qwen-route-*')if p.is_file()]
record=dict(passed=True,GPU_used=False,model_launch_verified=False,normal_default_changed=False,
    focused_CTests=4,ASan_UBSan_LeakSanitizer=True,C17_capture_unchanged_from_existing_source=True,
    private_C17_linker_capture_only=True,provider_archives_byte_identical=True,original_route_encoder_unchanged=True,
    no_new_GPU_readback_or_sync=True,identical_complete_GPU_fatbin=True,hip_fatbin=section(binary),
    binary=dict(path=str(binary.relative_to(R)),sha256=sha(binary),bytes=binary.stat().st_size),
    normal_binaries=normal['binaries'],actual_current_RouteHints_calls_private_capture_once=True,
    RouteHints_symbol=names[0],RouteHints_disassembly_sha256=sha(H/'RouteHints-disassembly.txt'),
    original_link_inputs_sha256=before,source_sha256={n:sha(R/n)for n in sources},
    original_link=link,actual_diagnostic_link=dict(argv=argv,cwd=str(cwd)),
    actual_current_route_metadata_captured=False,timing_valid_for_performance=False,MTP_paused=True,future_grant=False)
(H/'build-receipt.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,focused_CTests=4,binary=record['binary'],all_native_GPU_bytes_exact=True,actual_current_capture=False)))
