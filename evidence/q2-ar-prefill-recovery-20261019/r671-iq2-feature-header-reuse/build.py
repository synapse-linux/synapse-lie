# SPDX-License-Identifier: MIT
"""Requalify header lifetime over the actual current eight-wave IQ2 producer."""
import hashlib,importlib.util,json,os,re,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/iq2-feature-header-reuse-r671'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert os.environ.get('ASAN_OPTIONS')=='detect_leaks=1'
assert read(E/'r670-current-iq2-route-capture/verification.json')['passed']
current=read(E/'r669-current-fixed-path-route-intake/build-receipt.json')
for pin in current['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
commands=[]
def run(label,argv,expected=0):
    with(H/(label+'.log')).open('xb')as out:
        code=subprocess.run(list(map(str,argv)),cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=240).returncode
    commands.append(dict(label=label,argv=list(map(str,argv)),actual_exit_code=code,expected_exit_code=expected))
    write(H/'commands.json',commands)
    assert code==expected,(label,code)
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
source=R/'kernels/hip/qwen_flash/iq2_paired_owner.inc'
common=['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1']
modes=[('normal',[]),('wave-output',common+['-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION=1']),
    ('half-stage',common+['-DLIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION=1']),
    ('global32',common+['-DLIE_IQ2_FEATURE_ADDRESS_QUALIFICATION=1','-DLIE_IQ2_WEIGHT_ADDRESS_MODE=1'])]
for name,defs in modes:
    tokens=[]
    for s in [H/'parent-paired-owner.inc',source]:
        text=subprocess.check_output(['cc','-E','-P','-x','c',*defs,str(s)],text=True)
        tokens.append(re.sub(r'\s+','',text))
    assert tokens[0]==tokens[1],name
write(H/'native-preprocessing.json',dict(passed=True,GPU_used=False,unchanged_modes=[x[0]for x in modes],
    parent_sha256=sha(H/'parent-paired-owner.inc'),candidate_shared_source_sha256=sha(source)))
old=read(E/'r534-iq2-feature-half-stage-preparation/commands.json')
template=next(x['argv']for x in old if x['label']=='compile-control')
args=[];i=1
while i<len(template):
    if template[i]in ['-o','-MT','-MF','-c']:i+=2;continue
    if template[i]=='-MD':i+=1;continue
    args.append(template[i]);i+=1
assert '--offload-arch=gfx1151'in args and '-std=c++20'in args
unit=R/'kernels/hip/qwen_flash/iq2_feature_wide.hip';probe=R/'tools/qualification/iq2-feature-header-reuse-probe.hip'
run('compile-control',[template[0],*args,'-o',B/'control.o','-c',unit])
run('compile-candidate',[template[0],*args,*common,'-o',B/'candidate.o','-c',probe])
for name,extra,diagnostic in [
    ('without-qualifier',[],b'requires explicit numerical qualification'),
    ('wrong-width',common+['-ULIE_IQ2_FEATURE_WIDE_TILE_ROWS','-DLIE_IQ2_FEATURE_WIDE_TILE_ROWS=64'],b'limited to the reached BN128'),
    ('combined-axis',common+['-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION=1'],b'Do not combine IQ2 header reuse')]:
    run('refuse-'+name,[template[0],*args,*extra,'-fsyntax-only',probe],1)
    assert diagnostic in(H/('refuse-'+name+'.log')).read_bytes()
run('configure-CPU',['cmake','-G','Ninja','-S',R/'tools/qualification/iq2_feature_header_reuse','-B',B/'cpu','-DCMAKE_BUILD_TYPE=Debug'])
run('build-CPU',['cmake','--build',B/'cpu','-j','1'])
run('CPU-CTest',['ctest','--test-dir',B/'cpu','--output-on-failure','-j','1'])
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
from amdgpu_function_isa import count_function,function_extent
spec=importlib.util.spec_from_file_location('metadata','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
metadata=importlib.util.module_from_spec(spec);spec.loader.exec_module(metadata)
def inspect(image,needle,label):
    with image.open('rb')as f:
        elf=ELFFile(f);symbols=list(elf.get_section_by_name('.symtab').iter_symbols())
        names=[s.name for s in symbols if s['st_info']['type']=='STT_FUNC'and s['st_size']and needle in s.name]
        tables={}
        for s in symbols:
            if s['st_info']['type']!='STT_OBJECT'or not s['st_size']or not any(k in s.name for k in ['kIq2HalfHighGrid','ksigns64']):continue
            section=elf.get_section(s['st_shndx']);at=s['st_value']-section['sh_addr'];data=section.data()[at:at+s['st_size']]
            tables[s.name]=dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
    assert len(names)==1 and len(tables)==2,(names,list(tables))
    name=names[0];md=next(x for x in metadata.metadata([image])if x['.name']==name)
    dis=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+name,str(image)],text=True)
    (H/(label+'.asm')).write_text(dis)
    return dict(symbol=name,metadata=md,ISA=count_function(image,name,dis),tables=tables,
        image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size))
baseline=E/'r667-q8-paired-transport-preparation/selected-normal-images/co09.hsaco'
native=inspect(baseline,'RoutedIq2FeatureWideKernel','selected-current')
arms={}
for role,needle in [('control','RoutedIq2FeatureWideKernel'),('candidate','RoutedIq2FeatureHeaderReuseKernel')]:
    with(B/(role+'.o')).open('rb')as f:data=ELFFile(f).get_section_by_name('.hip_fatbin').data()
    spans=codeobject_spans(data);assert len(spans)==1
    at,n=spans[0];image=B/(role+'.hsaco');image.write_bytes(data[at:at+n])
    arms[role]=inspect(image,needle,role)
control,candidate=arms['control'],arms['candidate']
assert control['symbol']==native['symbol']and control['metadata']==native['metadata']
assert control['ISA']['code_sha256']==native['ISA']['code_sha256']
assert control['tables']==candidate['tables']==native['tables']
for k in ['.args','.kernarg_segment_size','.wavefront_size','.max_flat_workgroup_size','.group_segment_fixed_size','.private_segment_fixed_size']:
    assert control['metadata'][k]==candidate['metadata'][k],k
for arm in arms.values():
    assert arm['ISA']['full_function_byte_coverage']and arm['metadata']['.wavefront_size']==32
    assert arm['metadata']['.private_segment_fixed_size']==0 and arm['metadata']['.vgpr_count']<=256
instructions=lambda arm:arm['ISA']['instructions']
for family in ['v_wmma_','s_barrier']:
    assert {k:v for k,v in instructions(control).items()if k.startswith(family)}=={k:v for k,v in instructions(candidate).items()if k.startswith(family)}
for pin in current['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
route=read(E/'r670-current-iq2-route-capture/analysis.json');assert route['passed']and route['wide_tiles']==7023
source_paths=[source,unit,probe,R/'tools/qualification/iq2-feature-header-reuse-probe.h',
    R/'tools/qualification/test-iq2-feature-header-reuse.c',R/'tools/qualification/iq2_feature_header_reuse/CMakeLists.txt',Path(__file__)]
record=dict(passed=True,GPU_used=False,CPU_only=True,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    prior_goal_turn='progress:aea16c2ba actual R670 current-model route capture/replay/retirement committed',
    native_preprocessing_exact=True,current_control_function_bytes_and_full_metadata_exact=True,
    native_normal_binaries_unchanged=True,normal_default_changed=False,source_sha256={str(x.relative_to(R)):sha(x)for x in source_paths},
    objects={role:dict(path=str((B/(role+'.o')).relative_to(R)),sha256=sha(B/(role+'.o')))for role in arms},
    selected_current=native,**arms,
    source_pricing=dict(K=2560,feature_rows=128,tensors=2,threads=256,stages=40,superblocks=10,
        source_scale_bytes_per_CTA=dict(control=40960,candidate=10240),code_bytes_per_CTA=163840,
        total_source_weight_bytes_per_CTA=dict(control=204800,candidate=174080),
        current_first2K_wide_descriptors=7023,CTAs_per_wide_descriptor=5,
        saved_scale_source_requests_bytes_first2K=7023*5*30720,
        source_requests_are_not_DRAM_transactions=True,no_new_weight_storage=True),
    historical_scale_reuse=dict(path='docs/Q2-IQ2-PREFILL-REUSE.md',sha256=sha(R/'docs/Q2-IQ2-PREFILL-REUSE.md'),
        model_regression_preserved=True,not_a_new_algorithm=True,
        distinction='Current128feature/eight-wave compact-prefetch owner retains rawF16headerbits;oldgeneric64feature owner cached widenedF32during fetch-side decode. Neither old timing nor its regression predicts this new instance.'),
    GPU_numerical_gate_pending=True,actual_graph_and_loaded_image_pending=True,complete_mixed_route_timing_pending=True,
    model_PP_TG_pending=True,performance_assessed=False,quality_assessed=False,MTP_optimization_paused=True,future_grant=False)
write(H/'build-result.json',record)
print(json.dumps(dict(passed=True,GPU_used=False,current_control_exact=True,
    resources={k:dict(packets=v['ISA']['instruction_packets'],VGPR=v['metadata']['.vgpr_count'],SGPR=v['metadata']['.sgpr_count'],LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'])for k,v in arms.items()})))
