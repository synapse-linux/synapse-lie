# SPDX-License-Identifier: MIT
"""Link exact R671 numerical objects into the existing mixed-route fixture."""
import ast,hashlib,importlib.util,json,os,re,subprocess,sys
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;B=R/'build/iq2-header-reuse-qualifier-r672'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert os.environ.get('ASAN_OPTIONS')=='detect_leaks=1'
prior=read(E/'r671-iq2-feature-header-reuse/build-result.json');assert prior['passed']and not prior['GPU_used']
for n in ['kernels/hip/qwen_flash/iq2_paired_owner.inc','kernels/hip/qwen_flash/iq2_feature_wide.hip',
    'tools/qualification/iq2-feature-header-reuse-probe.hip','tools/qualification/iq2-feature-header-reuse-probe.h']:
    assert sha(R/n)==prior['source_sha256'][n],n
current=read(E/'r669-current-fixed-path-route-intake/build-receipt.json')
for pin in current['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
archive=R/'build/ssm-grid4-normal-r654/libgufo_qwen38_flash_next.a';archive_sha=sha(archive)
B.mkdir(exist_ok=False);(B/'tmp').mkdir();os.environ['TMPDIR']=str(B/'tmp')
objects={}
for role,member in [('ROUTED','routed.hip.o'),('WIDE','iq2_feature_wide.hip.o')]:
    path=B/member
    with path.open('xb')as f:subprocess.run(['ar','p',str(archive),member],stdout=f,check=True)
    objects[role]=path
objects['CANDIDATE']=R/prior['objects']['candidate']['path']
assert sha(objects['CANDIDATE'])==prior['objects']['candidate']['sha256']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import codeobject_spans
from amdgpu_function_isa import function_extent
def images(path):
    with path.open('rb')as f:data=ELFFile(f).get_section_by_name('.hip_fatbin').data()
    return [data[at:at+n]for at,n in codeobject_spans(data)]
selected={sha(x):x for x in(E/'r667-q8-paired-transport-preparation/selected-normal-images').glob('*.hsaco')}
symbols={};expected={}
for role,key,needle in [('ROUTED','parent','RoutedIq2FixedBoundsKernel'),('WIDE','carry','RoutedIq2FeatureWideKernel'),('CANDIDATE','candidate','RoutedIq2FeatureHeaderReuseKernel')]:
    found=[]
    for i,data in enumerate(images(objects[role])):
        image=B/(role.lower()+'-%02d.hsaco'%i);image.write_bytes(data)
        with image.open('rb')as f:
            names=[x.name for x in ELFFile(f).get_section_by_name('.symtab').iter_symbols()if x['st_info']['type']=='STT_FUNC'and x['st_size']and needle in x.name]
        if role=='ROUTED':names=[n for n in names if 'Li64E'in n or 'Li64ELi2E'in n]
        for name in names:found.append((name,image))
    assert len(found)==1,(role,[n for n,_ in found])
    name,image=found[0];symbols[dict(ROUTED='NATIVE64',WIDE='CONTROL',CANDIDATE='CANDIDATE')[role]]=name
    if role!='CANDIDATE':assert sha(image)in selected,(role,sha(image))
    else:assert image.read_bytes()==(R/prior['candidate']['image']['path']).read_bytes()
    expected[key]=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size,symbol=name)
    (H/('expected-'+key+'.hsaco')).write_bytes(image.read_bytes())
# Reuse the historical header only after exact current count/state/map equality.
route_source=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-REAL-ROUTE-ENVELOPE.json'
routes=read(route_source)['routes']
raw=[json.loads(s.split(' ',1)[1])for s in(E/'r670-current-iq2-route-capture/lie-current-iq2-route-capture-20261031-r670/0-route-capture.log').read_text().splitlines()if s.startswith('LIE_QWEN_ROUTE_CAPTURE ')]
assert len(routes)==len(raw)==48 and all(a['counts']==b['counts']and a['state']==b['state']and a['map']==b['map']for a,b in zip(routes,raw))
header=R/'build/q2-iq2-feature-wide-qualifier-r388b/iq2-real-route-data.h'
assert 'lie_real_route_data_sha256[]="'+sha(route_source)+'"'in header.read_text()
text=header.read_text().split('static const uint32_t lie_real_counts[48][512]={',1)[1].split('};',1)[0]
counts=[int(x)for x in re.findall(r'\d+',text)];assert counts==[x for record in raw for x in record['counts']]
write(H/'route-binding.json',dict(passed=True,GPU_used=False,actual_current_counts_state_maps_exact=True,
    events=48,header_sha256=sha(header),data_sha256=sha(route_source),current_capture_plan_sha256=read(E/'r670-current-iq2-route-capture/analysis.json')['plan_sha256']))
# All previously supported preprocessor modes retain the original fixture body.
for name in ['iq2-real-route-gpu.hpp','iq2-feature-wide-real-graph.hpp']:
    for mode in ['LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER','LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER','LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER']:
        outputs=[]
        for file in [H/('parent-'+name),R/'tools/qualification'/name]:
            text=re.sub(r'^\s*#include[^\n]*','',file.read_text(),flags=re.M)
            pp=subprocess.check_output(['cc','-E','-P','-x','c','-DLIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1','-DLIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128','-D'+mode+'=1','-'],input=text,text=True)
            outputs.append(re.sub(r'\s+','',pp))
        assert outputs[0]==outputs[1],(name,mode)
old=ast.parse((H/'parent-review-iq2-feature-wide.py').read_text());new=ast.parse((R/'tools/qualification/review-iq2-feature-wide.py').read_text())
functions=lambda tree:{x.name:ast.dump(x)for x in tree.body if isinstance(x,ast.FunctionDef)}
before,after=functions(old),functions(new);assert before.keys()==after.keys()and {k for k in before if before[k]!=after[k]}=={'comparison_protocol'}
write(H/'legacy-source-contract.json',dict(passed=True,old_fixture_preprocessing_exact=True,unchanged_numerical_oracles=True,reader_only_adds_new_variant=True,GPU_used=False))
commands=[]
def run(label,argv,expected_exit=0):
    with(H/(label+'.log')).open('xb')as out:code=subprocess.run(list(map(str,argv)),cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=240).returncode
    commands.append(dict(label=label,argv=list(map(str,argv)),actual_exit_code=code,expected_exit_code=expected_exit));write(H/'commands.json',commands)
    assert code==expected_exit,(label,code)
    print(json.dumps(dict(completed=label,actual_exit_code=code)),flush=True)
args=['cmake','-G','Ninja','-S',str(R/'tools/qualification/iq2_feature_header_reuse'),'-B',str(B/'fixture-build'),
    '-DCMAKE_BUILD_TYPE=Release','-DPython3_EXECUTABLE=/usr/bin/python3','-DLIE_IQ2_HEADER_REUSE_GPU_QUALIFIER=ON',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++','-DLIE_REAL_ROUTE_HEADER='+str(header)]
for role,path in objects.items():args+=['-DLIE_IQ2_'+role+'_OBJECT='+str(path),'-DLIE_IQ2_'+role+'_OBJECT_SHA256='+sha(path)]
for role,name in symbols.items():args+=['-DLIE_IQ2_'+role+'_SYMBOL='+name]
run('configure',args);run('build',['cmake','--build',str(B/'fixture-build'),'-j','1'])
run('CPU-CTest',['ctest','--test-dir',str(B/'fixture-build'),'--output-on-failure','-j','1'])
fixture=B/'fixture-build/lie-iq2-header-reuse-qualify';run('masked-build-info',[fixture,'--build-info'])
actual=images(fixture);assert len(actual)==3
for role,pin in expected.items():assert (R/pin['path']).read_bytes()in actual,role
assert len({pin['sha256']for pin in expected.values()})==3
for path in objects.values():assert path.is_file()
assert sha(objects['CANDIDATE'])==prior['objects']['candidate']['sha256']and sha(archive)==archive_sha
for pin in current['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
info=read(H/'masked-build-info.log');assert info['operator']=='iq2-feature-header-reuse-real'and info['native_features']==info['candidate_features']==128
sources=[R/'tools/qualification'/n for n in ['iq2-feature-header-reuse-gpu.cpp','review-iq2-feature-header-reuse.py',
    'test-iq2-feature-header-reuse-review.py','iq2-real-route-gpu.hpp','iq2-feature-wide-real-graph.hpp',
    'review-iq2-feature-wide.py','iq2-same-feature-qualifier.cmake','iq2-feature-same-shape-graph.h',
    'iq2_feature_header_reuse/CMakeLists.txt']]
record=dict(passed=True,GPU_used=False,CPU_only=True,numerical_objects_recompiled=False,normal_default_changed=False,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    previous_goal_turn='progress:026699366 current-parent header reuse source/CPU/ISA preparation committed',
    fixture=dict(path=str(fixture.relative_to(R)),sha256=sha(fixture),bytes=fixture.stat().st_size,build_info=info),
    numerical_objects={role:dict(path=str(path.relative_to(R)),sha256=sha(path))for role,path in objects.items()},
    numerical_symbols=symbols,expected_images=expected,complete_linked_images_exact=True,
    real_route_header=dict(path=str(header.relative_to(R)),sha256=sha(header)),real_route_source=dict(path=str(route_source.relative_to(R)),sha256=sha(route_source)),
    actual_current_routes_rebound=True,legacy_fixture_and_oracles_preserved=True,nine_CTests_passed=True,
    source_sha256={str(x.relative_to(R)):sha(x)for x in [*sources,Path(__file__)]},
    actual_GPU_arrays_graphs_images_and_timing_pending=True,model_PP_TG_pending=True,performance_assessed=False,quality_assessed=False,
    MTP_optimization_paused=True,future_grant=False)
write(H/'build-result.json',record);print(json.dumps(dict(passed=True,GPU_used=False,fixture=record['fixture'],numerical_recompiled=False)))
