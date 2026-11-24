# SPDX-License-Identifier: MIT
"""Bind complete linked images/functions/ABI to exact R582 objects, on CPU only."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
build=read(H/'build-result.json');assert build['passed'] and not build['sanitizer_execution_pending']
assert read(H/'resume-thermal/result.json')['exit_code']==0
old=read(H.parent/'r520-indexer-reuse8-normal256k/routed-static-isa.json')
native=next(x for x in old['reached_functions']if 'RoutedIq2FixedBoundsKernel<'in x['demangled'])
prepared=read(H.parent/'r582-iq2-weight-address-preparation/ISA-result.json')['roles']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects,extract_codeobjects
from amdgpu_function_isa import function_extent
spec=importlib.util.spec_from_file_location('address_isa_reader','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
result={}
for mode in ['global32','buffer32']:
    path=R/build['fixtures'][mode]['path'];assert sha(path)==build['fixtures'][mode]['sha256']
    targets={'parent':native,'carry':prepared['control'],'candidate':prepared[mode]}
    roles={role:dict(path=str(R/ref.get('module_path',ref.get('image'))),symbol=ref.get('symbol',ref.get('ISA',{}).get('symbol')),
        function_sha256=ref['ISA']['code_sha256'])for role,ref in targets.items()}
    linked=verify_expected_codeobjects(path,H/(mode+'-linked-images'),roles)
    for role,ref in targets.items():
        files=linked[role]['embedded_image_paths'];assert len(files)==1
        image=Path(files[0]);symbol=roles[role]['symbol']
        metadata={x['.name']:x for x in reader.metadata([image])};assert metadata[symbol]==ref['metadata']
        linked[role]['metadata']=metadata[symbol]
        saved=H/('expected-'+mode+'-'+role+'.hsaco');saved.write_bytes(image.read_bytes())
        linked[role]['expected_image']=str(saved.relative_to(R))
    assert len({x['expected_image_sha256']for x in linked.values()})==3
    info=read(H/('masked-build-info-'+mode+'.log'))
    assert info==dict(synthetic=True,model_inference=False,real_route_records=48,
        operator='iq2-feature-weight-'+mode+'-real',target='gfx1151',candidate_tile_rows=128,
        candidate_features=128,native_features=128,native_tail_features=64,threads=256,weight_banks=48,
        performance_assessed=False)
    result[mode]=dict(fixture=build['fixtures'][mode],roles=linked,masked_preflight=info,
        exact_function_bytes_full_metadata_and_complete_modules=True)
raw=R/build['fixtures']['raw']['path'];assert sha(raw)==build['fixtures']['raw']['sha256']
images=extract_codeobjects(raw,H/'raw-linked-images')
assert len(images)==1
image=images[0];metadata=reader.metadata([image]);assert len(metadata)==3
raw_functions={}
for m in metadata:
    name=m['.name'];assert 'LieIq2WeightRawTransport'in name
    assert m['.wavefront_size']==32 and m['.max_flat_workgroup_size']==256
    explicit=[a for a in m['.args']if not a['.value_kind'].startswith('hidden_')]
    assert [(a['.offset'],a['.size'])for a in explicit]==[(0,8),(8,8),(16,4)]
    _,size,code=function_extent(image,name)
    raw_functions[name]=dict(function_sha256=hashlib.sha256(code).hexdigest(),function_bytes=size,metadata=m)
assert {next(i for i in range(3)if 'ILi'+str(i)+'EE' in name)for name in raw_functions}=={0,1,2}
object_path=R/'build/q2-iq2-weight-address-qualifier-r583/fixture-build/CMakeFiles/iq2_weight_raw.dir/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/tools/qualification/iq2-weight-raw-probe.hip.o'
matches=list((raw.parent/'CMakeFiles/iq2_weight_raw.dir').rglob('*.o'));assert len(matches)==1
original=extract_codeobjects(matches[0],H/'raw-object-images');assert len(original)==1 and original[0].read_bytes()==image.read_bytes()
for role in ['parent','candidate']:(H/('expected-raw-'+role+'.hsaco')).write_bytes(image.read_bytes())
raw_info=read(H/'masked-build-info-raw.log')
assert raw_info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='iq2-weight-byte-transport',
    experts=11,source_bytes=4646400,tuple_bytes=5632000,alignment_phases=8,arms=3,performance_assessed=False)
result['raw']=dict(fixture=build['fixtures']['raw'],image_sha256=sha(image),image_bytes=image.stat().st_size,
    image=str(image.relative_to(R)),functions=raw_functions,masked_preflight=raw_info,
    complete_object_and_linked_image_exact=True)
for mode,pin in build['fixtures'].items():assert sha(R/pin['path'])==pin['sha256']
out=dict(passed=True,CPU_only=True,GPU_used=False,model_inference=False,performance_assessed=False,
    normal_default_changed=False,numerical_objects_recompiled=False,clients=result,
    actual_runtime_launch_or_image_capture=False,source_sha256=sha(Path(__file__)),future_grant=False)
(H/'linked-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,clients=3,complete_numerical_image_roles=6,raw_functions=3)),flush=True)
