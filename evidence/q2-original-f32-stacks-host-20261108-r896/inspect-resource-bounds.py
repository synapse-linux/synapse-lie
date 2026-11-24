# SPDX-License-Identifier: MIT
"""Bind original-F32 stack allocation arithmetic to saved sources/parent traces.

This reads retained metadata, sources and traces only. It neither reads a model
payload nor builds, launches or qualifies the private control on the GPU.
"""
import collections
import csv
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent
R=H.parents[1]
E=R/'evidence/q2-ar-prefill-recovery-20261019'
B=E/'r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
V=E/'r887-q8-normal-delivery-model-gates'
P=V/'lie-q8-normal-delivery-model-gates-20261108-r887'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
inputs={}
def bind(path,pin=None):
    assert path.is_file()and not path.is_symlink()
    digest=sha(path)
    if pin is not None:assert digest==pin,str(path)
    inputs[str(path.relative_to(R))]=digest
    return digest

strong_pin='25907168bb2ebb31abbe691db5aa77ee4965b9102cbf30d144b39ec525c6a536'
bind(B/'strong-closure.json',strong_pin)
strong=read(B/'strong-closure.json')
names=(
 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp',
 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp',
 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp',
 'vendor-selected/src/models/qwen38_flash_next/weights.cpp',
 'src/models/qwen_gguf_catalog.c','src/models/qwen_gguf_config.c',
 'src/models/qwen_dense.c','src/models/qwen_hc.c',
 'kernels/hip/qwen_flash/hc_down_fixed_surface.hip')
sources={}
for name in names:
    path=B/'workspace'/name
    bind(path,strong['artifact_hashes']['workspace/'+name])
    sources[name]=path.read_text()
loader=sources[names[0]];executor=sources[names[2]]
catalog=sources['src/models/qwen_gguf_catalog.c']
config=sources['src/models/qwen_gguf_config.c']
assert 'constexpr std::size_t kTailMargin = 4096;'in loader
assert 'DeviceMixer d{Copy(m.norm), Copy(m.down), Copy(m.up), Copy(m.inject)};'in loader
assert 'max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);'in loader
assert 's.x_half = Alloc<std::uint16_t>(a, T * model.max_half_cols(), error_msg);'in executor
assert 'w->layers[0] = layer(&b, c, c->num_layers, false, false, true);'in catalog
assert 'draft->hidden_size == trunk->hidden_size'in config
assert 'draft->num_experts == trunk->num_experts'in config
assert 'f32_types[] = {LIE_GGUF_F32}'in catalog
assert 'B(router, "ffn_gate_inp.weight", hidden, c->num_experts, 1, f32_types);'in catalog
assert 'B(shexp_gate_inp, "ffn_gate_inp_shexp.weight", hidden, 1, 1, f32_types);'in catalog
assert 'r->down.storage_type==LIE_GGUF_F16'in sources['src/models/qwen_hc.c']
assert 'b->m!=320||b->k!=10240'in sources['src/models/qwen_hc.c']
assert 'constexpr int M=320,K=10240,T=2048,ldw=10240,ldx=10240;'in sources[names[-1]]

precision_path=R/'docs/development/validation/qwen-original-stack-precision-2026-10-21.json'
bind(precision_path)
precision=read(precision_path)
tensor_plan_path=E/'r188-original-precision-range/plan.json'
bind(tensor_plan_path,precision['plan_sha256'])
tensor_plan=read(tensor_plan_path)
assert tensor_plan['catalog_sha256']==precision['catalog_sha256']
assert len(tensor_plan['tensors'])==168
base_elements=0;roles=collections.Counter();layers={};hidden=set();router_rows=set()
for tensor in tensor_plan['tensors']:
    match=re.fullmatch(r'blk\.([0-9]+)\.(ssm_alpha|ssm_beta|ffn_gate_inp|ffn_gate_inp_shexp)\.weight',tensor['name'])
    assert match
    layer,role=int(match[1]),match[2]
    if len(tensor['shape'])==1:
        assert role=='ffn_gate_inp_shexp'
        cols,rows=tensor['shape'][0],1
    else:
        assert len(tensor['shape'])==2
        cols,rows=tensor['shape']
    assert type(cols)is type(rows)is int and cols>0 and rows>0
    assert tensor['bytes']==cols*rows*4
    assert role not in layers.setdefault(layer,set())
    layers[layer].add(role);roles[role]+=1;hidden.add(cols)
    if role=='ffn_gate_inp':router_rows.add(rows)
    if role=='ffn_gate_inp_shexp':assert rows==1
    base_elements+=cols*rows
assert set(layers)==set(range(48))and hidden=={2560}and router_rows=={512}
assert roles=={'ssm_alpha':36,'ssm_beta':36,'ffn_gate_inp':48,'ffn_gate_inp_shexp':48}
assert base_elements==precision['totals']['elements']==71884800
assert tensor_plan['payload_bytes']==base_elements*4

bind(V/'verification.json');verification=read(V/'verification.json')
assert verification['passed']and verification['external_passed']
bind(P/'strong-closure.json',verification['strong_sha256'])
profile_strong=read(P/'strong-closure.json')
bind(P/'plan.json',profile_strong['artifact_hashes']['plan.json'])
profile_plan=read(P/'plan.json')
assert profile_plan['predecessor']['strong_sha256']==strong_pin
for key,old in {'device':'st_dev','inode':'st_ino','bytes':'st_size','mtime_ns':'st_mtime_ns','ctime_ns':'st_ctime_ns'}.items():
    assert profile_plan['model_assets']['qwen']['stat'][key]==precision['model_identity'][old]
bind(P/'independent-review.json',profile_strong['artifact_hashes']['independent-review.json'])
review=read(P/'independent-review.json')
assert review['passed']and review['actual_MTP_positive_drafts_verified']and review['normal_artifact_loaded_bytes_verified']
trace_counts={}
for pattern in ('0-profile-normal-ar-8192-profile/*/*kernel_trace.csv',
                '1-profile-normal-mtp-8192-profile/*/*kernel_trace.csv'):
    paths=list(P.glob(pattern));assert len(paths)==1
    path=paths[0];bind(path,profile_strong['artifact_hashes'][str(path.relative_to(P))])
    counts=collections.Counter()
    with path.open(newline='')as stream:
        reader=csv.DictReader(stream)
        assert 'Kernel_Name'in reader.fieldnames and 'Dispatch_Id'in reader.fieldnames
        for row in reader:
            if 'HcDown'in row['Kernel_Name']:counts[row['Kernel_Name']]+=1
    trace_counts[str(path.relative_to(P))]=dict(counts)
    if pattern.startswith('0-'):
        assert sum(n for name,n in counts.items()if 'HcDownFixedSurfaceKernel'in name)==384
    assert counts
# The staged reference census is deliberately not used as a new R887 trace.

tool=R/'tools/qualification/qwen_original_f32_stacks.py';bind(tool)
spec=importlib.util.spec_from_file_location('original_f32_storage_control',tool)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
private=H/'controls/private-device-model.cpp';bind(private,read(H/'host-delivery.json')['artifact_hashes']['controls/private-device-model.cpp'])
assert module.prepare((B/'workspace'/names[0]).read_bytes())==private.read_bytes()

hidden_size=next(iter(hidden));experts=next(iter(router_rows));tail=4096
mtp_elements=hidden_size*(experts+1)
all_elements=base_elements+mtp_elements
stack_count=roles['ffn_gate_inp']+roles['ssm_alpha']+1
assert stack_count==85 and all_elements==73198080
steady_delta=all_elements*2
parent_pending=all_elements*6+stack_count*tail*2
private_pending=all_elements*4+stack_count*tail
assert steady_delta==146396160
assert parent_pending-private_pending==steady_delta+stack_count*tail
out=dict(schema='lie.original-F32-stack-source-resource-audit.v1',observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
 passed=True,source_and_retained_trace_only=True,input_sha256=inputs,
 trunk_tensors=168,trunk_F32_elements=base_elements,trunk_stacks=84,
 predictor_source_derived_tensors=2,predictor_source_derived_F32_elements=mtp_elements,predictor_has_SSM_stack=False,
 total_source_derived_tensors=170,total_stacks=stack_count,total_F32_elements=all_elements,
 requested_stack_allocation_bytes=dict(parent_steady=all_elements*2+stack_count*tail,private_steady=all_elements*4+stack_count*tail,
  steady_increase=steady_delta,steady_increase_MiB=steady_delta/1024**2,parent_before_conversion=parent_pending,
  private_before_conversion=private_pending,before_conversion_reduction=parent_pending-private_pending),
 half_staging=dict(removed_stack_columns_upper_bound=hidden_size,unchanged_copy_columns_lower_bound=10240,
  source_derived_maximum_unchanged=True,exact_max_half_cols_runtime_value_observed=False,
  allocation_formula='sizeof(uint16_t) * T * max_half_cols',Q8_half_capacity_predicates_unchanged=True),
 actual_parent_profile_HC_calls=trace_counts,predictor_payload_values_reaudited=False,
 private_GPU_build_or_launch_verified=False,private_total_device_peak_measured=False,
 BLAS_workspace_allocator_rounding_and_residency_measured=False,private_AR_MTP_graph_numeric_and_quality_verified=False,
 active_controllers_or_default_modified=False,new_model_payload_read=False,new_model_or_GPU_run=False,future_grant=False)
target=H/'resource-bounds-audit.json'
with target.open('x')as stream:json.dump(out,stream,indent=2);stream.write('\n')
print(json.dumps(dict(passed=True,record=str(target.relative_to(R)),source_inputs=len(inputs),steady_increase_bytes=steady_delta,
 steady_increase_MiB=steady_delta/1024**2,requested_before_conversion_reduction_bytes=parent_pending-private_pending,
 max_half_cols_source_derived_unchanged=True,private_GPU_qualified=False)))
