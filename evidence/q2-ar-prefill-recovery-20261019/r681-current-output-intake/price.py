# SPDX-License-Identifier: MIT
"""Price the current output stage from the retained original tensor table."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
catalog=E/'r1-current-profile/ar-weight-inventory.json'
assert sha(catalog)=='ce74537640dadb356db354957d180db43d745b9b756d7afcc2a90675a43277bb'
tensors=json.loads(catalog.read_text())['tensors']
a=json.loads((E/'r678-current-fixed-phase-intake/intake.json').read_text());assert a['passed']
rows=[r for r in a['kernels'] if r['arm']=='OFF' and r['phase']=='prefill' and r['family']=='dense Q8/F16 matrix projection']
assert len(rows)==5
plain=next(r for r in rows if 'DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false,' in r['name'])
assert plain['calls_per_unit']==36 and plain['geometry']==[dict(values=[256,1,1,4096,10,1,248,128,49152,0],calls=144)]
weights=[t for t in tensors if t['name'].endswith('.ssm_out.weight')]
assert len(weights)==36
for t in weights:
 assert t['shape']==[6144,2560] and t['type_code']==8 and t['format']=='Q8_0'
 assert t['logical_weight_bytes_per_matrix']==t['span_bytes_including_padding']==2560*6144//32*34
old=json.loads((E/'r595-dominant-fixed-path-intake/analysis.json').read_text())['priced_operator']
assert old['tensor_names']==[t['name'] for t in weights]
W=2560*6144//32*34;X=2048*6144*2;Y=2048*2560*4
assert W==16711680 and X==25165824 and Y==20971520
source_W=W*16;source_X=X*10
assert source_W*36==old['source_requested_weight_bytes_per_chunk']
assert source_X*36==old['source_requested_input_bytes_per_chunk']
assert Y*36==old['output_bytes_per_chunk']
bindings=['src/models/qwen_f16_projection.c','kernels/hip/qwen_flash/f16_projection.hip','kernels/hip/qwen_flash/f16_projection_body.inc']
sources={name:sha(R/name) for name in bindings}
assert '(m==2560&&k==6144)' in (R/bindings[0]).read_text()
result=dict(passed=True,CPU_only=True,GPU_used=False,new_model_requests=False,new_profile=False,
 source_plan_sha256=a['source_plan_sha256'],current_trace_intake_sha256=sha(E/'r678-current-fixed-phase-intake/intake.json'),
 original_tensor_catalog_sha256=sha(catalog),format='Q8_0 original codes/F16 scales;existing F16 reconstruction,F32 accumulation/output',
 priced_stage=plain,tensors=weights,unique_W_bytes_per_operator=W,unique_X_bytes_per_operator=X,output_bytes_per_operator=Y,
 source_requested_W_bytes_per_operator=source_W,source_requested_X_bytes_per_operator=source_X,
 source_requested_operand_bytes_per_operator=source_W+source_X,physical_DRAM_bytes=None,physical_bandwidth_ceiling=None,
 current_caller_sha256=sources,selected_shape=[2048,2560,6144],current_grid_CTAs=[16,10,1],threads=256,wave=32,
 hypothesis='Fixed shape constants and complete-tile guards/named B registers remove generic control;all tensor bytes/grid/K16updates/precision stay unchanged.',
 actual_new_GPU_numerics=False,performance_measured=False,normal_default_changed=False)
(H/'intake.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,ms_per_chunk=plain['ms_per_unit'],calls_per_chunk=36,source_requested_operand_bytes_per_operator=source_W+source_X)))
