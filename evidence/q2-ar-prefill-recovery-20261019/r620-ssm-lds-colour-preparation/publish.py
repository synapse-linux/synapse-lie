# SPDX-License-Identifier: MIT
"""Bind source/ISA/address proofs without claiming an unrun GPU comparison."""
import hashlib,json
from pathlib import Path
R=Path.cwd();H=Path(__file__).resolve().parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a=read(H/'ISA-audit.json');model=read(H/'bank-model.json');b=read(H/'build-result.json')
assert a['passed']and model['passed']and b['passed']and not a['GPU_used']
assert model['store_profiles']==96 and model['load_profiles']==640
paths=['tools/qualification/ssm-lds-colour-compose.py','tools/qualification/ssm-lds-colour-entry.inc','tools/qualification/ssm-lds-colour-layout.h','tools/qualification/ssm-lds-colour-probe.h','tools/qualification/ssm-lds-colour-probe.hip','tools/qualification/ssm_lds_colour/CMakeLists.txt','tools/qualification/test-ssm-lds-colour-compose.py','tools/qualification/test-ssm-lds-colour-entry.cpp','tools/qualification/test-ssm-lds-colour-layout.cpp','kernels/hip/qwen_flash/f16_projection_body.inc','kernels/hip/qwen_flash/f16_math.hpp','kernels/hip/qwen_flash/ssm_q8_buffer.hpp','include/lie/qwen_ssm_q8_address.h','src/models/qwen_f16_projection.c','tools/qualification/ssm-probe-graph.h']
r=dict(schema='synapse-lie.ssm-lds-colour-preparation.v1',passed=True,GPU_used=False,source_sha256={p:sha(R/p)for p in paths},selected='R584',MTP_paused=True,normal_default_changed=False,numerical_GPU_qualified=False,performance_assessed=False,actual_model_caller='Private borrowed-span entry only;normal model selection unchanged',private_entry='lie_qualify_ssm_lds_colour',canonical_composition=read(R/'build/q2-ssm-lds-colour-r620/ssm-lds-colour-body.composition.json'),CPU_CTests=5,CPU_per_mode=dict(valid_shapes_alignments=64,pre_enqueue_refusals=3200,sticky_failure_checks=128,raw_LDS_word_stores=73728,independent_consumer_checks=491520,wrong_layout_or_K_refusals=18),composition_negative_controls=12,native_functions_exact=25,native_metadata_exact=True,object=b['object'],image=a['image'],resources={role:{'used_VGPR':x['metadata']['.vgpr_count'],'reserved_VGPR':x['reserved_VGPR'],'LDS_bytes':x['metadata']['.group_segment_fixed_size'],'scratch_bytes':x['metadata']['.private_segment_fixed_size'],'instruction_packets':x['ISA']['instruction_packets'],'symbols':x['symbol'],'code_sha256':x['ISA']['code_sha256']}for role,x in a['resources'].items()},model_summary={k:v for k,v in model.items()if k!='profiles'},external_source_lookup=read(H/'source-lookup.json'),source_traffic=dict(original_Q8_weight_bytes=44564480,new_global_mirror_bytes=0,global_or_LDS_payload_change=False,extra_launches=0,original_Q8_F16_F32_and_K16_order_preserved=True,CTA_barrier_sites=2,static_WMMA_sites=64),evidence_root=str(H.relative_to(R)),new_GPU_scope_frozen=False,next='Link this immutable object into the original full-array/FP64/changed-graph/loaded-image qualifier and compare complete operator timing after fresh R619 predecessor/live gates. No hardware conflict or speed claim from the model.')
p=R/'docs/development/validation/qwen-ssm-lds-colour-preparation-2026-10-30.json';p.write_text(json.dumps(r,indent=2)+'\n')
prov=dict(schema='synapse-lie.numerical-port-provenance.v1',candidate='DenseF16SsmLdsColourKernel',numerical_source='Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e',first_party_license='MIT',external_bank_model='ROCm/hrx-system',external_model_licence='Apache-2.0 WITH LLVM-exception',external_model_executed=False,external_engine_dependency=False,original_weight_file_changed=False,new_precision_conversion=False,source_sha256=r['source_sha256'],qualification=str(p.relative_to(R)))
(R/'third_party/gufo/qwen-ssm-lds-colour-qualification.json').write_text(json.dumps(prov,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# SSM K32-dependent LDS layout: R620 preparation

One private numerical variant changes only the physical slot of the second
K32 block in the existing matrix LDS arena. It preserves original Q8 codes and
scales, established F16 reconstruction, ordered K16 WMMA/F32 accumulation,
convolution, history, tails, two CTA barriers and the complete 160-byte ABI.
No model weight conversion, global mirror, extra launch or runtime allocation.
R584 remains selected and MTP remains paused. No GPU run or speed result yet.

The canonical numerical body remains the sole source owner. Four reversible
build-only edits replace the corresponding producer and consumer addresses:

```text
native_slot = word XOR ((row >> 1) AND 3)
new_slot = native_slot XOR ((k32 AND 1) << 1)
```

Each row still contains four 16-byte vectors; only their permutation changes.
The original C17 borrowed-span/shape plan validates the actual private entry
`lie_qualify_ssm_lds_colour`. The eventual full-array qualifier is its intended
runtime caller; the model does not select it merely because it compiles.

## Why this is a distinct experiment

R619 qualifies the selected current-buffer loop observation: remaining-loop
medians154.654–155.536us per wave versus epilogue21.441–22.723us. Those intervals
include operand delivery and arithmetic; they neither isolate WMMA nor prove a
bank conflict. R616's wider tile, R615's global activation addressing, R492's
compact/register-scale layout and R574's ineffective scheduling fence are
retained counterevidence, not this LDS-only permutation.

[AMD's architecture guide](https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/patterns/examples/matrix-multiply-optimization.html)
distinguishes physical RDNA bank sets from per-wave access. Generic CDNA
examples alone do not qualify a gfx1151 service model. The pinned official
[ROCm model data](https://github.com/ROCm/hrx-system/blob/cc4cce8c3771ad2eca42c4c917f4cf11a82ccc94/loom/py/loom/target/arch/amdgpu/lds_bank_service.py)
provides gfx1151 wave32 b128 read/write phase masks and identical-read combining.
The pin is a Git tree identity; original files, SHA values and licence remain
retained as research evidence. No external source is executed, no compiler or
framework is installed, and no external engine becomes a dependency.

An independent coordinate enumerator calls the compiled first-party C17 layout
helper. Under that cited model, all96 store profiles need8to4 service rounds
per wave packet; all640 read profiles remain4to4. This is structural model
arithmetic, not measured cycles, actual conflicts or a speed prediction. The
old R191 hardware-counter failures remain relevant; no counter catalogue or
zero counter is used as evidence of a resource cause.

## Actual CPU/static checks

Five focused CTests pass, including normal and ASan/UBSan entry/layout tests.
Per mode:64 valid shape/alignment combinations,3200 refusals before enqueue,
128 sticky launch-failure checks,73728 raw-word stores,491520 independent
consumer comparisons and18 wrong-layout/K controls. Tail transport includes
zero,one,31,32,127and128 live token rows. Twelve missing/duplicate/precomposed
anchor changes are rejected by composition checks. These are integer
transport/ownership tests, not CPU model inference or GPU numeric proof.

| Full-function static property | Native | Private |
|---|---:|---:|
| Used VGPR |211|211|
| Descriptor-reserved VGPR |248|248|
| LDS bytes |49152|49152|
| Scratch/spills |0|0|
| Instruction packets |3868|3872|
| WMMA / CTA barrier sites |64 /2|64 /2|
| Kernarg / explicit parameters |160 /12|160 /12|

All25 original full ELF functions and metadata remain byte-exact in the new
26-function module. Original Q8 buffer loads, activation loads, matrix LDS
loads/stores and reconstruction instruction counts remain equal. No actual
occupancy or bandwidth conclusion follows from these static values.
Local GPU-masked build/test CPU peak77.500C remains below98C.

The next required gate is actual GPU full-array/FP64/tail/history qualification,
changed activation/coefficient graph replays, loaded-module binding and complete
operator timing using the retained protocol. Only an accepted component benefit
can justify original-model corpus-walk measurement. No model/default promotion,
frozen GPU admission or future grant follows from this preparation.

[Machine-readable source, ownership, ISA and model evidence](../../../../../development/validation/qwen-ssm-lds-colour-preparation-2026-10-30.json).
'''
(D/'SSM-LDS-COLOUR-PREPARATION-R620.md').write_text(report)
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=5,static_packets=[3868,3872],numerical_GPU_gates_open=True)))
