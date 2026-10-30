# SPDX-License-Identifier: MIT
"""Retain actual private builds/CPU gates, never GPU numerical or speed claims."""
import hashlib
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-code-address-r630'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
audit_path=H/'complete-ISA-final/audit.json'
audit=read(audit_path)
assert audit['passed'] and not audit['GPU_used'] and audit['selected_functions_exact']==42
commands={}
for name in ('configure','build','tests','junit-tests','encoded-oracle-build',
             'encoded-oracle-tests','ISA','final-ISA','compiler-guard','final-binary-proof'):
    path=H/(name+'-CPU-thermal')/'result.json';v=read(path)
    assert v['exit_code']==v['child_exit_code']==0 and v['reason']is None
    commands[name]=dict(path=str(path.relative_to(R)),sha256=sha(path),actual_exit_code=0,
        elapsed_s=v['elapsed_s'],peak_c=v['peak_c'])
suite=ET.parse(H/'CPU-CTest.xml').getroot()
assert suite.tag=='testsuite' and suite.attrib['tests']=='6'
assert all(suite.attrib[k]=='0' for k in ('failures','disabled','skipped'))
expected_names={'q2-code-'+kind+'-'+mode for kind in ('address','binding1','binding2')
    for mode in ('normal','sanitized')}
assert {x.attrib['name']for x in suite.findall('testcase')}==expected_names
assert all(x.attrib['status']=='run' and x.find('failure')is None and x.find('skipped')is None
    for x in suite.findall('testcase'))
guards=read(H/'compiler-guards/result.json')
assert guards['passed'] and len(guards['expected_compiler_refusals'])==4
binaries={}
for role in ('global32','buffer128'):
    path=B/('lie-q2-code-'+role+'-qualify')
    r=subprocess.run([str(path),'--build-info'],capture_output=True,text=True,timeout=30)
    (H/(role+'-masked-build-info.stdout.json')).write_text(r.stdout)
    (H/(role+'-masked-build-info.stderr.log')).write_text(r.stderr)
    (H/(role+'-masked-build-info.exit.json')).write_text(json.dumps(dict(actual_exit_code=r.returncode,argv=[str(path),'--build-info']))+'\n')
    assert r.returncode==0 and not r.stderr
    info=json.loads(r.stdout)
    assert info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='q2-code-'+role,
        timing_conditioning_calls=2,timing_repeats=8,performance_assessed=False)
    binaries[role]=dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size,masked_build_info=info)
prior=read(R/'evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for role,pin in prior['binaries'].items():assert sha(R/pin['path'])==pin['sha256'],role
source_files=list(audit['source_sha256'])+[
    'tools/qualification/q2-code-address-audit.py','tools/qualification/q2-code-address-binary-proof.py',
    'tools/qualification/test-q2-code-address-guards.py',
    'third_party/gufo/qwen-q2-code-address.json']
source_pins={s:sha(R/s)for s in source_files}
binding_path=H/'final-binary-proof/binary-embedding-proof.json';binding=read(binding_path)
assert binding['passed'] and not binding['GPU_used'] and binding['binaries']=={
    role:{k:binaries[role][k]for k in ('path','sha256','bytes')} for role in binaries}
assert binding['source_audit_sha256']==sha(audit_path)
record=dict(schema='lie.qwen.q2-code-address-preparation.v1',passed=True,GPU_used=False,
    numerical_GPU_qualified=False,actual_launch_verified=False,operator_performance_measured=False,
    model_performance_measured=False,quality_assessed=False,model_inference=False,
    original_width_widening_hypothesis_contradicted=True,
    native_code_loads_already_b128=True,new_hypothesis='Original-byte global32 versus buffer128 address/transport classes, with matched relative-offset control; no width/byte reduction.',
    source_sha256=source_pins,commands=commands,CPU_CTests_passed=6,actual_CTest_executions=3,
    CTest_XML_sha256=sha(H/'CPU-CTest.xml'),expected_compiler_refusals=4,
    initial_publication_reader_exit1_preserved=True,initial_publication_failure_sha256=sha(H/'initial-publication-failure.json'),
    publication_source_sha256=sha(Path(__file__)),
    all_102400_code_packets_and_every_byte_CPU_checked=True,
    actual_private_entry_CPU_binding_tested=True,refusals_per_private_entry=20,
    actual_selected_enqueue_error_propagation_CPU_checked=True,normal_functions_exact=42,
    ISA_audit=str(audit_path.relative_to(R)),ISA_audit_sha256=sha(audit_path),
    binary_image_proof=str(binding_path.relative_to(R)),binary_image_proof_sha256=sha(binding_path),
    complete_actual_binary_images_CPU_verified=True,
    resources=audit['resources'],byte_budget=audit['byte_budget'],binaries=binaries,
    original_ordered_numerical_body_shared=True,new_weight_layout=False,new_model_mirror=False,
    new_quantization=False,new_coefficient_narrowing=False,normal_default_changed=False,
    selected_build='build/q2-ssm-lds-layout-normal-r627',selected_binaries_rehashed_unchanged=True,
    normal_model_selector=False,borrowed_graph_lifetimes_unchanged=True,MTP_paused=True,
    remaining=['Complete adapted frozen CPU array/module/argument/timing reader and negative controls.',
        'Freeze one bounded component window with fresh live guards against R628 strong/release.',
        'Actual complete GPU arrays/FP64/changed graphs, complete loaded-image proof and balanced timings for both modes.',
        'Independent full saved-array CPU replay and owned strong/release/external closure.',
        'Only a qualified useful instance may proceed to shared-core model integration and matched PP2048/TG128 corpus walks.'],
    future_grant=False)
target=R/'docs/development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json'
target.write_text(json.dumps(record,indent=2)+'\n')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R630: original Q2 code transport, CPU/static preparation

**Two private numerical instances are built; no GPU qualification or timing has run.**
Normal R627 remains selected; the latest real normal-model result is R628.
The input is R629's reached Q2-down cost, 149.387660 ms per 2048-token chunk.
This preparation adds no normal model selector or user-facing option.

## The first hypothesis was contradicted

The native compiler already emits 128-bit global loads for the original code
packets. The 64 static `global_load_b32` instructions do not establish scalar
code transport. The buffer instance replaces four static global b128 sites
with four buffer b128 sites; it retains the other four global b128 sites and
all 64 global b32 sites. It does not widen the native code reads or remove
weight bytes. No speedup is predicted from that disproved width hypothesis.

The remaining testable axis is the memory/address transport class. A global32
instance uses the exact same bounded 32-bit relative offsets as the buffer128
instance, preserving the original 64-bit expert base. This control separates
address specialization from the buffer primitive. Both retain original codes,
headers/scales, F32 affine/palette evaluation, F16 rounding, K16 WMMA order,
activation staging, barriers, scatter and inverse scaling.

## Actual compiled resources

| Instance | Used VGPR | Metadata SGPR | Static LDS bytes | Scratch | Instruction packets | Global b32 | Global b128 | Buffer b128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for role,v in audit['resources'].items():
    md=v['metadata'];counts=v['ISA']['instructions']
    report+=f"| {role} | {md['.vgpr_count']} | {md['.sgpr_count']} | {md['.group_segment_fixed_size']} | {md['.private_segment_fixed_size']} | {v['ISA']['instruction_packets']} | {counts.get('global_load_b32',0)} | {counts.get('global_load_b128',0)} | {counts.get('buffer_load_b128',0)} |\n"
report+='''
Both candidates retain 12 user arguments/96 bytes, 256 threads/eight wave32,
BM128/BN48/BK2, eight static barrier sites and twelve static WMMA instructions.
All complete native functions and full metadata (42) match the selected normal
archive. Full ELF extents include both return blocks; no first-return truncation.
These are static fields, not executed instruction counts, occupancy or timing.

## Byte budget and source shape

Original Q2_K down is M2560/logical K640/physical K768. Physical row storage
is 252 bytes and one expert resource spans 645,120 bytes. The K640 sweep
requests 640 code bytes plus 120 metadata bytes per row, touching 212 distinct
original bytes; repeated requests can hit cache. Both candidates request the
same bytes. R628's selected profile has 192 Q2 dispatches across four actual
2048-token chunks and 2,322,900 workgroups. The resulting source-request count
is 56,492,928,000 weight bytes per chunk, **not measured DRAM traffic**. No
bandwidth ceiling, hardware transaction count or bandwidth-bound verdict follows.

## Tests actually executed

- Six CTests pass: an independently encoded Q2 row/block/bitplane fixture
  checks all 102,400 code packets/every byte; exact actual
  private entry bindings for both modes, and their ASan/UBSan counterparts.
- Each entry checks all 12 borrowed arguments, geometry and stream, accepts
  valid four-byte alignment, refuses 20 invalid calls before launch, and
  propagates an enqueue failure without a second native enqueue.
- Four actual compiler refusals pass: missing private capability, invalid mode,
  wrong GPU target, and combined transport/numerical axes. Actual nonzero exits
  and their required diagnostics are retained.
- Both standalone HIP numerical objects and complete operator clients build.
  Their two GPU-masked `--build-info` commands exit 0. No model is loaded.
- Complete selected/native instruction and metadata equality, unique private
  function selection, actual binary embedded-image identity and composed-fixture
  identity pass. The fixture reuses the
  existing complete encoded-Q2 array/FP64/changed-graph/timing implementation;
  these compile-time checks are not actual GPU proof.

CPU peaks remain below the local 98 C guard. No `.157` access, stage, job,
lease, waiter or reservation is created. The original model file is not read,
hashed or repacked. Selected bench/server/captured binaries rehash unchanged.
The first publication reader exits 1 because it expects an older CTest text
summary. The correction consumes actual JUnit XML; the later independent
encoded-data oracle also passes the six tests. All three test executions,
the initial source, log and exit stay retained;
this is a report-reader failure, not a hidden GPU or numerical failure.

## Remaining acceptance work

1. Adapt the frozen reader to both exact symbols/images/labels; verify its
   argument, full-array, FP64, module, graph and timing refusal controls.
2. Freeze one bounded complete-operator window against the latest R628
   strong/release and fresh live device/registry/model-stat/resource gates.
3. Compare both address modes with the native operator using every encoded
   array, changed graph and balanced timing pair; retain all failures/samples.
4. Replay all saved arrays independently on CPU and verify owned strong
   closure, release and external scans. No old result is reused as a launch.
5. Only a numerically qualified useful instance proceeds to the shared normal
   caller and matched PP2048/chunk2048/TG128 corpus walk. No normal promotion
   or decode/MTP/Terminal Bench gain is claimed now.

[CPU/static receipt and exact binaries](../../../../../development/validation/qwen-q2-code-address-preparation-r630-2026-10-30.json).
[Source costs and earlier actual negative tests](SELECTED-PREFILL-KERNEL-COSTS-R629.md).
[Latest actual GPU test](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md).
'''
(D/'Q2-CODE-ADDRESS-PREPARATION-R630.md').write_text(report)
state_path=H.parent/'CURRENT.json';state=read(state_path)
assert state['selected_build']==record['selected_build'] and state['active_gpu_window']is None
assert state['active_runtime']is None and not state['owned_gpu_work_remaining']
assert state['latest_release']['label']=='lie-ssm-lds-layout-normal8k-20261030-r628'
state['r630']=dict(status='CPU_STATIC_PREPARED_GPU_UNQUALIFIED',GPU_used=False,
    receipt=str(target.relative_to(R)),receipt_sha256=sha(target),normal_default_changed=False)
state['next_CPU_action']='Finish the exact Q2 global32/buffer128 complete-operator reader and bounded component qualification; retain native R627 selection and the corrected already-b128 finding. No MTP.'
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=6,compiler_refusals=4,
    native_functions_exact=42,masked_preflights=2,performance_measured=False)))
