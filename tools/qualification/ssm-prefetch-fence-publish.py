# SPDX-License-Identifier: MIT
"""Audit the effective scheduling change, retaining all compiled controls."""
import base64
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

R = Path(__file__).resolve().parents[2]
H = R / 'evidence/q2-ar-prefill-recovery-20261019/r574-ssm-prefetch-fence-preparation'
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def instructions(role):
    lines = []
    for line in (H / (role + '-ISA.txt')).read_text().splitlines():
        if '// ' in line:
            code = line.split('//')[0].strip()
            lines.append(re.sub(r'\s+<[^>]+>', '', code))
    return lines


audit, source = read(H / 'ISA-audit.json'), read(H / 'source-contracts.json')
assert audit['passed'] and source['passed'] and audit['no_spills']
for name, value in audit['source_sha256'].items(): assert sha(R / name) == value, name
native, fenced, unfenced = (instructions(role) for role in ('native','fenced','unfenced'))
assert len(native) == len(fenced) == len(unfenced) == 3877
ABI = [(i, a, b) for i, (a, b) in enumerate(zip(native, fenced, strict=True)) if a != b]
assert len(ABI) == 1 and ABI[0][1:] == ('s_load_b128 s[4:7], s[0:1], 0x48', 's_load_b128 s[4:7], s[0:1], 0x30')
increment = 's_add_i32 s5, s5, 2'
a, b = fenced.index(increment), unfenced.index(increment)
assert a < b and fenced.count(increment) == unfenced.count(increment) == 1
left, right = fenced.copy(), unfenced.copy(); left.pop(a); right.pop(b)
assert left == right
between = fenced[a+1:b+1]
assert not any(re.search(r'\bs5\b|\bscc\b|s_cbranch|s_branch', row, re.I) for row in between)
counts = audit['resources']['fenced']['ISA']['instructions']
assert counts == audit['resources']['unfenced']['ISA']['instructions']
assert sum('load' in row.split()[0] for row in fenced) == sum('load' in row.split()[0] for row in unfenced)
assert [row for row in fenced if 'load' in row.split()[0]] == [row for row in unfenced if 'load' in row.split()[0]]
order = dict(passed=True, GPU_used=False, full_function_instructions_compared=3877,
    original_to_matched_ABI_only_difference=ABI, matched_delta=dict(instruction=increment,
        old_instruction_index=a,new_instruction_index=b,crossed_instructions=between),
    all_other_instructions_and_relative_order_exact=True,
    global_and_LDS_load_order_changed=False, useful_operand_work_removed=False,
    actual_prefetch_reordering_hypothesis_realized=False,
    scalar_scheduling_performance_measured=False, numerical_GPU_qualified=False,
    initial_code_hash_gate_was_insufficient_to_prove_an_operand_change=True,
    prioritize_GPU_window_for_this_prefetch_hypothesis=False)
(H / 'instruction-order-audit.json').write_text(json.dumps(order,indent=2)+'\n')
thermal = read(H / 'build-thermal/result.json')
assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
paths = {row['path'] for row in read(H / 'build-thermal/plan.json')['sensors'] if row['name'] in ('k10temp','coretemp')}
peak = max(value for path,value in thermal['peak_c'].items() if path in paths)
assert peak < 98
assert '100% tests passed out of 2' in (H / 'CTest.log').read_text()
members = [R / audit['objects'][role]['path'] for role in ('selected','original','candidate')]
members += [R / audit['images'][role]['path'] for role in ('selected','original','candidate')]
archive = H / 'qualified-objects.tar.zst'
if archive.exists():
    retained = read(H / 'result.json')['retained_objects']
    assert sha(archive) == retained['sha256'] and archive.stat().st_size == retained['bytes']
    assert retained['members'] == [dict(path=str(path.relative_to(R)),sha256=sha(path)) for path in members]
else:
    with archive.open('xb') as output, (H / 'archive.log').open('xb') as log:
        process = subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
        with tarfile.open(fileobj=process.stdin,mode='w|') as tar:
            for path in members: tar.add(path,arcname=str(path.relative_to(R)),recursive=False)
        process.stdin.close(); actual = process.wait(timeout=120)
    assert actual == 0
logs = sorted(H.glob('*.log')) + sorted(H.glob('*-thermal/command.log'))
logs += sorted(H.glob('*-ISA.txt')) + sorted(H.glob('refused-*.stderr'))
(H / 'logs.raw.json').write_text(json.dumps({str(path.relative_to(H)):dict(sha256=sha(path),
    bytes=path.stat().st_size,encoding='base64',data=base64.b64encode(path.read_bytes()).decode()) for path in logs},indent=2)+'\n')
record = dict(schema='synapse-lie.ssm-prefetch-fence-preparation.v1',passed=True,
    decision='SOURCE_HOST_ISA_COMPLETE_PREFETCH_REORDERING_NOT_REALIZED',GPU_used=False,
    numerical_GPU_qualified=False,performance_assessed=False,model_inference=False,
    normal_default_changed=False,all24_native_functions_and_metadata_exact=True,
    native_host_entries_exact=12,legacy_preprocessed_modes_exact=16,invalid_compile_modes_refused=7,
    CPU_CTests=2,ASan_UBSan_LSan=True,CPU_peak_C=peak,local_CPU_limit_C=98,
    entry_checks_per_execution=dict(matched_entries=2,valid_shapes=16,pre_enqueue_refusals=304,sticky_failure_checks=32),
    resources={role:dict(VGPR=row['metadata']['.vgpr_count'],LDS=row['metadata']['.group_segment_fixed_size'],
        scratch=row['metadata']['.private_segment_fixed_size'],packets=row['ISA']['instruction_packets']) for role,row in audit['resources'].items()},
    preserved_CTA_barriers_per_K_stage=2,preserved_WMMA_static_packets=64,
    code_order_proof=order,matched_private_ABI_bytes=64,native_ABI_bytes=160,
    untimed_variant_retained=True,no_performance_rejection_claim=True,
    future_GPU_scope_admitted=False,MTP_paused=True,future_grant=False,
    source_sha256={**audit['source_sha256'], 'tools/qualification/ssm-prefetch-fence-publish.py':sha(Path(__file__))},
    ISA_proof=str((H/'ISA-audit.json').relative_to(R)),ISA_proof_sha256=sha(H/'ISA-audit.json'),
    instruction_order_proof_sha256=sha(H/'instruction-order-audit.json'),
    retained_objects=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
        members=[dict(path=str(path.relative_to(R)),sha256=sha(path)) for path in members]),
    next='P01 next distinct operand intake: original Q8 weight-load addressing with bounded raw buffer resources/32-bit offsets, preserving scale/code bits and alignment2. Validate compiler support and current ISA cost before a shader or GPU plan.')
destination = R/'docs/development/validation/qwen-ssm-prefetch-fence-preparation-2026-10-29.json'
destination.write_text(json.dumps(record,indent=2)+'\n');(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
(D/'SSM-PREFETCH-FENCE-R574.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# SSM prefetch compiler-fence intake — R574

GPU-masked local preparation only. No new device execution, numerical or
performance result. The current R570first2KSSM projection costs153.688ms,
12.709%of kernel time. Existing negative tile/layout/fragment experiments stay.

The private comparison retains BM256/BN128/BK2/WM8/WN1,original Q8 decoding,
half rounding,K16 WMMA order,convolution and both CTA barriers. Only the
compiler scheduling fence after next-stage fetch is omitted in one instance.
Normal preprocessed source is exact across16legacy modes;all24selected native
device functions/fullmetadata and12host entries match the retained R568model.
Two normal/ASan/UBSan/LSan tests validate both real borrowed-pointer entries,
16shapes,304pre-enqueue refusals and32sticky failures per execution.

| Static compiler quantity | Native | Private fenced | Private unfenced |
| --- | ---: | ---: | ---: |
| VGPR | 220 | 220 | 220 |
| LDS bytes | 49152 | 49152 | 49152 |
| Scratch/spills | 0 | 0 | 0 |
| Instruction packets | 3877 | 3877 | 3877 |
| Static WMMA packets | 64 | 64 | 64 |
| K-stage CTA barrier sites | 2 | 2 | 2 |

The initial byte hash differs, but complete instruction-order comparison shows
only one scalar loop increment moving acrossCROSSED_COUNTother instructions. All global
and LDS loads preserve relative order. The native/private ABI comparison changes
one convolution-argument load offset0x48to0x30;their160/64byte frames must not
be conflated. Lower argument count has not been measured as an improvement.

Thus the intended operand-prefetch reordering is not realized in this build.
There is no claim that the scalar scheduling difference is slow,fast or neutral;
its unmeasured variant remains private. A different source hash alone is too
weak to justify a prefetch-speed claim or automatic model selection. No GPU
window is admitted for this unfulfilled operand hypothesis. NormalR509/R520
and the MTP pause remain. The next distinct intake examines bounded original-Q8
weight addressing,with exact raw bits and true2byte alignment,not another tile.

[Receipt](../../../../../development/validation/qwen-ssm-prefetch-fence-preparation-2026-10-29.json).
'''.replace('CROSSED_COUNT', str(len(between))))
provenance = dict(**{'SPDX-License-Identifier':'MIT'},upstream='gufo-org/gufo',
    pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',notice='third_party/gufo-NOTICE',
    shared_body='kernels/hip/qwen_flash/f16_projection_body.inc',
    private_source='tools/qualification/ssm-prefetch-fence-probe.hip',
    adaptation='Only the compiler scheduling fence changes; original Q8/F16/K16/CTA barriers and convolution stay.',
    qualification=str(destination.relative_to(R)),qualification_sha256=sha(destination),
    numerical_GPU_qualified=False,performance_assessed=False,default_enabled=False,model_selector=False)
(R/'third_party/gufo/qwen-ssm-prefetch-fence.json').write_text(json.dumps(provenance,indent=2)+'\n')
current_path=H.parent/'CURRENT.json';current=read(current_path)
current.update(latest_completed_block='R574SSM fence source/host/ISA gate:24native functions/12entries exact,2normal/sanitizer tests;only scalar increment moves,prefetch hypothesis not realized',
    current_work='R574actual instruction order audited;no new GPU window. P01 Q8 weight-addressing intake next.',
    next_action=record['next'],next=record['next'],next_available_safe_action=record['next'],
    current_goal_turn_classification='progress:implemented and compiled matched SSM fence controls;complete ISA refutes intended operand change before a GPU run',
    r574=dict(receipt=str(destination.relative_to(R)),sha256=sha(destination),decision=record['decision']))
current_path.write_text(json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,decision=record['decision'],only_scalar_increment_moves=True)),flush=True)
