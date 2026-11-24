# SPDX-License-Identifier: MIT
"""Bind private loader functions to the selected native image and complete ISA."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_text())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in (
    'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
receipt = read(H/'HIP-receipt.json')
assert receipt['passed'] and not receipt['GPU_used']
Q=H/f"ISA-hip{receipt['attempt']}-final"
Q.mkdir(exist_ok=False)
for name, digest in receipt['source_sha256'].items():
    assert sha(R/name) == digest, name
sys.path.insert(0, str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import count_function, function_extent

isa_path = Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
spec = importlib.util.spec_from_file_location('isa', isa_path)
isa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(isa)
entries = {}
all_metadata = {}
needles = dict(selected_parent='Q2DownRowsKernel',
               control='Q2PanelRowmajorDownRowsKernel', candidate='Q2PanelNativeDownRowsKernel')
for role, obj in receipt['objects'].items():
    source = R/obj['path']
    assert sha(source) == obj['sha256']
    images = extract_codeobjects(source, Q/(role+'-images'))
    assert len(images) == 1
    image = images[0]
    metadata = isa.metadata(images)
    all_metadata[role] = metadata
    matches = [m for m in metadata if needles[role] in m['.name'] and 'Li4ELb0' in m['.name']]
    assert len(matches) == 1, (role, [m['.name'] for m in metadata])
    meta = matches[0]
    symbol = meta['.name']
    asm = subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-objdump', '-d',
                                   '--disassemble-symbols='+symbol, str(image)], text=True)
    (Q/(role+'.asm')).write_text(asm)
    machine = count_function(image, symbol, asm)
    explicit = [a for a in meta['.args'] if not a.get('.value_kind', '').startswith('hidden_')]
    assert len(explicit) == 14
    assert meta['.wavefront_size'] == 32 and meta['.max_flat_workgroup_size'] == 256
    assert meta['.group_segment_fixed_size'] == 0 and meta['.private_segment_fixed_size'] == 0
    assert meta.get('.vgpr_spill_count', 0) == meta.get('.sgpr_spill_count', 0) == 0
    ins = machine['instructions']
    assert sum(n for op, n in ins.items() if op.startswith(('global_load_', 'flat_load_', 'buffer_load_'))) > 0
    assert sum(n for op, n in ins.items() if op.startswith('v_dot4_')) > 0
    assert sum(n for op, n in ins.items() if op.startswith(('v_fma', 'v_add_f', 'v_mul_f'))) > 0
    assert ins.get('s_barrier', 0) == 0
    assert not any(op.startswith(('v_wmma', 'v_mfma')) for op in ins)
    entries[role] = dict(image_path=str(image.relative_to(R)), image_sha256=sha(image),
                         metadata=meta, explicit_arguments=len(explicit), ISA=machine,
                         module_kernel_count=len(metadata))
    # Packet counts intentionally count a VOPD pair only once. Numerical
    # invariants require both encoded operation slots, independent of pairing.
    operations = collections.Counter()
    vopd_pairs = 0
    for line in asm.splitlines():
        match = re.search(r'//\s*([0-9A-Fa-f]+):', line)
        if not match or not machine['address'] <= int(match[1], 16) < machine['address']+machine['byte_size']:
            continue
        slots = line.split('//', 1)[0].strip().split(' :: ')
        if len(slots) == 2:
            assert all(slot.startswith('v_dual_') for slot in slots), line
            vopd_pairs += 1
        else:
            assert len(slots) == 1
        for slot in slots:
            opcode = slot.split()[0]
            opcode = re.sub(r'_(e32|e64)$', '', opcode.replace('v_dual_', 'v_', 1))
            operations[opcode] += 1
    assert sum(operations.values()) == machine['instruction_packets']+vopd_pairs
    entries[role]['semantic_operations'] = dict(operations)
    entries[role]['VOPD_pairs'] = vopd_pairs

# Symbol/debug identities differ, but the reached native scalar machine body
# must be identical to the retained selected executable's archive member.
parent, control, candidate = (entries[k] for k in ('selected_parent', 'control', 'candidate'))
assert parent['ISA']['code_sha256'] == control['ISA']['code_sha256']
normalized = lambda m: {k:v for k,v in m.items() if k not in ('.name', '.symbol')}
assert normalized(parent['metadata']) == normalized(control['metadata'])
assert control['metadata']['.args'] == candidate['metadata']['.args']


def arithmetic(entry):
    return {op:n for op,n in entry['semantic_operations'].items()
            if op.startswith(('v_dot', 'v_fma', 'v_add_f', 'v_mul_f', 'v_cvt_f', 'v_cvt_pk',
                              'v_sub_f', 'v_max_f', 'v_min_f'))}


assert arithmetic(control) == arithmetic(candidate), (arithmetic(control), arithmetic(candidate))
control_other = {m['.name']:m for m in all_metadata['control']
                 if 'Q2PanelRowmajorDownRowsKernel' not in m['.name']}
candidate_other = {m['.name']:m for m in all_metadata['candidate']
                   if 'Q2PanelNativeDownRowsKernel' not in m['.name']}
assert control_other == candidate_other
for name in control_other:
    assert function_extent(R/control['image_path'], name)[2] == function_extent(R/candidate['image_path'], name)[2], name
record = dict(passed=True, GPU_used=False, GPU_numerics_qualified=False,
    state='PRIVATE_NATIVE_LOADER_HOST_AND_ISA_QUALIFIED_GPU_PENDING',
    selected_parent_scalar_body_exact=True, complete_parent_metadata_exact=True,
    unchanged_other_private_functions=len(control_other),
    original_float_integer_math_opcode_counts=arithmetic(control),
    candidate_float_integer_math_opcode_counts=arithmetic(candidate),
    identical_scalar_math_opcode_counts=True, original_Q8_loop_and_reduction_retained=True,
    original_fourteen_argument_ABI=True, no_LDS_or_barriers_or_spills=True,
    runtime_loaded_image_verified=False, full_GPU_outputs_verified=False,
    dynamic_transactions_measured=False, achieved_bandwidth=None, throughput=None,
    model_memory_saving_bytes=0, normal_default_changed=False, future_grant=False,
    source_and_build_receipt_sha256=sha(H/'HIP-receipt.json'),
    audit_script_sha256=sha(Path(__file__)), isa_tool_sha256=sha(isa_path), entries=entries)
body=json.dumps(record, indent=2)+'\n'
(Q/'proof.json').write_text(body)
(H/'ISA-proof.json').write_text(body)
resources={role:dict(VGPR=e['metadata']['.vgpr_count'],
                    SGPR=e['metadata']['.sgpr_count'],
                    LDS=e['metadata']['.group_segment_fixed_size'],
                    scratch=e['metadata']['.private_segment_fixed_size'],
                    kernarg=e['metadata']['.kernarg_segment_size'],
                    packets=e['ISA']['instruction_packets']) for role,e in entries.items()}
print(json.dumps(dict(passed=True, original_body_exact=True, resources=resources,
                     GPU_numerics_qualified=False)), flush=True)
