# SPDX-License-Identifier: MIT
"""Complete native/current and K32-stage functions, ABI and resource inspection."""
import hashlib, importlib.util, json, re
from pathlib import Path
import subprocess
from amdgpu_function_isa import count_function, _INSTRUCTION
from hip_codeobjects import extract_codeobjects

spec = importlib.util.spec_from_file_location('ssm_native_metadata', Path(__file__).with_name('ssm-cu-mode-audit.py'))
base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
metadata = base.metadata
NATIVE = 'DenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E'
CANDIDATE = 'DenseF16SsmStage32KernelILi256ELi128ELi1ELi8ELi1ELi1ELb0ELb1E'
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def roles(rows, *, candidate):
    needles = dict(projection=CANDIDATE if candidate else NATIVE,
        boundary='SsmStage32BoundaryKernel' if candidate else 'SsmConvBoundaryKernel')
    found = {}
    for role, needle in needles.items():
        matches = [r for name,r in rows.items() if needle in name]
        if len(matches) != 1: raise ValueError('Missing or ambiguous stage32 ' + role)
        row = matches[0]
        if row['.symbol'] != row['.name'] + '.kd': raise ValueError('Descriptor identity changed')
        found[role] = row
    if candidate and {r['.name'] for r in found.values()} != set(rows):
        raise ValueError('Unexpected private numerical function')
    return found


def validate_pair(native, candidate):
    assert set(native) == set(candidate) == {'projection','boundary'}
    abi = ('.args','.kernarg_segment_align','.kernarg_segment_size','.wavefront_size',
        '.max_flat_workgroup_size','.uniform_work_group_size')
    result = {}
    for role in ('projection','boundary'):
        a,b = native[role],candidate[role]
        assert a['.name'] != b['.name']
        assert all(a[k] == b[k] for k in abi)
        for row in (a,b):
            assert type(row['.workgroup_processor_mode']) is int and row['.workgroup_processor_mode'] == 1
            assert row['.wavefront_size'] == 32 and row['.kernarg_segment_align'] == 8
            assert not row['.uses_dynamic_stack']
            for k in ('.vgpr_count','.sgpr_count','.vgpr_spill_count','.sgpr_spill_count',
                      '.private_segment_fixed_size','.group_segment_fixed_size'):
                assert type(row[k]) is int and row[k] >= 0
        assert a['.group_segment_fixed_size'] == (49152 if role=='projection' else 0)
        assert b['.group_segment_fixed_size'] == (36864 if role=='projection' else 0)
        explicit = [r for r in a['.args'] if not r['.value_kind'].startswith('hidden_')]
        assert len(explicit) == (12 if role=='projection' else 7)
        assert a['.kernarg_segment_size'] == (160 if role=='projection' else 304)
        assert a['.max_flat_workgroup_size'] == (256 if role=='projection' else 1024)
        result[role] = dict(explicit_arguments=len(explicit),hidden_arguments=len(a['.args'])-len(explicit),
            kernarg_bytes=a['.kernarg_segment_size'],exact_explicit_and_implicit_ABI=True,
            resources={arm:{k:row[k] for k in ('.vgpr_count','.sgpr_count','.vgpr_spill_count',
                '.sgpr_spill_count','.private_segment_fixed_size','.group_segment_fixed_size')}
                for arm,row in (('native',a),('candidate',b))},
            physical_occupancy_or_bandwidth_measured=False)
    return result



def stage_loop_audit(counted, text, arm):
    """Describe the byte-checked loop and peeled final panel, not static=dynamic.

    The pinned compiler peels BK1's last panel. It therefore emits 32 matrix
    packets in the repeated loop and another 32 in the final panel. BK2 emits
    64 in the repeated loop. Neither count alone is executed work or timing.
    """
    assert arm in ('native', 'candidate') and counted['full_function_byte_coverage']
    start = counted['address']; end = start + counted['byte_size']
    rows = [(int(m[2], 16), m[1], m[0]) for m in _INSTRUCTION.finditer(text)
            if start <= int(m[2], 16) < end]
    loops = []
    for at, op, line in rows:
        if op != 's_branch': continue
        encoded = int(line.split('//', 1)[1].split(':', 1)[1].split()[0], 16)
        delta = encoded & 65535
        if delta & 32768: delta -= 65536
        target = at + 4 + 4 * delta
        body = [r for r in rows if target <= r[0] <= at]
        if target >= at or not any(r[1] == 's_barrier' for r in body): continue
        assert target in {r[0] for r in rows}, 'Loop target is not an instruction'
        loops.append(dict(start=target, backedge=at,
            WMMA=sum(r[1].startswith('v_wmma') for r in body),
            barriers=sum(r[1] == 's_barrier' for r in body)))
    assert len(loops) == 1, 'Missing or ambiguous matrix-stage backedge'
    loop = loops[0]; candidate = arm == 'candidate'
    total = sum(n for op,n in counted['instructions'].items() if op.startswith('v_wmma'))
    assert total == 64 and loop['WMMA'] == (32 if candidate else 64)
    assert loop['barriers'] == 2
    barriers = counted['instructions'].get('s_barrier', 0)
    assert barriers == (4 if candidate else 2)
    if candidate:
        # Original K=2560, one 32-value panel=64 input bytes. The exit compare
        # is after 79 panel advances, followed by the peeled 80th panel.
        match = re.findall(r'^\s*s_cmpk_eq_i32 (s[0-9]+), 0x13c0\s*//', text, re.M)
        assert len(match) == 1
        reg = match[0]
        assert re.search(r'^\s*s_add_u32 '+reg+', '+reg+r', 64\s*//', text, re.M)
    else:
        match = re.findall(r'^\s*s_cmpk_gt_u32 (s[0-9]+), 0x4d\s*//', text, re.M)
        assert len(match) == 1
        reg = match[0]
        assert re.search(r'^\s*s_add_i32 '+reg+', '+reg+r', 2\s*//', text, re.M)
    return dict(matrix_loop=loop, static_WMMA_packets=total,
        peeled_WMMA_packets=total-loop['WMMA'], static_barriers=barriers,
        source_stage_count=80 if candidate else 40,
        source_barriers_per_CTA=160 if candidate else 80,
        source_K16_updates=160, dynamic_instruction_counts_measured=False,
        compiler_peels_final_panel=candidate)


def audit(native_object, candidate_object, contract, output, readelf, objdump):
    native_object,candidate_object,output = map(Path,(native_object,candidate_object,output))
    assert sha(native_object.read_bytes()) == contract['native_object_sha256']
    output.mkdir(parents=True,exist_ok=False)
    images,selected = {},{}
    for arm,obj in (('native',native_object),('candidate',candidate_object)):
        found = extract_codeobjects(obj,output/(arm+'-images')); assert len(found)==1
        images[arm]=found[0]; selected[arm]=roles(metadata(found[0],readelf),candidate=arm=='candidate')
    assert sha(images['native'].read_bytes()) == contract['native_image_sha256']
    pair = validate_pair(selected['native'],selected['candidate']); isa={}
    for arm in ('native','candidate'):
        isa[arm]={}
        for role,row in selected[arm].items():
            name=row['.name']
            text=subprocess.check_output([str(objdump),'--mcpu=gfx1151','--disassemble-symbols='+name,'-d',str(images[arm])],text=True)
            (output/(arm+'-'+role+'-ISA.txt')).write_text(text)
            counted=count_function(images[arm],name,text)
            wmma={op:n for op,n in counted['instructions'].items()if op.startswith('v_wmma')}
            assert sum(wmma.values()) == (64 if role=='projection' else 0)
            if role=='projection':
                assert all(op.startswith('v_wmma_f32_16x16x16_f16')for op in wmma)
                stage_structure = stage_loop_audit(counted, text, arm)
            if arm=='native': assert counted['code_sha256']==contract['native_function_sha256'][role]
            isa[arm][role]=dict(full_metadata=row,ISA=counted,WMMA=wmma,
                stage_structure=stage_structure if role=='projection' else None)
    assert isa['native']['boundary']['ISA']['code_sha256']==isa['candidate']['boundary']['ISA']['code_sha256']
    result=dict(passed=True,GPU_used=False,model_inference=False,performance_measured=False,
        numerical_GPU_qualified=False,native_object_sha256=sha(native_object.read_bytes()),
        candidate_object_sha256=sha(candidate_object.read_bytes()),
        image_sha256={arm:sha(path.read_bytes())for arm,path in images.items()},
        function_symbols=dict(parent=selected['native']['projection']['.name'],candidate=selected['candidate']['projection']['.name'],
            boundary=selected['native']['boundary']['.name'],candidate_boundary=selected['candidate']['boundary']['.name']),
        mode_pair=dict(native=1,candidate=1),ABI=pair,objects=isa,
        unchanged_boundary_function=True,machine_instructions_identical_claimed=False)
    (output/'ISA-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
