# SPDX-License-Identifier: MIT
"""Check HC-up accumulator boundaries without assuming instruction scheduling.

This recognizes the two original per-lane chains feeding each first XOR8
shuffle. It checks actual ELF bytes through count_function first. It does not
prove loaded values, runtime selection, numerics, occupancy or performance.
Unknown vector writes invalidate tracked values; unsupported forms fail closed.
"""
import re

from amdgpu_function_isa import _INSTRUCTION, count_function


def check_chains(codeobject, symbol, disassembly):
    coverage = count_function(codeobject, symbol, disassembly)
    registers, roots = {}, []
    for packet in _INSTRUCTION.finditer(disassembly):
        # Both halves of a VOPD packet read its incoming register state.
        incoming, writes = dict(registers), {}
        for operation in packet.group().split('//', 1)[0].strip().split(' :: '):
            opcode, operands = operation.split(None, 1) if ' ' in operation else (operation, '')
            operands = re.split(r'\s+(?:op_sel|clamp|omod|fi|bound_ctrl)', operands, 1)[0]
            fields = [part.strip() for part in operands.split(',')]
            destination = fields[0] if fields else ''
            value = None
            if re.fullmatch(r'v_(?:dual_)?mul_f32(?:_e\d+)?', opcode):
                assert len(fields) == 3, operation
                value = ('chain', 1, (int(packet.group(2), 16), destination))
            elif re.fullmatch(r'v_(?:dual_)?fma(?:_mix)?_f32(?:_e\d+)?', opcode):
                assert len(fields) == 4, operation
                prior = incoming.get(fields[3])
                assert prior is not None and prior[0] == 'chain', 'Unrecognized FMA chain'
                value = ('chain', prior[1] + 1, prior[2])
            elif re.fullmatch(r'v_(?:dual_)?add_f32(?:_e\d+)?', opcode):
                assert len(fields) == 3, operation
                value = ('add', incoming.get(fields[1]), incoming.get(fields[2]),
                         int(packet.group(2), 16))
            elif opcode == 'ds_bpermute_b32':
                assert len(fields) == 3, operation
                root = incoming.get(fields[2])
                assert root is not None and root[0] == 'add', 'Flattened/missing chain boundary'
                chains = root[1:3]
                assert all(chain is not None and chain[0] == 'chain' for chain in chains)
                assert sorted(chain[1] for chain in chains) == [8, 12], 'Changed chain lengths'
                roots.append(dict(shuffle_address=int(packet.group(2), 16),
                                  add_address=root[3], terms=[chain[1] for chain in chains],
                                  multiply_seeds=[chain[2] for chain in chains]))
            if re.fullmatch(r'v\d+', destination):
                writes[destination] = value
            else:
                span = re.fullmatch(r'v\[(\d+):(\d+)\]', destination)
                if span:
                    for register in range(int(span[1]), int(span[2]) + 1):
                        writes['v' + str(register)] = None
        registers.update(writes)
        if len(roots) == 4:
            break
    assert len(roots) == 4 and len({row['add_address'] for row in roots}) == 4
    seeds = [tuple(seed) for row in roots for seed in row['multiply_seeds']]
    assert len(seeds) == len(set(seeds)) == 8, 'Shared/missing accumulator seed'
    return dict(passed=True, full_function=coverage, original_chain_terms=[12, 8],
                first_reduction_streams=roots, distinct_multiply_seeds=8,
                chain_FMAs=72, separate_boundary_adds=4,
                instruction_scheduling_independent=True,
                complete_numerical_equivalence_proven=False, GPU_used=False)
