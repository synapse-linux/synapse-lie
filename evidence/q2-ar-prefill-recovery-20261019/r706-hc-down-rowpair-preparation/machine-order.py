# SPDX-License-Identifier: MIT
"""Decode actual mixed-FMA operands, including packed-half selectors."""
import collections
import hashlib
import json
import re
from pathlib import Path

H = Path(__file__).resolve().parent


def check(text, rows):
    inputs = re.findall(r'\bglobal_load_b128 v\[(\d+):(\d+)\]', text)
    weights = re.findall(r'\bglobal_load_b64 v\[(\d+):(\d+)\]', text)
    assert len(inputs) == 1 and len(weights) == rows
    xbase, xend = map(int, inputs[0])
    assert xend == xbase + 3
    tags = {'v' + str(xbase + i): ('x', 0, i) for i in range(4)}
    for row, (first, last) in enumerate(weights):
        first, last = int(first), int(last)
        assert last == first + 1
        for i in range(2):
            register = 'v' + str(first + i)
            assert register not in tags
            tags[register] = ('w', row, i)
    fmas = list(re.finditer(r'v_fma_mix_f32 (v\d+), (v\d+), (v\d+), (v\d+)([^\n]*)', text))
    assert len(fmas) == rows * 4
    chains = collections.defaultdict(list)
    for instruction in fmas:
        dest, a, b, accum, suffix = instruction.groups()
        suffix = suffix.split('//')[0]
        assert dest == accum and dest not in tags
        high = re.search(r'op_sel_hi:\[([01]),([01]),([01])\]', suffix)
        select = re.search(r'op_sel:\[([01]),([01]),([01])\]', suffix)
        high = tuple(map(int, high.groups())) if high else (0, 0, 0)
        select = tuple(map(int, select.groups())) if select else (0, 0, 0)
        assert high[2] == select[2] == 0
        operands = [tags[a], tags[b]]
        assert {value[0] for value in operands} == {'w', 'x'}
        wi = next(i for i, value in enumerate(operands) if value[0] == 'w')
        xi = 1 - wi
        assert high[wi] == 1 and high[xi] == 0 and select[xi] == 0
        _, row, packed = operands[wi]
        element = 2 * packed + select[wi]
        assert element == operands[xi][2]
        chains[dest].append((row, element))
    expected = [[(row, i) for i in (3, 1, 2, 0)] for row in range(rows)]
    assert sorted(chains.values()) == expected
    return dict(rows=rows, independent_chains=len(chains),
        ordered_elements_per_chain=[3, 1, 2, 0], mixed_FMA_instructions=len(fmas),
        input_b128_loads_per_loop_body=1, weight_b64_loads_per_loop_body=rows)


records, controls = {}, 0
for role, rows in [('native', 1), ('rowpair', 2)]:
    text = (H / (role + '-ISA.txt')).read_text()
    records[role] = check(text, rows)
    first, _ = map(int, re.search(r'global_load_b128 v\[(\d+):(\d+)\]', text).groups())
    fmas = list(re.finditer(r'v_fma_mix_f32 (v\d+), (v\d+), (v\d+), (v\d+)([^\n]*)', text))
    for instruction in fmas:
        dest, a, b, accum, suffix = instruction.groups()
        old = instruction.group()
        x = next(reg for reg in (a, b) if first <= int(reg[1:]) < first + 4)
        new_x = 'v' + str(first + (int(x[1:]) - first + 1) % 4)
        bad_operands = [new_x if reg == x else reg for reg in (a, b)]
        mutants = [f'v_fma_mix_f32 {dest}, {bad_operands[0]}, {bad_operands[1]}, {accum}{suffix}',
                   f'v_fma_mix_f32 {dest}, {a}, {b}, v999{suffix}']
        for mutant in mutants:
            changed = text[:instruction.start()] + mutant + text[instruction.end():]
            try:
                check(changed, rows)
            except (AssertionError, KeyError):
                controls += 1
            else:
                raise AssertionError('Corrupted arithmetic accepted')
    assert check(text, rows) == records[role]
assert controls == 24
result = dict(passed=True, GPU_used=False, actual_machine_loop_operands_checked=True,
    native_and_candidate_order_equal=True, independent_output_rows=2,
    shared_input_load_verified=True, negative_machine_controls=controls,
    loop_bodies=records,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_assembly_sha256={role: hashlib.sha256((H / (role + '-ISA.txt')).read_bytes()).hexdigest()
                            for role in records},
    numeric_GPU_qualification=False,
    reduction_scope='Same WaveSum source with the same32-lane then16-wave topology; GPU full-array qualification still required.')
(H / 'machine-order.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
