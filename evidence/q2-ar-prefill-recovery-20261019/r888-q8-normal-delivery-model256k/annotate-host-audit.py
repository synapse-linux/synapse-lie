# SPDX-License-Identifier: MIT
"""Bind the static host audit and its limits without changing the R888 decision."""
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess


H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return dict(path=str(path.relative_to(ROOT)), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    spec = importlib.util.spec_from_file_location('host_audit', H / 'audit-host-inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = read(H / 'host-audit-recovered/summary.json')
    thermal = read(H / 'host-audit-recovered-thermal/result.json')
    initial = read(H / 'host-audit-thermal/result.json')
    assert result['passed'] and thermal['exit_code'] == thermal['child_exit_code'] == 0
    assert initial['exit_code'] == initial['child_exit_code'] == 1
    assert result['source_sha256'] == pin(H / 'audit-host-inputs.py')['sha256']
    detail_path = H / 'host-audit-recovered/functions.json'
    assert result['function_inventory'] == pin(detail_path)
    details = read(detail_path)
    counts = {}
    for name, detail in details.items():
        a, b = detail['control'], detail['candidate']
        common = a.keys() & b.keys()
        counts[name] = dict(common_functions=len(common),
            text_exact=sum(a[n]['text_sha256'] == b[n]['text_sha256'] for n in common),
            text_and_relocations_exact=sum(a[n] == b[n] for n in common),
            relocation_only_changes=sum(a[n]['text_sha256'] == b[n]['text_sha256'] and
                                        a[n]['relocations'] != b[n]['relocations'] for n in common))
    cpp = 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    a_path, b_path = module.CONTROL / cpp, module.CANDIDATE / cpp
    a, b = a_path.read_text(), b_path.read_text()
    old = 'k_cooperative ? LIE_QWEN_DENSE_Q8_K_CU_MODE : LIE_QWEN_DENSE_Q8_VEC);'
    new = 'k_cooperative ? lie_qwen_model_q8_cu_route() : LIE_QWEN_DENSE_Q8_VEC);'
    assert a.count(old) == b.count(new) == 1 and a.replace(old, new) == b
    adapter = (module.CANDIDATE / 'adapters/gufo.cpp').read_text()
    assert adapter.count('lie_gufo::bind_model_matrices(') == 1
    block = adapter.index('if(phase==LIE_MODEL_OPEN_BIND)')
    bind = adapter.index('lie_gufo::bind_model_matrices(')
    end = adapter.index('if(phase==LIE_MODEL_OPEN_SEAL)')
    assert block < bind < end
    detail = details['model/executor.cpp.o']
    forward = [name for name in detail['changed'] if '11ForwardBody' in name and not name.endswith('.cold')]
    assert len(forward) == 1
    normalized = []
    for role in ('control', 'candidate'):
        obj = H / ('host-audit-recovered/model-' + role + '-executor.cpp.o')
        output = subprocess.check_output(['objdump', '-d', '--no-show-raw-insn',
                                         '--disassemble=' + forward[0], str(obj)], text=True)
        instructions = []
        for line in output.splitlines():
            match = re.match(r'\s*[0-9a-f]+:\s+(.*)', line)
            if match:
                instructions.append(re.sub(r'\b[0-9a-f]+\s+<([^>]+)>', r'<\1>', match.group(1)))
        assert instructions
        normalized.append(instructions)
    assert normalized[0] == normalized[1]
    out = dict(passed=True, source=pin(Path(__file__)), audit=pin(H / 'host-audit-recovered/summary.json'),
        source_pins=[pin(a_path), pin(b_path), pin(module.CANDIDATE / 'adapters/gufo.cpp')],
        source_executor_difference=list(difflib.unified_diff(a.splitlines(), b.splitlines(), n=3)),
        source_executor_only_change='Constant cooperative-decode observation route replaced by capability call',
        sole_adapter_binding_occurrence='LIE_MODEL_OPEN_BIND', function_counts=counts,
        forward_body_symbol=forward[0], forward_body_normalized_instruction_lines=len(normalized[0]),
        forward_body_normalized_instruction_sha256=hashlib.sha256('\n'.join(normalized[0]).encode()).hexdigest(),
        normalization='Remove leading instruction addresses and addresses with printed symbolic targets only; preserve opcodes, registers, constants and symbol-relative offsets',
        recovery=dict(initial_source=pin(H / 'audit-host-inputs-initial.py'), initial_result=pin(H / 'host-audit-thermal/result.json'),
                      initial_failure='Reader incorrectly prohibited the frozen added capability object',
                      corrected_result=pin(H / 'host-audit-recovered-thermal/result.json'),
                      removed_members_still_rejected=True, changed_or_added_members_match_frozen_recipe=True),
        PP_guard_cause_isolated=False, timing_closure_available=False,
        keep_small_AR_improvement=True, PP_guard_open=True, normal_default_changed=False,
        GPU_used=False, new_GPU_window=False, future_grant=False)
    (H / 'host-audit-conclusions.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=True, function_counts=counts,
                         PP_guard_cause_isolated=False, GPU_used=False)), flush=True)


if __name__ == '__main__':
    main()
