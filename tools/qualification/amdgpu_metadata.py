# SPDX-License-Identifier: MIT
"""Fail-closed scalar intake of LLVM gfx1151 notes without a YAML dependency.

Return the complete selected block for independent ABI comparisons as well as
typed resource fields. This does not validate a family's argument layout, prove
that an image was loaded or establish occupancy/performance.
"""
import re

INTEGER_FIELDS = (
    '.group_segment_fixed_size', '.kernarg_segment_align', '.kernarg_segment_size',
    '.max_flat_workgroup_size', '.private_segment_fixed_size', '.sgpr_count',
    '.sgpr_spill_count', '.uniform_work_group_size', '.vgpr_count', '.vgpr_spill_count',
    '.wavefront_size', '.workgroup_processor_mode')


def read_kernel_notes(text, symbol):
    if (not isinstance(text, str) or not 0 < len(text) <= 8*1024**2 or
            not isinstance(symbol, str) or not symbol or
            text.count('amdhsa.kernels:') != 1 or
            re.findall(r'^amdhsa.target:[ \t]*(\S+)[ \t]*$', text, re.M) !=
            ['amdgcn-amd-amdhsa--gfx1151']):
        raise ValueError('Missing or incompatible AMDGPU metadata target')
    chunks = re.split(r'(?m)^  - \.args:[ \t]*$', text[text.index('amdhsa.kernels:'):])[1:]
    names = re.findall(r'^    \.name:[ \t]*(\S+)[ \t]*$', text, re.M)
    if not 0 < len(names) == len(chunks) <= 4096 or len(set(names)) != len(names):
        raise ValueError('Missing or duplicate kernel metadata name')
    selected = [chunk for chunk in chunks if re.search(
        r'^    \.name:[ \t]*'+re.escape(symbol)+r'[ \t]*$', chunk, re.M)]
    if len(selected) != 1:
        raise ValueError('Missing or ambiguous selected kernel metadata')
    lines = []
    for line in selected[0].splitlines():
        if line and not line.startswith('    '):
            break
        if line:
            lines.append(line.rstrip())
    block = '\n'.join(lines)
    fields = {'.name': symbol}
    for key in (*INTEGER_FIELDS, '.uses_dynamic_stack', '.symbol'):
        values = re.findall(r'^    '+re.escape(key)+r':[ \t]*(\S+)[ \t]*$', block, re.M)
        if len(values) != 1:
            raise ValueError('Missing or ambiguous metadata field: '+key)
        value = values[0]
        if key in INTEGER_FIELDS:
            if not value.isascii() or not value.isdecimal():
                raise ValueError('Noninteger metadata field: '+key)
            value = int(value)
        elif key == '.uses_dynamic_stack':
            if value not in ('true', 'false'):
                raise ValueError('Invalid dynamic-stack metadata')
            value = value == 'true'
        fields[key] = value
    if fields['.symbol'] != symbol+'.kd':
        raise ValueError('Metadata descriptor symbol differs')
    return dict(fields=fields, complete_selected_block=block, kernel_count=len(names),
                target='amdgcn-amd-amdhsa--gfx1151', family_ABI_validated=False)
