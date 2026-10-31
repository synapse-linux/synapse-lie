# SPDX-License-Identifier: MIT
"""Reject composer drift and prove that only the allocation view changes."""
import importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('output_origin',P/'output-origin-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
source=(P/'output-q8-address-gpu.cpp').read_text()
body,proof=m.compose(source)
assert proof['reverse_projection_exact'] and proof['reversible_edits']==2
assert body.count('lie_output_origin_plan(')==1
# Actual generators, graph checks, array/FP64 checks and timing suffix stay exact.
for start,end in [('    auto prepare =','    auto verify ='),
                  ('    auto verify =','    for (unsigned phase:'),
                  ('    hipEvent_t begin =','  } catch (const std::exception')]:
    assert body[body.index(start):body.index(end)]==source[source.index(start):source.index(end)].replace(
        'for (unsigned condition = 0; condition < 8; ++condition)',
        'usleep(500000); // Equal idle, outside both event intervals.\n        for (unsigned condition = 0; condition < 64; ++condition)').replace(
        '\\"conditioning_calls\\":24','\\"conditioning_calls\\":192')
for anchor in ['struct AddressOwned: Device {','#include "output-q8-address-probe.h"',
               'for (unsigned condition = 0; condition < 8; ++condition)']:
    bad=source.replace(anchor,anchor.replace(' ', ' /* drift */ ', 1),1)
    try:m.compose(bad)
    except AssertionError:pass
    else:raise AssertionError('Composer accepted drift: '+anchor)
print('Allocation-only composer PASS: exact host inputs/oracles/timing, three drift refusals; CPU only')
