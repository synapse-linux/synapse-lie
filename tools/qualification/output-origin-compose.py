# SPDX-License-Identifier: MIT
"""Change only the device allocation view of the exact R683 output fixture."""
import hashlib
import importlib.util
import json
from pathlib import Path

def compose(source):
    p = Path(__file__).with_name('output-fixed-fixture-compose.py')
    s = importlib.util.spec_from_file_location('output_fixed_fixture', p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    original, inherited = m.compose(source)
    edits = [
        ('#include "output-fixed-probe.h"',
         '#include "output-fixed-probe.h"\n#include "output-origin.h"\n#include <type_traits>'),
        ('struct AddressOwned: Device {', '''struct AddressOwned: Device {
  template<class T> T *take(size_t count) {
    require(count && count <= (SIZE_MAX - 255) / sizeof(T), "Origin allocation overflow");
    const size_t bytes = count * sizeof(T);
    auto *raw = Device::take<uint8_t>(bytes + 255);
    // Byte storage is used only for the Q8 source and its 0/2/14 phases.
    const size_t prefix = G * (std::is_same_v<T,uint8_t> ? sizeof(Weight) : sizeof(T));
    lie_output_origin view{};
    require(lie_output_origin_plan(reinterpret_cast<uintptr_t>(raw), bytes, prefix, &view),
            "Origin allocation view refused");
    return reinterpret_cast<T *>(view.start);
  }''')]
    changed = original
    for old, new in edits:
        assert changed.count(old) == 1 and new not in changed
        changed = changed.replace(old, new, 1)
    reverse = changed
    for old, new in reversed(edits):
        assert reverse.count(new) == 1
        reverse = reverse.replace(new, old, 1)
    assert reverse == original
    return changed, dict(passed=True, inherited_fixture=inherited,
        original_fixed_fixture_sha256=hashlib.sha256(original.encode()).hexdigest(),
        reverse_projection_exact=True, reversible_edits=len(edits),
        changed_scope='device allocation view only; original owner frees original base',
        host_generators_logical_values_guard_counts_and_archives_unchanged=True,
        numerical_object_or_timing_protocol_changed=False,
        payload_alignment=256, original_guard_elements=16,
        raw_weight_numerical_phases=[0,2,14],timed_weight_phase=0,
        actual_model_pointer_alignment_observed=False,
        physical_memory_transaction_cause_proven=False)

if __name__ == '__main__':
    import sys
    source, target = map(Path, sys.argv[1:])
    body, proof = compose(source.read_text())
    target.write_text(body)
    target.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2)+'\n')
