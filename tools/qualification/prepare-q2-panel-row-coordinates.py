# SPDX-License-Identifier: MIT
"""Reuse original numerical bodies; encode a row outside the unchanged K loop."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

R=Path(__file__).resolve().parents[2]
B=Path(sys.argv[1]).resolve()
B.mkdir(parents=True,exist_ok=True)
subprocess.run([sys.executable,'-B',str(R/'tools/qualification/prepare-q2-panel-native-dot.py'),str(B)],check=True,stdout=subprocess.DEVNULL)
old=(B/'q2-panel-native-dot-body.inc').read_text()
edits=[('lie_q2_panel_native_dot(', 'lie_q2_panel_row_dot('),
       ('lie_q2_panel_load_make(static_cast<uint32_t>(kbx), static_cast<uint32_t>(iqs))',
        'lie_q2_panel_row_load_make(static_cast<uint32_t>(kbx), static_cast<uint32_t>(iqs))')]
dot=old
for a,b in edits:
    assert dot.count(a)==1,a
    dot=dot.replace(a,b)
recovered=dot
for a,b in reversed(edits):recovered=recovered.replace(b,a)
assert recovered==old
(B/'q2-panel-row-dot-body.inc').write_text(dot)
original=(R/'kernels/hip/qwen_flash/moe_vector.hpp').read_text()
old_index='    row_offsets[i] = channel_x * stride_channel_x + row * stride_row_x;'
new_index='    row_offsets[i] = lie_q2_panel_row_encode(channel_x, row);'
assert original.count(old_index)==1
vector=original.replace(old_index,new_index)
assert vector.replace(new_index,old_index)==original
(B/'q2-panel-row-vector.hpp').write_text(vector)
entry=(R/'tools/qualification/q2-panel-native-decode-probe.hip').read_text()
entry=entry[entry.index('extern "C" bool LIE_Q2_ENTRY('):]
(B/'actual-q2-panel-native-entry.inc').write_text(entry)
test=(R/'tools/qualification/test-q2-panel-native-dot.cpp').read_text()
(B/'actual-dot-recorder.inc').write_text(test[:test.index('int main() {')])
binding=(R/'tools/qualification/test-q2-panel-native-binding.cpp').read_text()
binding=binding.replace('"q2-panel-native-decode-probe.h"','"q2-panel-row-probe.h"')
binding=binding.replace('Q2PanelNativeDownRowsKernel','Q2PanelRowCoordinatesDownRowsKernel')
binding=binding.replace('lie_qualify_q2_panel_native_decode','lie_qualify_q2_panel_row_decode')
(B/'actual-row-binding.cpp').write_text(binding)
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
record=dict(passed=True,GPU_used=False,model_inference=False,
    original_vector_source='kernels/hip/qwen_flash/moe_vector.hpp',
    original_vector_sha256=digest(original),exact_reversible_vector_edit=True,
    vector_address_statements_changed=1,loop_reduction_tail_inactive_math_unchanged=True,
    original_panel_dot_source_sha256=digest(old),exact_reversible_dot_loader_edit=True,
    original_entry_source_sha256=digest(entry),actual_entry_unchanged=True,
    outputs={n:hashlib.sha256((B/n).read_bytes()).hexdigest() for n in (
        'q2-panel-row-dot-body.inc','q2-panel-row-vector.hpp','actual-q2-panel-native-entry.inc',
        'actual-dot-recorder.inc','actual-row-binding.cpp')})
(B/'source-proof.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
