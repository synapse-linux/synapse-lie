# SPDX-License-Identifier: MIT
"""Compose the qualified scalar fixture with the row-coordinate entry only."""
import hashlib
import json
from pathlib import Path
import sys

R=Path(__file__).resolve().parents[2]
B=Path(sys.argv[1]).resolve()
B.mkdir(parents=True,exist_ok=True)
original=R/'tools/qualification/q2-panel-native-gpu.cpp'
source=original.read_text()
edits=[('#include "q2-panel-native-decode-probe.h"','#include "q2-panel-row-probe.h"',1),
       ('lie_qualify_q2_panel_native_decode','lie_qualify_q2_panel_row_decode',2),
       ('Q2PanelNativeDownRowsKernel','Q2PanelRowCoordinatesDownRowsKernel',1)]
candidate=source
for a,b,count in edits:
    assert candidate.count(a)==count,(a,candidate.count(a))
    candidate=candidate.replace(a,b)
recovered=candidate
for a,b,count in reversed(edits):
    assert recovered.count(b)==count
    recovered=recovered.replace(b,a)
assert recovered==source
(B/'row-gpu.cpp').write_text(candidate)
cmake=R/'tools/qualification/q2_panel_native_gpu/CMakeLists.txt'
build=cmake.read_text()
root='get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)'
assert build.count(root)==1
build=build.replace(root,'set(LIE_ROOT "'+str(R)+'")')
for old,new in [('../q2-panel-native-gpu.cpp',str(B/'row-gpu.cpp')),
                ('../capture-loaded-three-main.cpp',str(R/'tools/qualification/capture-loaded-three-main.cpp')),
                ('../test-q2-panel-native-graph.c',str(R/'tools/qualification/test-q2-panel-native-graph.c'))]:
    assert old in build;build=build.replace(old,new)
build=build.replace('PRIVATE "${LIE_ROOT}/include"',
    'PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification"')
(B/'CMakeLists.txt').write_text(build)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
proof=dict(passed=True,GPU_used=False,original_fixture=str(original.relative_to(R)),
    original_fixture_sha256=sha(original),original_CMake_sha256=sha(cmake),
    exact_reversible_fixture_edits=[dict(original=a,replacement=b,occurrences=n) for a,b,n in edits],
    original_complete_numerical_graph_timing_and_raw_reader_protocol_unchanged=True,
    outputs={n:sha(B/n) for n in ('row-gpu.cpp','CMakeLists.txt')})
(B/'source-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(proof))
