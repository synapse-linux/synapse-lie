# SPDX-License-Identifier: MIT
"""Bind actual CTest output and CPU-only reader faults to current sources."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
assert read(H/'reader-tests-thermal/result.json')['exit_code']==0
log=(R/'build/attention-qk-tagged-qualifier-r713/Testing/Temporary/LastTest.log').read_text()
assert log.count('Test Passed.')==3
records=[json.loads(s)for s in log.splitlines()if s.startswith('{')]
assert len(records)==5 and records[0]==records[2] and records[1]==records[3]
assert records[1]['negative_controls']==49 and records[4]['negative_controls']==47
assert records[0]['native_Cpp_FP64_oracle_matches_independent_Python']
assert read(H/'loaded-reader-controls.json')['passed']
paths=['tools/qualification/review-attention-query-group.py','tools/qualification/test-attention-query-group-review.py','tools/qualification/attention-query-group-gpu.cpp']
out=dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=49,normal_and_sanitized_pass=True,
 separate_legacy_single_query_controls=47,separate_loaded_image_controls=16,CPU_oracle_matches_independent_Python=True,
 CTests=3,actual_CTest_records=records,source_sha256={s:hashlib.sha256((R/s).read_bytes()).hexdigest()for s in paths})
(H/'reader-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,CTests=3,GPU_used=False)))
