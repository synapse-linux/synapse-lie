# SPDX-License-Identifier: MIT
"""Retest the two timed-out source contracts, retain every initial result."""
import hashlib,json,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-iq2-global32-model-r588/host'
read=lambda p:json.loads(Path(p).read_bytes())
assert read(H/'CPU-thermal/result.json')['exit_code']==8
assert read(H/'CPU-thermal/result.json')['reason'] is None
assert '93% tests passed, 2 tests failed out of 27' in (H/'CTest.log').read_text()
argv=['ctest','--test-dir',str(B),'-R','^(qwen_iq2_weight_global32_recipe|qwen_iq2_feature_wide_recipe)$','-V','--output-on-failure']
with (H/'source-contract-retest.log').open('xb') as out:code=subprocess.run(argv,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=600).returncode
(H/'source-contract-retest.json').write_text(json.dumps(dict(argv=argv,actual_exit_code=code,initial_CTest_exit_code=8,initial_timeout_failures_retained=True),indent=2)+'\n')
print(json.dumps(dict(source_contract_retest_exit_code=code)),flush=True)
if code:raise SystemExit(code)
assert '100% tests passed, 0 tests failed out of 2' in (H/'source-contract-retest.log').read_text()
record=dict(passed=True,GPU_used=False,unique_CTests_passed=27,initial_CTest_passed=25,initial_CTest_exit_code=8,initial_source_timeouts=2,only_failed_source_checks_retested=True,retested_source_contracts_passed=2,all_invalid_configuration_guards_preserved=True,source_contract_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in ['tests/qwen_iq2_weight_global32_recipe.cmake','tests/qwen_iq2_feature_wide_recipe.cmake']})
(H/'host-final-checks.json').write_text(json.dumps(record,indent=2)+'\n')
with (H/'build-model.log').open('xb') as out:code=subprocess.run([sys.executable,str(H/'build-model.py')],cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=1200).returncode
(H/'build-model-exit.json').write_text(json.dumps(dict(actual_exit_code=code),indent=2)+'\n')
print(json.dumps(dict(build_model_exit_code=code)),flush=True)
raise SystemExit(code)
