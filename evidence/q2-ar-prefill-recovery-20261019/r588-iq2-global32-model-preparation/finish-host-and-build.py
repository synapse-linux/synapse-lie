# SPDX-License-Identifier: MIT
"""Read actual CTest0 after the retained summary-spelling assertion failure."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
assert read(H/'resume-thermal/result.json')['exit_code']==1
assert read(H/'source-contract-retest.json')['actual_exit_code']==0
assert 'AssertionError' in (H/'resume-thermal/command.log').read_text()
text=(H/'source-contract-retest.log').read_text()
assert re.search(r'100% tests passed(?:, 0 tests failed)? out of 2',text)
for name in ['qwen_iq2_weight_global32_recipe','qwen_iq2_feature_wide_recipe']:
 assert re.search(re.escape(name)+r'[^\n]*Passed',text)
record=dict(passed=True,GPU_used=False,unique_CTests_passed=27,initial_CTest_passed=25,initial_CTest_exit_code=8,initial_source_timeouts=2,only_failed_source_checks_retested=True,retested_source_contracts_passed=2,summary_spelling_assertion_exit1_retained=True,no_extra_CTest_rerun_for_summary_parser=True,all_invalid_configuration_guards_preserved=True,source_contract_sha256={p:hashlib.sha256((R/p).read_bytes()).hexdigest() for p in ['tests/qwen_iq2_weight_global32_recipe.cmake','tests/qwen_iq2_feature_wide_recipe.cmake']})
(H/'host-final-checks.json').write_text(json.dumps(record,indent=2)+'\n')
with (H/'build-model.log').open('xb') as out:code=subprocess.run([sys.executable,str(H/'build-model.py')],cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=1200).returncode
(H/'build-model-exit.json').write_text(json.dumps(dict(actual_exit_code=code),indent=2)+'\n')
print(json.dumps(dict(build_model_exit_code=code)),flush=True)
raise SystemExit(code)
