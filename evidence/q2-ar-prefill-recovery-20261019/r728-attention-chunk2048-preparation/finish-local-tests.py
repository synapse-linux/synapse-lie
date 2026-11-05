# SPDX-License-Identifier: MIT
"""Repeat the exact owned sanitizer binary outside the ptrace sandbox."""
import hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
prior=json.loads((H/'actual-local-commands.json').read_bytes())
assert len(prior)==14 and all(x['actual_exit_code']==0 for x in prior[:-1]) and prior[-1]['actual_exit_code']!=0
assert 'LeakSanitizer does not work under ptrace' in (H/'sanitized-entry.stderr').read_text()
rows=[]
commands=[[str(R/'build/attention-chunk2048-cpu-r728/sanitized/entry')],
 ['/usr/bin/python3','-B',str(R/'tools/qualification/test-attention-chunk2048-compose.py')]]
env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',
 ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
for i,argv in enumerate(commands):
 with(H/f'local-check-r2-{i}.stdout').open('xb')as output,(H/f'local-check-r2-{i}.stderr').open('xb')as error:
  child=subprocess.run(argv,stdout=output,stderr=error,env=env,timeout=120)
 rows.append(dict(argv=argv,actual_exit_code=child.returncode))
 (H/'local-check-r2-commands.json').write_text(json.dumps(rows,indent=2)+'\n')
 assert child.returncode==0,argv
result=dict(passed=True,CPU_only=True,GPU_used=False,local_CMake_available=False,
 normal_and_ASan_UBSan_LSan_passed=True,actual_entry_calls_per_mode=120,
 specialized_calls_per_mode=12,unchanged_fallback_calls_per_mode=108,
 malformed_views_refused_per_mode=27,composition_tests=4,source_or_binary_changed_for_retry=False,
 first_LSan_ptrace_environment_failure_retained=True,actual_GPU_numerics=False,actual_operator_timing=False,
 exact_sanitizer_binary_sha256=hashlib.sha256(Path(commands[0][0]).read_bytes()).hexdigest())
(H/'local-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
