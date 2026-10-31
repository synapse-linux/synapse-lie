# SPDX-License-Identifier: MIT
"""Check actual current artifacts, source pricing and diagnostic-only publication."""
import hashlib,json,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-receipt.json');a=read(H/'intake.json');assert b['passed']and a['passed']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for n,w in b['original_link_inputs_sha256'].items():assert sha(n)==w,n
for pin in b['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
binary=R/b['binary']['path'];assert sha(binary)==b['binary']['sha256']
with binary.open('rb')as f:fatbin=ELFFile(f).get_section_by_name('.hip_fatbin').data()
assert hashlib.sha256(fatbin).hexdigest()==b['hip_fatbin']['sha256']and len(fatbin)==b['hip_fatbin']['bytes']
assert read(H/'preparation-thermal/result.json')['exit_code']==0
commands=read(H/'commands.json');assert all(x['actual_exit_code']==0 for x in commands)
assert sum(x['label'].startswith('compile-')for x in commands)==2
test=(R/'build/current-route-capture-r669/Testing/Temporary/LastTest.log').read_text()
assert test.count('Test Passed.')==4
assert 'actual_wrapper_events'in test and '48'in test
assert 'route_capture_independent_sanitized'in test
assert (H/'RouteHints-disassembly.txt').read_text().count('<__wrap_lie_qwen_route_prepare>')==1
assert a['fixed_path_source_pricing']['down_and_up_weight_bytes_per_diagnostic_step']==1271398400
assert a['fixed_path_source_pricing']['separate_SiLU_F32_input_plus_output_bytes_per_step']==248320
assert a['historical_route_envelope']['is_current_workload_evidence']is False
assert sha(R/a['historical_route_envelope']['path'])==a['historical_route_envelope']['sha256']
before=json.loads(subprocess.check_output(['git','show','b78db0ffd:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
c=read(E/'CURRENT.json')
for k in ['latest_release','latest_actual_release','latest_remote_window','active_gpu_window','runtime','active_runtime','selected']:
    assert c.get(k)==before.get(k),k
assert not c['goal_complete']and not c['goal_achieved']and not c['owned_gpu_work_remaining']
record=read(R/'docs/development/validation/qwen-current-fixed-path-route-intake-2026-10-31.json')
assert record['actual_current_route_metadata_captured']is False and record['performance_assessed']is False
assert record['binary']==b['binary']and record['hip_fatbin']==b['hip_fatbin']
result=dict(passed=True,CPU_only=True,GPU_used=False,all_source_and_link_input_hashes_verified=True,
    original_normal_bench_server_captured_unchanged=True,complete_numerical_fatbin_exact=True,
    four_focused_CPU_sanitizer_tests_passed=True,source_pricing_checked=True,
    no_historical_histogram_relabelled_current=True,actual_current_capture_still_open=True,
    latest_actual_release_unchanged=True,normal_default_changed=False,goal_complete=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
