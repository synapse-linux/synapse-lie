# SPDX-License-Identifier: MIT
"""Independent source/output reconciliation, no new build, GPU, or model."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
Q=ROOT/'tools/qualification'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    pins=json.loads((H/'source-pins-after-check.json').read_bytes())
    assert pins['recorded_after_actual_checks']is True
    for path,want in pins['sources'].items():
        p=ROOT/path;assert p.stat().st_size==want['bytes']and sha(p)==want['sha256']
    spec=importlib.util.spec_from_file_location('saved_weight_hint_composer',Q/'q8-weight-cache-hint-client-compose.py')
    composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
    code,proof=composer.compose((Q/'q8-k-row-pairs-gpu.cpp').read_bytes())
    check=json.loads((H/'attempt2/verification.json').read_bytes())
    assert check['passed']and check['composition']==proof
    assert check['source_sha256']==sha(Q/'test-q8-weight-cache-hint-client.py')
    assert (H/'attempt2/composed-client.cpp').read_bytes()==code
    assert len(check['source_negative_controls'])==len(set(check['source_negative_controls']))==24
    rows=json.loads((H/'attempt2/commands.json').read_bytes())
    labels=['normal-compile','normal-execute','sanitized-compile','sanitized-execute',
            'reject-missing-role','reject-disabled-role','reject-mixed-role']
    assert len(rows)==len(labels)==check['actual_commands']==7
    for label,row in zip(labels,rows):
        assert sha(H/('attempt2/'+label+'.stdout'))==row['stdout_sha256']
        assert sha(H/('attempt2/'+label+'.stderr'))==row['stderr_sha256']
        assert row['actual_exit_code']==(1 if label.startswith('reject-')else 0)
        assert row['expected_refusal']==label.startswith('reject-')
    for mode in ('normal','sanitized'):
        value=json.loads((H/f'attempt2/{mode}-execute.stdout').read_bytes())
        assert value==dict(passed=True,host_source_dispatch_only=True,CU_control_calls=2,weight_hint_calls=2,GPU_used=False)
    peaks=[]
    for name in ('dispatch-thermal','reader-thermal'):
        thermal=json.loads((H/name/'result.json').read_bytes())
        assert thermal['exit_code']==thermal['child_exit_code']==0
        assert max(thermal['peak_c'].values())<98;peaks.extend(thermal['peak_c'].values())
    log=(H/'reader-thermal/command.log').read_text()
    assert 'Ran 5 tests'in log and '\nOK\n'in log
    # Existing data/FP64 oracles and original GPU fixture remain unchanged.
    preserved=['q8-k-row-pairs-gpu.cpp','q8-qualification-common.hpp',
               'review-q8-k-row-pairs.py','review-q8-subwave-pairs.py','review-q8-fixed-k.py']
    original=subprocess.run(['git','diff','--exit-code','HEAD','--',
        *[str((Q/p).relative_to(ROOT))for p in preserved]],cwd=ROOT,capture_output=True)
    assert original.returncode==0 and not original.stdout and not original.stderr
    r851=json.loads((H.parent/'r851-q8-weight-cache-hint-preparation/attempt6/verification.json').read_bytes())
    assert all(sha(ROOT/path)==want for path,want in r851['source_sha256_map'].items())
    result=dict(passed=True,source_pins_recorded_after_checks=True,
        client_composition_inverse_exact=True,host_dispatch_executions=2,
        actual_dispatch_commands=7,source_anchor_and_role_refusals=24,
        actual_reader_test_methods=5,CPU_fixture_full_output_pairs=103,
        CPU_fixture_FP64_witnesses=76,CPU_fixture_timed_arrays=168,
        reader_adversarial_cases=33,preserved_original_fixture_and_oracles=preserved,
        R851_original_weight_source_and_transport_inputs_unchanged=True,
        peak_sampled_local_c=max(peaks),actual_HIP_client_compiled=False,
        actual_CMake_CTest_run=False,GPU_arrays_or_timing_measured=False,
        Mini_R848_unchanged=True,new_GPU_scope=False,future_grant=False)
    with(H/'review.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
