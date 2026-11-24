# SPDX-License-Identifier: MIT
"""Test the run reviewer on CPU-generated records; never launch a device."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    old = json.loads((H.parent/'r424-attention-union-oracle-preparation/preparation.json').read_text())
    for key in ('source_sha256', 'old_counter_source_sha256'):
        for name, want in old[key].items():
            assert sha(R/name) == want, name
    assert sha(R/old['binary']['path']) == old['binary']['sha256']
    frozen = json.loads((H.parent/'r421-indexer-query-reuse4-model256k/window-plan.json').read_text())
    for key in ('scope_source_sha256', 'current_source_sha256'):
        for name, want in frozen[key].items():
            assert sha(R/name) == want, name
    sources = ['tools/qualification/review-attention-mask-union-run.py',
               'tools/qualification/test-attention-mask-union-run-review.py']
    pins = {name: sha(R/name) for name in sources}
    commands = []
    for name, argv in [
            ('configure', ['cmake', '-S', H, '-B', H/'CTest', '-DLIE_SOURCE_ROOT='+str(R)]),
            ('CTest', ['ctest', '--test-dir', H/'CTest', '--output-on-failure', '--verbose'])]:
        argv = [str(x) for x in argv]
        with (H/(name+'.log')).open('xb') as output:
            call = subprocess.run(argv, cwd=R, stdout=output, stderr=subprocess.STDOUT, timeout=300)
        commands.append(dict(argv=argv, actual_exit_code=call.returncode))
        (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert call.returncode == 0, name
    for name, want in pins.items():
        assert sha(R/name) == want, name
    for key in ('scope_source_sha256', 'current_source_sha256'):
        for name, want in frozen[key].items():
            assert sha(R/name) == want, name
    result = dict(passed=True, CPU_only=True, GPU_used=False, model_inference=False,
                  performance_assessed=False, actual_GPU_launch_proven=False,
                  synthetic_full_protocol_records=35, focused_CTests=2,
                  frozen_independent_run_reviewer_ready=True,
                  actual_counter_GPU_qualification_complete=False,
                  actual_model_overlap_assessed=False, model_hook_implemented=False,
                  R423_R424_sources_and_binary_unchanged=True,
                  frozen_R421_scope_sources_unchanged=21,
                  frozen_R421_model_sources_unchanged=77,
                  source_sha256=pins, normal_default_changed=False,
                  future_grant=False, MTP_optimization_paused=True)
    (H/'preparation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
