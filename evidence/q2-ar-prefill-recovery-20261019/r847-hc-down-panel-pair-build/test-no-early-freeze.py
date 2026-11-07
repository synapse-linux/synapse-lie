# SPDX-License-Identifier: MIT
"""Verify the actual unfinished R843 cannot freeze/admit a successor build."""
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
PARENT = H.parent/'r843-indexer-word-model256k'


def main():
    assert not (PARENT/'completion-result.json').exists(), 'This one-time live negative is no longer applicable'
    assert not (H/'masked-build-plan.json').exists()
    snapshot = sorted(PARENT.glob('status-*.json'))[-1]
    status = json.loads(snapshot.read_bytes())
    live = json.loads(status['stdout'])
    assert status['actual_exit_code'] == 0 and live['keeper_live'] and not live['released']
    spec = importlib.util.spec_from_file_location('hc_pending_freeze',H/'freeze-build.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def no_remote(*args, **kwargs):
        calls.append(args)
        raise AssertionError('Pending predecessor reached a remote command')

    module.subprocess.run = no_remote
    try:
        module.main()
    except FileNotFoundError as error:
        assert Path(error.filename) == PARENT/'completion-result.json'
        refusal = repr(error)
    else:
        raise AssertionError('Unfinished actual R843 predecessor accepted')
    assert not calls and not (H/'masked-build-plan.json').exists()
    result = dict(passed=True,CPU_only=True,actual_unfinished_predecessor_refused=True,
        observed_exception=refusal,remote_commands_attempted=0,model_or_GPU_work_started=False,
        frozen_plan_created=False,
        freeze_source_sha256=hashlib.sha256((H/'freeze-build.py').read_bytes()).hexdigest(),
        live_observation_path=str(snapshot),live_observation_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        live_observation_at=live['at'],future_grant=False)
    with (H/'no-early-freeze-check.json').open('x') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
