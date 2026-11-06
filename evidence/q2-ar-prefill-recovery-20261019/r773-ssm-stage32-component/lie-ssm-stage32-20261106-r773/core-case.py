# SPDX-License-Identifier: MIT
"""Run the frozen complete operator in the keeper's owned process group."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root, index = Path(sys.argv[1]), int(sys.argv[2])
plan = json.loads((root / 'plan.json').read_text())
assert plan['cases'] == ['numerical'] and index == 0
case = root / 'numerical'
case.mkdir()
raw = (json.dumps(plan['child_plans']['numerical'], sort_keys=True, indent=2) + '\n').encode()
assert hashlib.sha256(raw).hexdigest() == plan['child_plan_sha256']['numerical']
(case / 'plan.json').write_bytes(raw)
images = case / 'loaded-images'
images.mkdir()
for role in ('parent', 'candidate'):
    shutil.copyfile(root / plan['case_image_files'][role], images / ('expected-' + role + '.hsaco'))
argv = plan['fixture_argv']['numerical']
assert argv == ['../fixture-numerical', '--qualify', 'arrays.bin.gz']
env = {key: value for key, value in os.environ.items() if not key.startswith('LIE_DIAG_')}
env['LIE_DIAG_CODEOBJECT_DIRECTORY'] = str(images)
with (case / 'fixture.jsonl').open('xb') as out, (case / 'fixture.stderr.log').open('xb') as err:
    child = subprocess.Popen(argv, cwd=case, env=env, stdout=out, stderr=err)
    timed_out = False
    try:
        child.wait(timeout=plan['case_seconds']['numerical'] - 10)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
(case / 'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,
    timed_out=timed_out, argv=argv)) + '\n')
raise SystemExit(124 if timed_out else child.returncode)
