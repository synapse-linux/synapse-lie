# SPDX-License-Identifier: MIT
"""A missing collected predecessor must stop before any remote operation."""
import ast
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fresh_normal_freeze',H/'freeze-build.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
before=(H/'masked-build-plan.json').exists();assert not before
with tempfile.TemporaryDirectory(prefix='lie-freeze-wait-')as temp:
    module.MINI=Path(temp)/'not-collected-original-Mini'
    output=io.StringIO()
    with (patch.object(module.subprocess,'run',side_effect=AssertionError('Remote operation before collection')),
          contextlib.redirect_stdout(output)):
        code=module.main()
    value=json.loads(output.getvalue())
    assert code==75 and value['state']=='WAITING_FOR_ORIGINAL_MINI_COLLECTION'
    assert value['admitted']is False and value['remote_action']is False
assert not(H/'masked-build-plan.json').exists()
source=ast.parse((H/'freeze-build.py').read_bytes())
strings=[n.value for n in ast.walk(source)if isinstance(n,ast.Constant)and isinstance(n.value,str)
         and "base=Path(PRIOR['remote_root'])" in n.value]
assert len(strings)==1
ast.parse(strings[0])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=dict(passed=True,CPU_only=True,remote_access=False,new_GPU_work=False,
    actual_waiting_path_exit_code=code,remote_calls_before_collection=0,
    no_frozen_plan_created=True,remote_probe_syntax_checked_not_executed=True,
    source_sha256={n:sha(H/n)for n in('freeze-build.py','predecessor.py','test-freeze-wait.py')},future_grant=False)
(H/'freeze-wait-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
