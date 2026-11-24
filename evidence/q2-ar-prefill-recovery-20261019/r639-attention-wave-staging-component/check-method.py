# SPDX-License-Identifier: MIT
"""Exercise actual owned scope/stage/failure and fresh-admission readers on CPU."""
import json
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent
results=[]
for i,name in enumerate(('test-method.py','test-freeze.py')):
    argv=[sys.executable,'-B',str(H/name)]
    with(H/('method-'+str(i)+'.log')).open('x')as log:
        child=subprocess.run(argv,stdout=log,stderr=subprocess.STDOUT,timeout=120)
    results.append(dict(argv=argv,actual_exit_code=child.returncode))
    (H/'method-commands.json').write_text(json.dumps(results,indent=2)+'\n')
    if child.returncode:
        print((H/('method-'+str(i)+'.log')).read_text()[-6000:])
        raise SystemExit(child.returncode)
print(json.dumps(dict(passed=True,GPU_used=False,actual_method_tests=len(results))))
