# SPDX-License-Identifier: MIT
"""Compare both C17 builds against retained GPU input-bank bytes, not a shared RNG."""
import argparse,json,os,subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True)
p.add_argument('--normal',required=True);p.add_argument('--sanitize',required=True);a=p.parse_args()
reference=json.loads(a.reference.read_text());assert reference['passed']
for executable in [a.normal,a.sanitize]:
    result=subprocess.run([executable],capture_output=True,text=True,
        env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1'),timeout=60)
    assert result.returncode==0,(result.returncode,result.stderr)
    banks=[json.loads(x)for x in result.stdout.splitlines()];assert len(banks)==3
    for expected,actual in zip(reference['banks'],banks,strict=True):
        assert actual=={k:expected[k]for k in ['bank','weights_sha256','input_sha256']}
print(json.dumps(dict(passed=True,original_recorded_banks=3,builds=2,GPU_used=False)))
