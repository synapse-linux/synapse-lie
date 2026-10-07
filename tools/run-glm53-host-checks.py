#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Local .155 CPU checks, no GPU admission or original model forward."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/glm53-functional-r1'
OUT.mkdir(parents=True,exist_ok=True)
if (OUT/'host-commands.json').exists():
    raise SystemExit('Host evidence already exists; preserve it and use a new run directory')
commands=[]
env=os.environ|{'ASAN_OPTIONS':'detect_leaks=1:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1:print_stacktrace=1'}
for variant,extra in [('debug',[]),('sanitized',['-DLIE_SANITIZERS=ON'])]:
    build=ROOT/'.deps'/('glm53-build' if variant=='debug' else 'glm53-sanitized')
    for stage,command in [('configure',['cmake','-S',str(ROOT/'cmake/glm53'),'-B',str(build),'-DCMAKE_BUILD_TYPE=Debug',*extra]),
                          ('build',['cmake','--build',str(build),'-j2']),
                          ('ctest',['ctest','--test-dir',str(build),'--output-on-failure'])]:
        started=datetime.datetime.now(datetime.timezone.utc).isoformat()
        result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,timeout=120)
        tag=f'{variant}-{stage}'
        (OUT/(tag+'.stdout')).write_bytes(result.stdout); (OUT/(tag+'.stderr')).write_bytes(result.stderr)
        commands.append(dict(command=command,exit_code=result.returncode,started=started,
                             finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),log_prefix=tag))
        (OUT/'host-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        print(tag,result.returncode,flush=True)
        if result.returncode: raise SystemExit(result.returncode)
print('CPU checks complete; no GPU or model inference')
