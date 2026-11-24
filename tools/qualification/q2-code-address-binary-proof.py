# SPDX-License-Identifier: MIT
"""Verify actual complete numerical images embedded in each new client."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--home',required=True,type=Path)
p.add_argument('--build',required=True,type=Path)
p.add_argument('--audit-dir',type=Path)
p.add_argument('--output',type=Path)
a=p.parse_args();home=a.home.resolve();build=a.build.resolve()
audit_dir=a.audit_dir.resolve()if a.audit_dir else home/'complete-ISA'
output=a.output.resolve()if a.output else home
if a.output:output.mkdir(exist_ok=False)
audit=json.loads((audit_dir/'audit.json').read_bytes())
assert audit['passed'] and audit['selected_functions_exact']==42
results={};binaries={}
for role in ('global32','buffer128'):
    contracts={}
    for name,key,image_key in [('parent','selected','original'),('candidate',role,role)]:
        resource=audit['resources'][key]
        contracts[name]=dict(path=str(ROOT/audit['images'][image_key]['path']),
            symbol=resource['symbol'],function_sha256=resource['ISA']['code_sha256'])
    binary=build/('lie-q2-code-'+role+'-qualify')
    results[role]=verify_expected_codeobjects(binary,output/(role+'-embedded-images'),contracts)
    binaries[role]=dict(path=str(binary.relative_to(ROOT)),
        sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),bytes=binary.stat().st_size)
result=dict(passed=True,GPU_used=False,actual_launch_verified=False,
    runtime_module_capture=False,complete_numerical_images_embedded=True,
    full_function_and_metadata_preservation_from_audit=True,clients=results,binaries=binaries,
    source_audit_sha256=hashlib.sha256((audit_dir/'audit.json').read_bytes()).hexdigest())
(output/'binary-embedding-proof.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,clients=2,complete_image_roles_verified=4,
    runtime_module_capture=False)))
