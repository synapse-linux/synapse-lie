#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unchanged native full-chain numerical/graph/image oracle for new ownership."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback

spec=importlib.util.spec_from_file_location('native_chain_oracle',Path(__file__).with_name('review-hc-register-chain.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

def check(root,expected_sha):
    return base.check(root,expected_sha,
      component_schema='synapse-lie.hc-native-chain-component.v1',
      operator_name='hc-native-chain')

if __name__=='__main__':
    base.need(len(sys.argv)==3,'Expected run directory and plan SHA')
    try:result=check(sys.argv[1],sys.argv[2])
    except BaseException as error:result=dict(passed=False,error=repr(error),traceback=traceback.format_exc())
    Path(sys.argv[1],'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='array_sha256'}),flush=True)
    raise SystemExit(0 if result['passed']else 1)
