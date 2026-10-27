#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Strict current-view mixer-only contract over the complete saved-chain reader."""
import importlib.util
import json
from pathlib import Path
import sys

spec=importlib.util.spec_from_file_location('hc_saved_view_chain',
    Path(__file__).with_name('review-hc-q8-register-even.py'))
saved=importlib.util.module_from_spec(spec);spec.loader.exec_module(saved)

def check(root,wanted):
    return saved.check(root,wanted,mixer_only=True)

if __name__=='__main__':
    root,wanted=Path(sys.argv[1]),sys.argv[2]
    result=dict(passed=False,plan_sha256=wanted)
    try:
        result.update(check(root,wanted),passed=True)
    except Exception as error:
        result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('array_sha256','FP64_witnesses')}))
    raise SystemExit(0 if result['passed'] else 1)
