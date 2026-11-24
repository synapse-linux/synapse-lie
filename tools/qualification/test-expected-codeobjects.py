#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only whole-image/function binding controls on actual qualifier images."""
import argparse
import copy
import json
from pathlib import Path
import tempfile

from hip_codeobjects import verify_expected_codeobjects


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    spec=json.loads(args.contract.read_text())
    args.output.mkdir(exist_ok=False)
    actual=verify_expected_codeobjects(spec['binary'],args.output/'valid',spec['roles'])
    assert set(actual)=={'parent','candidate'}
    faults=[]
    def reject(label,roles):
        try:verify_expected_codeobjects(spec['binary'],args.output/label,roles)
        except (ValueError,KeyError):faults.append(label)
        else:raise AssertionError('Accepted '+label)
    bad=copy.deepcopy(spec['roles']);bad['candidate']['path']=spec['stale_candidate_path'];reject('stale-whole-image-same-instructions',bad)
    bad=copy.deepcopy(spec['roles']);bad['candidate']['function_sha256']='0'*64;reject('wrong-function-hash',bad)
    bad=copy.deepcopy(spec['roles']);bad['candidate']['symbol']='_Zmissing_function';reject('wrong-symbol',bad)
    bad=copy.deepcopy(spec['roles']);bad['candidate']['path']=bad['parent']['path'];reject('wrong-role-image',bad)
    bad=copy.deepcopy(spec['roles']);bad['candidate']['unknown']=True;reject('unknown-contract-key',bad)
    reject('missing-roles',{})
    with tempfile.TemporaryDirectory(prefix='image-fault-',dir=args.output)as tmp:
        tmp=Path(tmp);raw=Path(spec['roles']['candidate']['path']).read_bytes()
        for label,data in [('one-bit-image-corruption',raw[:-1]+bytes([raw[-1]^1])),('prefix-only',raw[:-64])]:
            path=tmp/(label+'.hsaco');path.write_bytes(data)
            bad=copy.deepcopy(spec['roles']);bad['candidate']['path']=str(path);reject(label,bad)
    result=dict(passed=True,CPU_only=True,GPU_used=False,actual_qualifier_images=True,negative_controls=faults,actual_whole_image_binding=actual)
    (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,negative_controls=len(faults),GPU_used=False)))


if __name__=='__main__':
    main()
