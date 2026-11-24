#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full typed HC arrays and actual10/4-argument graph review; no model/GPU."""
import argparse
import importlib.util
import json
from pathlib import Path
spec=importlib.util.spec_from_file_location('hc_review',Path(__file__).with_name('review-hc-down-chain.py'))
base=importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
NATIVE='_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff'
CANDIDATE='_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half'
ROWS=[96,97,127,128,1023,1024,2047,2048,2049]+[2048]*6

def graph_check(logs):
 return base.publication_graph_check(logs,(NATIVE,CANDIDATE),((5,64,1),(5,64,1)),candidate_four_pointer=True)

def check(root,expected_sha):
 return base.check(root,expected_sha,schema='synapse-lie.hc-down-fixed-surface-component.v1',parent_kernels=1,graph_validator=graph_check)

if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--root',type=Path,required=True)
 parser.add_argument('--plan-sha256',required=True)
 parser.add_argument('--output',type=Path)
 args=parser.parse_args()
 result=check(args.root,args.plan_sha256)
 if args.output:
  with args.output.open('x')as out:json.dump(result,out,indent=2);out.write('\n')
 print(json.dumps(result))
