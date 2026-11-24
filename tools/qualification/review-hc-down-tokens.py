#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full F32/F16 and actual-graph review for native/matched HC token-width arms."""
import argparse
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('hc_review', Path(__file__).with_name('review-hc-down-chain.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
PREFIX = '_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelI'
SUFFIX = 'EEEvPKtS5_PfiiiiiP6__halff'
NATIVE = PREFIX + 'Li64ELi32ELi16ELi16ELi256ELi1' + SUFFIX
MATCHED = PREFIX + 'Li64ELi32ELi16ELi16ELi128ELi1' + SUFFIX
CANDIDATE = PREFIX + 'Li64ELi64ELi16ELi32ELi128ELi1' + SUFFIX


def graph_check(logs, reference):
    assert reference in ('native', 'matched')
    names = (NATIVE if reference == 'native' else MATCHED, CANDIDATE)
    return base.publication_graph_check(logs, names, ((5, 64, 1), (5, 32, 1)))


def check(root, expected_sha, reference):
    assert reference in ('native', 'matched')
    return base.check(root, expected_sha,
                      schema='synapse-lie.hc-down-tokens-' + reference + '-component.v1',
                      parent_kernels=1,
                      graph_validator=lambda logs: graph_check(logs, reference))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--reference', choices=('native', 'matched'), required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.root, args.plan_sha256, args.reference)
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2)
            out.write('\n')
    print(json.dumps(result))
