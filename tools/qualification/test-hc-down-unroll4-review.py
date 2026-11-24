# SPDX-License-Identifier: MIT
"""Run the retained real reader test with the new exact axis identifier."""
import argparse
import json
from pathlib import Path

H = Path(__file__).resolve().parent
SOURCE = H / 'test-hc-down-buffer-review.py'


def run(reader):
    source = SOURCE.read_text()
    old, new = 'original-F16-raw-buffer128-addressing', 'original-F16-K16-unroll4'
    assert source.count(old) == 1 and new not in source
    edited = source.replace(old, new)
    assert edited.replace(new, old) == source
    anchor = '        save(logs);result=r.check(root,digest)\n'
    assert edited.count(anchor) == 1
    extra = '''        assert result['payload_alignment']==256 and result['actual_graph_bank_alignment_verified']
        shifted=copy.deepcopy(logs)
        for row in shifted:
            if 'graph_bank' in row:
                for key in ('weights','input','activated','half'):row[key]+=32
            if 'graph_node' in row:row['arguments']=[value+32 for value in row['arguments']]
        assert r.graph_check(shifted,names)['explicit_arguments']==32
        save(shifted);reject(lambda:r.check(root,digest));save(logs)
'''
    edited = edited.replace(anchor, anchor + extra)
    scope = dict(__file__=str(SOURCE), __name__='hc_unroll4_reader_test')
    exec(compile(edited, str(SOURCE), 'exec'), scope)
    result = scope['run'](Path(reader))
    assert result['passed'] and result['real_inner_reader_exercised']
    return dict(**result, axis='original-F16-K16-unroll4',
                original_full_reader_test_reused=True, aligned_payload_scope_checked=True,
                consistent_misaligned_graph_rejected=True, GPU_numerics_claimed=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.reader)))
