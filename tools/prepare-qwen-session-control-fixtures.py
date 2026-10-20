#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extract retained/native session control bindings for CPU recording oracles."""
import argparse
import json
from pathlib import Path
parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
edits = json.loads((root / 'adapters/gufo-state/qwen-session-control-owned-edits.json').read_text())['edits']
edit = next(e for e in edits if e['path'].endswith('engine.cpp'))
def function(source, signature):
    start = source.index(signature)
    at = source.index('{', start) + 1
    depth = 1
    while depth:
        depth += (source[at] == '{') - (source[at] == '}')
        at += 1
    return source[start:at]
args.output.mkdir(parents=True, exist_ok=True)
reference = [function(edit['old'], sig).replace('Session::', 'Reference::') for sig in
             ['void Session::Reset()', 'bool Session::Feed(', 'bool Session::Sync(', 'bool Session::Evaluate(']]
# The DS4 phase boundary deliberately differs from the retained Gufo prompt
# path: the embedded predictor stays cold throughout prefill. Preserve the
# rest of the original recording oracle while reflecting that one policy.
old_guard = 'if (MtpEnabled() && !tokens_.empty() &&'
assert reference[1].count(old_guard) == 1
reference[1] = reference[1].replace(old_guard,
                                    'if (MtpEnabled() && !prefill && !tokens_.empty() &&')
candidate = [function(edit['new'], sig) for sig in
             ['void Session::Reset()', 'bool Session::Sync(', 'bool Session::Evaluate(']]
bridge = function(edit['new'], 'struct Session::LieControl') + ';\n'
(args.output / 'qwen_control_reference.inc').write_text('// SPDX-License-Identifier: MIT\n' + '\n\n'.join(reference) + '\n')
(args.output / 'qwen_control_candidate.inc').write_text('// SPDX-License-Identifier: MIT\n' + bridge + '\n\n'.join(candidate) + '\n')
