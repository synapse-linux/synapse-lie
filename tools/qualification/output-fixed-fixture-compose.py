# SPDX-License-Identifier: MIT
"""Reuse the complete output oracles; change only entry/graph ABI and conditioning."""
import ast
import hashlib
import json
from pathlib import Path


def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def compose(source):
    old='''  const auto entry = arm ? lie_qualify_output_q8_buffer32 : lie_qualify_output_q8_native64;
  require(arm < 2 && entry(w, x, y, rows, M, K, stream), "Q8 output binding refused");'''
    new='''  constexpr unsigned variants[2] = {LIE_OUTPUT_CONTROL_VARIANT,LIE_OUTPUT_CANDIDATE_VARIANT};
  require(arm < 2, "Invalid output arm");
  const unsigned variant = rows == 2048 ? variants[arm] : 0;
  require(lie_qualify_output_fixed(w,x,y,rows,M,K,variant,stream), "Fixed output binding refused");'''
    edits=[('#include "output-q8-address-probe.h"','#include "output-fixed-probe.h"'),
           ('#include "output-q8-address-graph.h"','#include "output-fixed-graph.h"'),
           ('#include "output-q8-address-symbols.h"','#include "output-fixed-symbols.h"'),(old,new),
           ('const char *names[2] = {LIE_OUTPUT_NATIVE_SYMBOL, LIE_OUTPUT_BUFFER_SYMBOL};',
            '''const char *names[2] = {LIE_OUTPUT_NATIVE_SYMBOL, LIE_OUTPUT_BUFFER_SYMBOL};
  constexpr unsigned variants[2] = {LIE_OUTPUT_CONTROL_VARIANT,LIE_OUTPUT_CANDIDATE_VARIANT};
  const unsigned argument_count[2] = {variants[0] ? 3u : 12u,variants[1] ? 3u : 12u};'''),
           ('lie_output_q8_graph_node(&bindings[j], p.kernelParams, 12, grid, block, p.sharedMemBytes)',
            'lie_output_fixed_graph_node(&bindings[j], p.kernelParams, argument_count[arm], grid, block, p.sharedMemBytes, variants[arm])'),
           ('for (unsigned arg = 0; arg < 12; ++arg)',
            'for (unsigned arg = 0; arg < argument_count[timing_arm < 0 ? ids[i] : unsigned(timing_arm)]; ++arg)'),
           ('for (unsigned condition = 0; condition < 8; ++condition)',
            '''usleep(500000); // Equal idle, outside both event intervals.
        for (unsigned condition = 0; condition < 64; ++condition)'''),
           ('\\"conditioning_calls\\":24','\\"conditioning_calls\\":192'),
           ('plain-output-q8-buffer32','plain-output-fixed-shape')]
    changed=source
    for old,new in edits:
        assert changed.count(old)==1 and new not in changed,'Fixture anchor changed: '+old
        changed=changed.replace(old,new,1)
    reverse=changed
    for old,new in reversed(edits):
        assert reverse.count(new)==1
        reverse=reverse.replace(new,old,1)
    assert reverse==source
    return changed,dict(source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        reverse_projection_exact=True,reversible_edits=len(edits),
        numerical_oracle_archive_and_complete_output_loops_unchanged=True,
        changed_scope='entry/graph ABI,64 three-bank conditioning replays and equal500ms idle outside events')


if __name__=='__main__':
    import sys
    source,target=map(Path,sys.argv[1:])
    body,proof=compose(source.read_text());target.write_text(body)
    target.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
