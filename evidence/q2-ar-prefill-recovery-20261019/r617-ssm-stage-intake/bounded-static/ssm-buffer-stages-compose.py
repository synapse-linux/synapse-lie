# SPDX-License-Identifier: MIT
"""Add private issued-work markers by reversible edits to the canonical body."""
import hashlib,json
from pathlib import Path

def compose(raw):
    source=raw.decode();text=source
    edits=[
      ('  fetch_stage(0);',
       '  SsmBufferStageMark(stamps,0,diagnostic_grid_x);\n  fetch_stage(0);\n  SsmBufferStageMark(stamps,1,diagnostic_grid_x);'),
      ('    commit_stage(kb0);\n    __syncthreads();',
       '    if(kb0==sample_kb32) SsmBufferStageMark(stamps,2,diagnostic_grid_x);\n    commit_stage(kb0);\n    __syncthreads();\n    if(kb0==sample_kb32) SsmBufferStageMark(stamps,3,diagnostic_grid_x);'),
      ('    __builtin_amdgcn_sched_barrier(0);\n#endif\n#pragma unroll\n    for (int kb = 0; kb < BK; ++kb)',
       '    __builtin_amdgcn_sched_barrier(0);\n#endif\n    if(kb0==sample_kb32) SsmBufferStageMark(stamps,4,diagnostic_grid_x);\n#pragma unroll\n    for (int kb = 0; kb < BK; ++kb)'),
      ('    __syncthreads();\n  }\n\n#ifdef LIE_QWEN_SSM_STAGE_MARK',
       '    __syncthreads();\n    if(kb0==sample_kb32) SsmBufferStageMark(stamps,5,diagnostic_grid_x);\n  }\n  SsmBufferStageMark(stamps,6,diagnostic_grid_x);\n\n#ifdef LIE_QWEN_SSM_STAGE_MARK'),
      ('#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(2);',
       '  SsmBufferStageMark(stamps,7,diagnostic_grid_x);\n#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(2);')]
    for old,new in edits:
        assert text.count(old)==1,'Canonical stage anchor changed'
        text=text.replace(old,new,1)
    reverse=text
    for old,new in reversed(edits):
        assert reverse.count(new)==1
        reverse=reverse.replace(new,old,1)
    assert reverse==source
    assert text.count('SsmBufferStageMark(stamps,')==8
    return text.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_edits=5,marks=8,sampled_K64_stage=20,K32_start=40,
        canonical_body_unchanged=True,reverse_projection_exact=True,
        no_guard_removed=True,no_persistent_numerical_copy=True)

if __name__=='__main__':
    import sys
    source,out=map(Path,sys.argv[1:]);body,proof=compose(source.read_bytes())
    out.write_bytes(body);out.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
