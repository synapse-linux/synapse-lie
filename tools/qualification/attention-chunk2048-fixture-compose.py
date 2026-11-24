# SPDX-License-Identifier: MIT
"""Retain the complete attention oracle and add full-chunk graph witnesses."""
import hashlib,json
from pathlib import Path
import sys

PARENT_SHA256='e838d60f4d9f0bfc5649221fce790d5949f2f980405bcb05c51ffa8597b73bb5'


def compose(source):
    assert hashlib.sha256(source).hexdigest()==PARENT_SHA256
    edits=[
      ('#include "attention-query-group.h"', '#define LIE_ATTN_QK_TAGGED_FIXTURE 1\n#include "attention-chunk2048.h"\n#include "attention-query-group.h"'),
      ('constexpr const char *CandidateStem="WmmaQkTaggedAttentionKernel";', 'constexpr const char *CandidateStem="WmmaTaggedChunk2048Kernel";'),
      (' require(v.size()==23,"Case inventory differs");return v;',
       ' for(uint32_t start:{6144u,129024u})\n  for(unsigned change=0;change<3;++change)add(2048,start,2,512,true,true);\n require(v.size()==29,"Case inventory differs");return v;'),
      (' if(!s.timed){std::vector<uint32_t>v(s.n);', ' if(!s.timed&&s.n!=2048){std::vector<uint32_t>v(s.n);'),
      (' if(width==1)return lie_diag_attention_qk_tagged_submit(&v,stream);', ' if(width==1)return lie_diag_attention_chunk2048_submit(&v,stream);'),
      (' return lie_hip_qwen_attention_wmma(v.q,v.gate,v.k,v.v,v.mask,v.mask_words,v.out,\n   v.rows,v.start_pos,24,2,256,4,stream,v.last_only,nullptr)?0:-1;',
       ' return lie_diag_attention_qk_tagged_submit(&v,stream);'),
      (' const std::string stem=WaveStaging&&width==1?CandidateStem:"WmmaCausalAttentionKernel";',
       ' const std::string stem=width==1&&v.rows==2048&&!v.last_only?CandidateStem:"WmmaQkTaggedAttentionKernel";'),
      ('uint32_t n=23;raw(file,&n,4);auto all=specs();', 'uint32_t n=29;raw(file,&n,4);auto all=specs();'),
      ('if(i==12){run_group(file,root,{all[12],all[13],all[14]},stream,cleanup,records);i=14;}',
       'if(i==12||i==23||i==26){run_group(file,root,{all[i],all[i+1],all[i+2]},stream,cleanup,records);i+=2;}'),
      ('complete&&records==23&&cleanup&&closed&&captured', 'complete&&records==29&&cleanup&&closed&&captured'),
      ('\\"operator\\":\\"attention-qk-compact-tag\\",\\"records\\":23,\\"graph_replays\\":3',
       '\\"operator\\":\\"attention-tagged-chunk2048\\",\\"records\\":29,\\"graph_replays\\":9'),
    ]
    before=source.decode();out=before
    for old,new in edits:
        assert out.count(old)==1,old
        out=out.replace(old,new,1)
    restored=out
    for old,new in reversed(edits):
        assert restored.count(new)==1,new
        restored=restored.replace(new,old,1)
    assert restored==before
    return out,edits


if __name__=='__main__':
    source,destination=map(Path,sys.argv[1:]);text,edits=compose(source.read_bytes())
    destination.mkdir(exist_ok=True,parents=True)
    (destination/'attention-chunk2048-gpu.cpp').write_text(text)
    (destination/'fixture-composition.json').write_text(json.dumps(dict(passed=True,
      source_sha256=PARENT_SHA256,source_reversible=True,original23_cases_retained=True,
      added_full_chunk_graph_cases=6,original_oracle_bounds_retained=True,
      original_timing_protocol_retained=True,edits=[dict(before=a,after=b)for a,b in edits],GPU_used=False),indent=2)+'\n')
