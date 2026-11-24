# SPDX-License-Identifier: MIT
"""Private current-grid/LDS binding and eight issued-work timestamps."""
import hashlib,importlib.util,json
from pathlib import Path
R=Path(__file__).resolve().parents[2]
s=importlib.util.spec_from_file_location('current_grid',Path(__file__).with_name('ssm-grid4-fixed-compose.py'))
grid=importlib.util.module_from_spec(s);s.loader.exec_module(grid)
COORD='  int r_block, t_block;\n  if constexpr(FixedGrid) {\n    static_assert(BM==256 && BN==128 && BK==2 && WM==8 && WN==1 &&\n        kRowGroup==1 && kSsmConv && !kHcMix && !kAttention);\n    const auto tile=lie_ssm_grid4_fixed_unchecked(blockIdx.x,blockIdx.y);\n    r_block=static_cast<int>(tile.feature)*BM;\n    t_block=static_cast<int>(tile.token)*BN;\n  } else {\n    const unsigned row_group=blockIdx.y/kRowGroup;\n    const unsigned within=(blockIdx.y%kRowGroup)*gridDim.x+blockIdx.x;\n    r_block=(row_group*kRowGroup+within%kRowGroup)*BM;\n    t_block=(within/kRowGroup)*BN;\n  }'
EDITS=[
 (grid.BEFORE,COORD),
 ('  fetch_stage(0);','  SsmCurrentStageMark(stamps,0,diagnostic_grid_x);\n  fetch_stage(0);\n  SsmCurrentStageMark(stamps,1,diagnostic_grid_x);'),
 ('  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {\n    commit_stage(kb0);',
  '  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {\n    if(kb0==40) SsmCurrentStageMark(stamps,2,diagnostic_grid_x);\n    commit_stage(kb0);'),
 ('    commit_stage(kb0);\n    __syncthreads();',
  '    commit_stage(kb0);\n    __syncthreads();\n    if(kb0==40) SsmCurrentStageMark(stamps,3,diagnostic_grid_x);'),
 ('    // Keeps the next stage\'s loads ahead of the matrix work:',
  '    if(kb0==40) SsmCurrentStageMark(stamps,4,diagnostic_grid_x);\n    // Keeps the next stage\'s loads ahead of the matrix work:'),
 ('    __syncthreads();\n  }\n\n#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(1);',
  '    __syncthreads();\n    if(kb0==40) SsmCurrentStageMark(stamps,5,diagnostic_grid_x);\n  }\n  SsmCurrentStageMark(stamps,6,diagnostic_grid_x);\n\n#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(1);'),
 ('#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(2);',
  '  SsmCurrentStageMark(stamps,7,diagnostic_grid_x);\n#ifdef LIE_QWEN_SSM_STAGE_MARK\n  LIE_QWEN_SSM_STAGE_MARK(2);')]
def compose(raw):
 text=raw.decode();old=text
 for a,b in EDITS:
  if text.count(a)!=1 or b in text:raise ValueError('Current SSM timestamp anchor changed')
  text=text.replace(a,b,1)
 reverse=text
 for a,b in reversed(EDITS):reverse=reverse.replace(b,a,1)
 assert reverse==old and text.count('SsmCurrentStageMark(stamps,')==8
 assert text.count('__syncthreads()')==old.count('__syncthreads()')
 return text.encode(),dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),reversible_edits=len(EDITS),
  marker_count=8,selected_K32_stage=40,reverse_projection_exact=True,
  numerical_values_or_order_changed=False,extra_CTA_barriers=False,
  numerical_GPU_qualified=False,instrumentation_perturbation_measured=False)
def host(raw):
 text=raw.decode();old=text;edits=[]
 for a,b in [('ssm_buffer_clock','ssm_current_clock'),('ssm-buffer-stage','ssm-current-stage'),('ssm_buffer_stage','ssm_current_stage'),('SsmBufferStage','SsmCurrentStage'),('LIE_SSM_BUFFER_STAGE','LIE_SSM_CURRENT_STAGE')]:
  if a not in text or b in text:raise ValueError('Current stage host binding changed:'+a)
  edits.append((a,b));text=text.replace(a,b)
 a='static constexpr unsigned kVariant=4;\nstatic constexpr const char *kVariantField="buffer_stages";'
 b='static constexpr unsigned kVariant=LIE_SSM_CURRENT_STAGE_MARKS;\nstatic constexpr const char *kVariantField="buffer_stages";'
 if text.count(a)!=1:raise ValueError('Current stage variant field changed')
 edits.append((a,b));text=text.replace(a,b,1)
 a='((N+127)/128)*64*8*(kBufferStages?4:3)';b='((N+127)/128)*64*8*LIE_SSM_CURRENT_STAGE_MARKS'
 if text.count(a)!=1:raise ValueError('Current stage storage extent changed')
 edits.append((a,b));text=text.replace(a,b,1)
 a='16*64*8*(kBufferStages?4:3)-1';b='16*64*8*(kBufferStages?LIE_SSM_CURRENT_STAGE_MARKS:3)-1'
 if text.count(a)!=1:raise ValueError('Current stage short-capacity refusal changed')
 edits.append((a,b));text=text.replace(a,b,1)
 reverse=text
 for a,b in reversed(edits):reverse=reverse.replace(b,a)
 assert reverse==old
 return text.encode()
if __name__=='__main__':
 import sys
 if sys.argv[1:2]==['--host']:
  src,dst=map(Path,sys.argv[2:]);dst.write_bytes(host(src.read_bytes()))
 else:
  src,dst=map(Path,sys.argv[1:]);out,proof=compose(src.read_bytes());dst.write_bytes(out)
  dst.with_suffix('.composition.json').write_text(json.dumps(proof,indent=2)+'\n')
