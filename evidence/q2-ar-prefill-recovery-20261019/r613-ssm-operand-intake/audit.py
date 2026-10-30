# SPDX-License-Identifier: MIT
"""Byte-bound SSM argument-read and operand-budget intake; no GPU execution."""
import hashlib,json,os,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
sys.path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import count_function,function_extent

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
a=read(E/'r609-ssm-q8-tap-cache-preparation/ISA-audit.json');parent=a['resources']['parent']
image=R/a['candidate_image']['path'];assert sha(image)==a['candidate_image']['sha256']
selected=E/'r606-selected-sustained-profile/selected-static-images/co01.hsaco'
assert sha(selected)=='72e1a01772744dc291891890be19ea99f578b33bdd9bd8d349d2cd8aea925512'
symbol=parent['symbol'];assert function_extent(image,symbol)[1:]==function_extent(selected,symbol)[1:]
text=(E/'r609-ssm-q8-tap-cache-preparation/parent-ISA.txt').read_text()
body=count_function(image,symbol,text);assert body['full_function_byte_coverage']
meta=parent['metadata'];args=meta['.args'];assert len(args)==12 and meta['.kernarg_segment_size']==160
assert [(x['.offset'],x['.size'])for x in args]==[(0,8),(8,8),(16,8),(24,8),(32,8),(40,8),(48,8),(56,8),(64,8),(72,8),(80,8),(88,72)]
asm=(E/'r606-selected-sustained-profile/selected-source-device.s').read_text()
descriptor=re.search(r'\.amdhsa_kernel\s+'+re.escape(symbol)+r'\s*\n(.*?)\.end_amdhsa_kernel',asm,re.S)
assert descriptor
for entry in ['.amdhsa_user_sgpr_count 2','.amdhsa_user_sgpr_kernarg_segment_ptr 1','.amdhsa_user_sgpr_dispatch_ptr 0','.amdhsa_user_sgpr_queue_ptr 0','.amdhsa_wavefront_size32 1','.amdhsa_kernarg_size 160']:
 assert re.search(re.escape(entry.split()[0])+r'\s+'+entry.split()[1]+r'\b',descriptor.group(1)),entry

def argument_reads(source):
 lines=source.splitlines();loads=[]
 pattern=re.compile(r'^\s*s_load_b(32|64|128|256|512)\s+s(?:\[\d+:\d+\]|\d+),\s*s\[0:1\],\s*(null|0x[0-9a-f]+|\d+)\s*(?://|$)')
 for index,line in enumerate(lines):
  if re.match(r'^\s*s_load_',line):
   match=pattern.match(line);assert match,'Unsupported scalar argument load'
   bits,offset=match.groups();offset=0 if offset=='null'else int(offset,0)
   loads.append(dict(line=index,offset=offset,bytes=int(bits)//8))
 assert len(loads)==2 and loads[0]['offset']==0 and loads[0]['bytes']==32
 assert loads[1]['offset']==72 and loads[1]['bytes']==16
 # Before the final argument load, s0/s1 may only appear as this load base.
 # An alias or clobber makes this narrowly scoped proof refuse the shader.
 for index,line in enumerate(lines[:loads[-1]['line']+1]):
  code=line.split('//')[0]
  regs=set(int(x)for x in re.findall(r'\bs(\d+)\b',code))
  for low,high in re.findall(r'\bs\[(\d+):(\d+)\]',code):regs.update(range(int(low),int(high)+1))
  if regs&{0,1}:assert index in {x['line']for x in loads},'Kernarg pointer alias/clobber not covered'
 read_bytes={i for x in loads for i in range(x['offset'],x['offset']+x['bytes'])}
 assert not(read_bytes&set(range(32,48))),'Runtime M/K is consumed'
 return dict(loads=loads,bytes_read=sorted(read_bytes),runtime_M_read=False,runtime_K_read=False)
proof=argument_reads(text)
first=next(line for line in text.splitlines()if re.match(r'^\s*s_load_',line))
second=next(line for line in text.splitlines()if re.match(r'^\s*s_load_',line)and '0x48'in line)
mutants=[('wrong-width',text.replace('s_load_b256','s_load_b512',1)),
 ('M-load',text.replace(second,second.replace('0x48','0x20'))),
 ('missing-load',text.replace(first,'')),
 ('unknown-base',text.replace(first,first.replace('s[0:1]','s[2:3]'))),
 ('dynamic-offset',text.replace(second,second.replace('0x48','s7'))),
 ('pointer-clobber',text.replace(second,' s_mov_b32 s0, 0\n'+second)),
 ('pointer-alias',text.replace(second,' s_mov_b64 s[4:5], s[0:1]\n'+second)),
 ('unknown-load',text.replace('s_load_b256','s_load_dwordx8',1))]
rejected=[]
for name,bad in mutants:
 try:argument_reads(bad)
 except AssertionError:rejected.append(name)
 else:raise AssertionError('Accepted '+name)
source=R/'kernels/hip/qwen_flash/f16_projection_body.inc';raw=source.read_text()
for line in ['const std::size_t m = kSsmConv ? 16384 : runtime_m;',
             'const std::size_t k = kSsmConv ? 2560 : runtime_k;']:
 assert line in raw
M,K,N=16384,2560,2048
weights=M*(K//32)*34;inputs=N*K*2
budgets=[]
for bn,threads in [(128,256),(256,512)]:
 bm,bk=256,2
 budgets.append(dict(BM=bm,BN=bn,BK=bk,threads=threads,waves=threads//32,
  CTAs=(M//bm)*(N//bn),unique_Q8_bytes=weights,unique_F16_input_bytes=inputs,
  Q8_lane_payload_bytes=weights*(N//bn),F16_input_lane_payload_bytes=inputs*(M//bm),
  A_half_panel_bytes=bm*bk*32*2,B_half_panel_bytes=bn*bk*32*2,
  matrix_LDS_bytes=(bm+bn)*bk*32*2,accumulator_F32_words_per_thread=128,
  coefficient_format='original F32',physical_DRAM_bytes_measured=False))
combined=[x['Q8_lane_payload_bytes']+x['F16_input_lane_payload_bytes']for x in budgets]
saved=(1-combined[1]/combined[0])*100
assert weights==44564480 and inputs==10485760
assert combined==[1384120320,1027604480]
assert [x['matrix_LDS_bytes']for x in budgets]==[49152,65536]
old=read(R/'docs/development/validation/qwen-ssm-token-reuse-2026-10-23.json')
full=read(R/'docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json')
assert old['passed']and old['review']['passed']and old['review']['timing']['improving_pairs']==0
assert full['fixture_exit']==0 and full['original_frozen_review_exit']==1 and full['post_release_read_only_CPU_analysis_passed']and full['post_release_CPU_analysis_exit']==0
result=dict(schema='lie.qwen.ssm-operand-intake.v1',passed=True,GPU_used=False,
 frozen_R612_sources_changed=False,source=dict(path=str(source.relative_to(R)),sha256=sha(source)),
 selected_image=dict(path=str(selected.relative_to(R)),sha256=sha(selected)),
 parent_native_code_exact_to_selected=True,function=body,kernarg_frame_bytes=160,
 argument_read_proof=proof,parser_negative_controls=rejected,
 redundant_M_K_specialization_rejected=True,batch_and_tail_dynamic=True,
 lane_payload_budgets=budgets,combined_lane_payload_reduction_percent=saved,
 historical_token_reuse_receipt=dict(path='docs/development/validation/qwen-ssm-token-reuse-2026-10-23.json',sha256=sha(R/'docs/development/validation/qwen-ssm-token-reuse-2026-10-23.json'),native_ms=old['review']['timing']['native_ms_per_call'],candidate_ms=old['review']['timing']['candidate_ms_per_call'],latency_increase_percent=old['review']['timing']['latency_delta_pct'],favorable_pairs=old['review']['timing']['improving_pairs'],current_buffer_path_qualified=False),
 historical_full_tokens_receipt=dict(path='docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json',sha256=sha(R/'docs/development/validation/qwen-ssm-full-token-component-2026-10-28.json'),latency_increase_percent=full['comparison']['latency_delta_percent'],frozen_review_exit=full['original_frozen_review_exit'],offline_corrected_review_retained=True,current_buffer_path_qualified=False),
 new_kernel_implemented=False,new_variant_admitted=False,new_GPU_request=False,
 instruction_payload_is_not_DRAM=True,occupancy_measured=False,performance_measured=False,
 decision='Do not add a redundant M/K-specialization variant: both dimensions are already constant and absent from machine argument reads. Native dynamic batch/tail support is separate. Historical token reuse/full-token negatives retain their original global-load controls; current-buffer adaptation would be materially different but needs a fresh numerical/ISA/resource plan after R612. No unchanged negative retry or speed estimate.',
 required_before_any_buffer_token_reuse='Do not bypass current guards. Adapt cooperative Q8 ownership to512threads/one block per thread,retain original codes/scales/K16 order/float4/history/tail,charge64KiB LDS/two transpose cohorts,bind complete native ISA and actual descriptor reservation,then full-array GPU/graph qualification and matched model PP2048/TG128. No physical bandwidth or occupancy claim from payload reduction.',
 active_GPU_scope='R612 only; poll driver session23745,do not stage or relaunch',selected='R584',MTP_paused=True,future_grant=False,goal_complete=False)
(H/'argument-source-lines.json').write_text(json.dumps(dict(source_sha256=sha(source),M_K_lines=[dict(line=i,text=line)for i,line in enumerate(raw.splitlines(),1)if 'const std::size_t m = kSsmConv' in line or 'const std::size_t k = kSsmConv' in line],descriptor=descriptor.group(0)),indent=2)+'\n')
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,M_K_already_constant=True,scalar_argument_loads=len(proof['loads']),negative_controls=len(rejected),candidate_not_added=True,lane_payload_reduction_percent=saved)))
