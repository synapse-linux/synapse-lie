# SPDX-License-Identifier: MIT
"""Count actual LDS-fragment issue/use distances; never infer dynamic latency."""
import collections,csv,json,re,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path.insert(0,str(R/'tools/qualification'))
from amdgpu_function_isa import count_function,_INSTRUCTION
p=json.loads((H/'static-audit.json').read_bytes());image=R/p['image']['path']
def regs(text):
 out=[]
 for a,b,c in re.findall(r'v(?:\[(\d+):(\d+)\]|(\d+))',text):
  out+=list(range(int(a),int(b)+1))if a else[int(c)]
 return out
rows=[];result={}
for role in ['parent','candidate']:
 text=(H/(role+'-ISA.txt')).read_text();s=p['symbols'][role]
 proof=count_function(image,s,text);assert proof==p['resources'][role]['ISA']
 matches=list(_INSTRUCTION.finditer(text));last={};wmma=0;seen=set();samples=[]
 for index,m in enumerate(matches):
  op=m[1];line=m[0].split('//',1)[0].strip();args=line.split(None,1)[1]if ' 'in line or'\t'in line else''
  if op=='ds_load_b128':
   for reg in regs(args.split(',',1)[0]):last[reg]=(index,wmma)
  if op=='v_wmma_f32_16x16x16_f16':
   arg=args.split(',');assert len(arg)==4
   br=regs(arg[2]);assert len(br)==8 and all(r in last for r in br)
   definitions=tuple(last[r][0]for r in br)
   if definitions not in seen:
    seen.add(definitions);issue=max(last[r][0]for r in br)
    count=wmma-max(last[r][1]for r in br)
    row=dict(role=role,fragment=len(samples),last_LDS_issue_packet=issue,
      first_WMMA_consumer_packet=index,intervening_WMMA_packets=count)
    samples.append(row);rows.append(row)
   wmma+=1
 assert wmma==64 and len(samples)==32
 result[role]=dict(WMMA_packets=wmma,distinct_B_fragments=len(samples),
  intervening_WMMA_distribution=dict(sorted(collections.Counter(str(x['intervening_WMMA_packets'])for x in samples).items())),
  fragments_with_matrix_work_after_issue_before_use=sum(x['intervening_WMMA_packets']>0 for x in samples),
  used_VGPR=p['resources'][role]['metadata']['.vgpr_count'],
  LDS_bytes=p['resources'][role]['metadata']['.group_segment_fixed_size'],
  scratch_bytes=p['resources'][role]['metadata']['.private_segment_fixed_size'])
with(H/'LDS-fragment-issue-use.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
realized=result['candidate']['fragments_with_matrix_work_after_issue_before_use']>result['parent']['fragments_with_matrix_work_after_issue_before_use']
assert realized
out=dict(passed=True,static_pipeline_mechanism_changed=True,roles=result,
 static_ELF_extents_and_all_instruction_bytes_verified=True,
 physical_LDS_latency_or_stall_cycles_measured=False,occupancy_measured=False,
 numerical_GPU_qualified=False,operator_performance_measured=False,
 note='Linear static B-fragment issue/first-WMMA-use distance in the fully unrolled matrix body; not a CFG execution-frequency or hardware stall estimate.')
(H/'pipeline-audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
