# SPDX-License-Identifier: MIT
"""Independent table arithmetic, phase inventory and selected source-byte proof."""
import collections,csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
j=json.loads((H/'intake.json').read_text());p=json.loads((H/'hc-down-byte-price.json').read_text())
sha=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
assert j['passed']and j['CPU_only']and not j['GPU_used']and j['new_model_requests']==0
assert len(j['kernels'])==194 and len(j['families'])==58 and j['unclassified_ns']==0
assert j['all_trace_rows_accounted']and p['source_intake_sha256']==sha(H/'intake.json')
for name,key in [('kernels.csv','kernels'),('families.csv','families')]:
 rows=list(csv.DictReader((H/name).open()));assert len(rows)==len(j[key])
 for a,b in zip(rows,j[key]):
  for k in a:
   if isinstance(b[k],(float,int)):assert float(a[k])==float(b[k])
   else:assert a[k]==b[k]
for phase in j['phases']:
 arm,which=phase['arm'],phase['phase'];items=[x for x in j['kernels']if(x['arm'],x['phase'])==(arm,which)]
 groups=[x for x in j['families']if(x['arm'],x['phase'])==(arm,which)]
 total=phase['phase_totals']['kernel_ns'];div=phase['divisor']
 assert abs(sum(x['ms_per_unit']for x in items)*div*1e6-total)<0.01
 assert abs(sum(x['ms_per_unit']for x in groups)*div*1e6-total)<0.01
 assert abs(sum(x['share_percent']for x in groups)-100)<1e-9
 assert abs(sum(x['share_percent']for x in items)-100)<1e-9
 assert sum(x['calls']for x in items)==sum(x['calls_per_unit']for x in groups)*div
 assert div==(4 if which=='prefill'else 1)
 f=R/phase['source_trace'];assert sha(f)==phase['source_sha256']
 if which=='decode':
  for token,count in [('::EmbedKernel(',1),('RouterTopK',48),('GdnKernel',36),('::AttentionKernel(',12)]:
   candidates=[x for x in items if token in x['name']]
   assert sum(x['calls']for x in candidates)==count,(token,candidates)
# Independently enumerate original source-row replication for every CTA.
W,X=320*10240*2,2048*10240*2
native=sum(64*10240*2+32*10240*2 for _m in range(0,320,64)for _t in range(0,2048,32))
wide=sum(64*10240*2+64*10240*2 for _m in range(0,320,64)for _t in range(0,2048,64))
assert native==p['current_source_operand_bytes']==W*64+X*5==629145600
assert wide==p['proposed_source_operand_bytes']==W*32+X*5==419430400
assert not p['physical_DRAM_transactions_measured']and not p['bandwidth_ceiling_measured']
record=dict(passed=True,CPU_only=True,GPU_used=False,new_model_requests=0,kernel_rows=194,family_rows=58,
 all_raw_trace_hashes_and_phase_time_sums_verified=True,actual_one_step_decode_divisor_independently_verified=True,
 source_HC_bytes_independently_enumerated=True,other_family_byte_pricing_complete=False,
 no_physical_bandwidth_verdict=True,source_sha256={str(x.relative_to(R)):sha(x)for x in [H/'analyze.py',H/'price-hc-down.py',H/'intake.json',H/'hc-down-byte-price.json',H/'families.csv',H/'kernels.csv']})
(H/'verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({k:v for k,v in record.items()if k!='source_sha256'}))
