# SPDX-License-Identifier: MIT
from pathlib import Path
import json,sqlite3,sys
p=Path(sys.argv[1]);out=Path(sys.argv[2]);d=json.loads((p/'profile-phases.json').read_text())
db=sqlite3.connect('file:'+str(p/'cuda-trace.sqlite')+'?mode=ro',uri=True);db.row_factory=sqlite3.Row
summary={'scope':'Thresholded OS runtime trace; recorded pread calls only, buffered I/O including page cache. Thread sums are not wall time or physical SSD bandwidth. CUDA/OS tracing overhead included.','phases':{}}
def union(ranges):
 merged=[]
 for lo,hi in sorted(ranges):
  if merged and lo<=merged[-1][1]:merged[-1][1]=max(hi,merged[-1][1])
  else:merged.append([lo,hi])
 return merged
for phase,lo,hi in [('prefill',d['start_ns'],d['first_logits_end_ns']),('decode',d['first_logits_end_ns'],d['last_logits_end_ns'])]:
 rows=[dict(r) for r in db.execute('select a.start,a.end,a.globalTid,a.returnValue,s.value name from OSRT_API a join StringIds s on s.id=a.nameId where a.start<? and a.end>? and s.value in ("pread","pread64") order by a.start',(hi,lo))]
 ranges=[(max(lo,r['start']),min(hi,r['end'])) for r in rows];reads=union(ranges)
 kernels=union([(max(lo,r[0]),min(hi,r[1])) for r in db.execute('select start,end from CUPTI_ACTIVITY_KIND_KERNEL where start<? and end>?',(hi,lo))])
 overlap=sum(max(0,min(b,y)-max(a,x)) for a,b in reads for x,y in kernels)
 peak=active=0
 for _,change in sorted([(a,1) for a,b in ranges]+[(b,-1) for a,b in ranges]):active+=change;peak=max(peak,active)
 summary['phases'][phase]={'elapsed_ns':hi-lo,'recorded_pread_calls':len(rows),'read_threads':len({r['globalTid'] for r in rows}),'peak_recorded_read_concurrency':peak,'sum_pread_ns':sum(b-a for a,b in ranges),'union_pread_ns':sum(b-a for a,b in reads),'pread_overlapping_kernel_ns':overlap,'pread_outside_kernel_ns':sum(b-a for a,b in reads)-overlap,'max_pread_ns':max((r['end']-r['start'] for r in rows),default=0)}
out.write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
