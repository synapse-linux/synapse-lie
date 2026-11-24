# SPDX-License-Identifier: MIT
"""Bind the final public documentation to the verified comparison metadata."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def main():
 d=read(H/'delivery.json');assert d['passed']and d['external_retirement_passed']
 r={}
 for mode,g in d['groups'].items():
  samples=[x for x in g['raw_samples']if not x['warmup']]
  arms={arm:{x['output_ID_sha256']for x in samples if x['arm']==arm}for arm in ('parent','original-f32')}
  r[mode]=dict(each_arm_output_reproducible=all(len(v)==1 for v in arms.values()),parent_candidate_output_hashes_equal=arms['parent']==arms['original-f32'],drafts_accepted_by_arm={a:[[x['mtp_drafted_tokens'],x['mtp_accepted_tokens']]for x in samples if x['arm']==a]for a in arms})
 note=('Each measured arm reproduces its complete128-token sequence. Parent/candidate\n'
       'hashes differ in both AR and MTP. Each MTP parent sample drafts85/accepts60;\n'
       'each original-F32 sample drafts113/accepts77. The changed verification work and\n'
       'generated routes prevent attributing the TG difference to a single GPU leaf.\n')
 final=D/'ORIGINAL-F32-COST-R902.md';text=final.read_text();assert text.count(note)==1
 original=text.replace(note,'').encode();assert hashlib.sha256(original).hexdigest()==d['public_report_sha256']
 with(H/'publication-initial.md').open('xb')as f:f.write(original)
 paths=['README.md','docs/PROGRESS.md',str((D/'ORIGINAL-F32-COST-R902.md').relative_to(R)),str((D/'ORIGINAL-F32-COST-R902.csv').relative_to(R)),str((D/'ORIGINAL-F32-MODEL-R900.md').relative_to(R)),str((D/'MINI-THINKING-MTP-R895.md').relative_to(R))]
 result=dict(passed=True,verified_delivery_sha256=sha(H/'delivery.json'),initial_publication_preserved=True,output_sequence_diagnostics=r,final_documentation_sha256={p:sha(R/p)for p in paths},task_quality_assessed=False,normal_default_changed=False,new_GPU_work=False,future_grant=False)
 with(H/'documentation-delivery.json').open('x')as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps(dict(passed=True,final_documents=len(paths),output_sequence_diagnostics=r,new_GPU_work=False)))
if __name__=='__main__':main()
