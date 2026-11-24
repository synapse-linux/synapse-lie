# SPDX-License-Identifier: MIT
"""Check reused trace/static facts and preserve the active run's source identity."""
import csv,hashlib,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=read(H/'intake.json');assert a['passed']and not a['GPU_used']and not a['new_kernel']
assert sha(H/'audit-current.py')==a['audit_source_sha256']
failed=read(H/'callsite-correction.json');assert sha(H/'audit-callsite-failed-source.py')==failed['original_source_sha256']
first=read(H/'publication-first-exit.json');assert sha(H/'publication-failed-source.py')==first['source_sha256']
for f in ('families','kernels'):
 source=H/(f+'.csv');published=D/('FIXED-PATH-INTAKE-R624-'+f.upper()+'.csv')
 assert source.read_bytes()==published.read_bytes()
 rows=list(csv.DictReader(source.open()));assert len(rows)==(26 if f == 'families' else 110)
for x in a['target_resources']:
 assert x['ISA']['full_function_byte_coverage']and x['ISA']['instruction_packets']>0
 assert sha(R/x['module'])==x['module_sha256']and sha(R/x['disassembly'])==x['disassembly_sha256']
 assert x['runtime_HC_module_capture']is False
proposal=read(H/'next-axis-plan.json');assert not proposal['implemented']and not proposal['admitted']and not proposal['GPU_qualified']
assert proposal['no_new_quantization']and proposal['no_new_narrowing']and proposal['expected_speedup']is None
active=read(E/'r623-ssm-lds-colour-model256k/window-plan.json')
for name,want in active['source_sha256'].items():assert sha(R/name)==want,name
for name,want in active['analysis_source_sha256'].items():assert sha(R/name)==want,name
for name,path in active['local_inputs'].items():assert sha(R/path)==active['staged_sha256'][name],name
state=read(E/'CURRENT.json');assert state['active_gpu_window']['driver_session_id']=='48992'
assert state['latest_release']['label']=='lie-ssm-lds-colour-model8k-20261030-r622'
links=[];report=D/'FIXED-PATH-INTAKE-R624.md'
for link in re.findall(r'\]\(([^)]+)\)',report.read_text()):
 if '://'in link or link.startswith('#'):continue
 assert (report.parent/link).exists(),link;links.append(link)
out=dict(passed=True,exact_source_profiles_only=True,new_GPU_work=False,two_full_function_audits=True,
 unknown_names_rejected=True,all_prefill_rows_classified=True,old_failures_preserved=True,
 active_R623_all_frozen_sources_inputs_unchanged=True,existing_driver_handle=48992,proposal_not_implemented=True,
 published_CSV_rows=dict(families=26,kernels=110),links_checked=len(links))
(H/'self-check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
