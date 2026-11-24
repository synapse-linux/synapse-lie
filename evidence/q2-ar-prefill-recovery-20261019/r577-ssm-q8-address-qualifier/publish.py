# SPDX-License-Identifier: MIT
"""Close exact-object client qualification without claiming device execution."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
x=read(H/'linked-audit.json');build=read(H/'build-result.json')
assert x['passed'] and not x['GPU_used'] and not x['numerical_object_recompiled'] and not x['raw_probe_recompiled']
for n,w in x['source_sha256'].items():assert sha(R/n)==w,n
assert '100% tests passed out of 8' in (H/'CTest.log').read_text()
assert (H/'CTest.log').read_text().count('1057 refusals')==2
peaks=[]
for name in ('build-thermal','reader-audit-thermal'):
    a=read(H/name/'result.json');p=read(H/name/'plan.json');assert a['exit_code']==0
    sensors={r['path'] for r in p['sensors'] if r['name'] in ('k10temp','coretemp')}
    peaks.extend(v for p,v in a['peak_c'].items() if p in sensors)
assert peaks and max(peaks)<98
archive=H/'qualified-clients.tar.zst'
members=[R/v['path'] for k in ('fixtures','images') for v in x[k].values()]
with archive.open('xb') as output,(H/'archive.log').open('xb') as log:
    child=subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
    with tarfile.open(fileobj=child.stdin,mode='w|') as tar:
        for p in members:tar.add(p,arcname=str(p.relative_to(R)),recursive=False)
    child.stdin.close();assert child.wait(timeout=60)==0
logs=list(H.glob('*.log'))+list(H.glob('*-thermal/command.log'))
(H/'logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(sha256=sha(p),bytes=p.stat().st_size,
    encoding='base64',data=base64.b64encode(p.read_bytes()).decode()) for p in logs},indent=2)+'\n')
record=dict(x,schema='synapse-lie.ssm-q8-address-qualifier-preparation.v1',
    CPU_CTests=8,additional_raw_reader_test=1,graph_refusals_per_normal_sanitizer_execution=1057,
    CPU_peak_C=max(peaks),CPU_limit_C=98,normal_default_changed=False,
    decision='EXACT_OBJECT_FULL_NUMERICAL_AND_BYTE_CLIENTS_PREPARED_GPU_PENDING',
    numerical_object=build['numerical_object'],raw_object=build['raw_object'],
    planned_GPU=dict(cases=['raw','global32','buffer32'],raw_byte_alignment_cases=16,raw_source_bytes=44564480,
      raw_byte_archive_uncompressed_bytes=713034240,complete_numerical_cases_per_variant=11,
      full_numerical_array_pairs_per_variant=22,encoded_FP64_per_variant=44,
      changed_input_graph_replays_per_variant=3,invalid_binding_refusals_per_variant=19,
      timing_pairs_per_variant=8,warmup_pairs=2,measured_pairs=6,
      graph_nodes_per_variant=16,graph_argument_values_per_variant=152,
      all_samples_retained=True,minimum_gain_threshold=None,model_throughput_assessed=False),
    retained_clients=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
      members=[dict(path=str(p.relative_to(R)),sha256=sha(p)) for p in members]),
    next='Freeze one bounded raw/global32/buffer32 synthetic GPU window; stop first failure; check full raw/numerical arrays, exact modules/graphs and complete event times before any shared model/default delivery.')
p=R/'docs/development/validation/qwen-ssm-q8-address-qualifier-2026-10-29.json';p.write_text(json.dumps(record,indent=2)+'\n')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
d=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-Q8-ADDRESS-QUALIFIER-R577.md'
d.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Exact-object SSM Q8 address qualification clients — R577

Three linked synthetic clients, no device execution: full original-byte
transport and matched native64/global32 and native64/buffer32 complete SSM
operators. R575 raw and R576 numerical objects are linked without numerical
recompilation. Both27function numerical images and the2function raw image
retain every instruction and complete parameter/resource metadata byte.

The existing full-array/FP64/timing/graph oracle helpers and numerical suffix
stay literal, as does the C++ full-output verification lambda. The new schema
checks only the address variant identity; it cannot accept old short kernel
arguments or substitute a sibling symbol. Eight focused CTests pass, including
normal/ASan/UBSan/LSan graph admission with1057refusals per execution, existing
reader regressions and new address scope tests. One additional raw-reader test
rejects corrupted scale/code/guard/header/phase/length records.

Planned GPU work:16integer transport/all2byte-alignment cases over every
original44564480byte tensor, including all65536half-scale bit patterns; then
11numerical cases/22full array pairs/44encoded FP64 witnesses/3changed-input
replays and8conditioned timing pairs for each real address variant. The same
original160byte ABI, Q8 decoding, matrix/convolution arithmetic and complete
operator cost are retained. Every sample stays, no arbitrary gain cutoff.

Actual GPU numerical/alignment/timing and loaded-image proof remain pending.
Masked build-info is not device qualification. Local GPU visibility stays
masked,CPUpeak85Cunder98C,nice10,max2jobs. No .157 stage/job, model inference,
normal default or MTP change. R573 remains the latest actual GPU release.

[Receipt](../../../../../development/validation/qwen-ssm-q8-address-qualifier-2026-10-29.json).
''')
state_path=H.parent/'CURRENT.json';s=read(state_path)
s.update(latest_completed_block='R577exact R575/R576 object clients linked;8CTest+raw-reader test pass;actual GPU numerics/timing pending',
    current_work='Freeze one original-Q8 byte/global32/buffer32 full SSM qualification scope',
    next=record['next'],next_action=record['next'],next_available_safe_action=record['next'],
    current_goal_turn_classification='progress:three exact-object clients linked;original numerical/loaded-reader oracles preserved;CPU/sanitizer/refusal gates pass',
    r577=dict(receipt=str(p.relative_to(R)),sha256=sha(p),GPU_used=False))
state_path.write_text(json.dumps(s,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,receipt_sha256=sha(p),CPU_peak_C=max(peaks))),flush=True)
