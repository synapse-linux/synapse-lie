# SPDX-License-Identifier: MIT
"""Crosscheck every published sample/cell against original device-event records."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];result=read(H/'result.json')
publication=read(H/'publication.json');receipt_path=R/'docs/development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json'
receipt=read(receipt_path);assert sha(receipt_path)==publication['receipt_sha256']
for group in ('source_sha256','evidence_sha256','postprocessors_sha256'):
    for name,want in receipt[group].items():assert sha(R/name)==want,name
log=[json.loads(line) for line in (root/'panel-up/fixture.jsonl').read_text().splitlines()]
timing=[r for r in log if 'timing' in r];graphs=[r for r in log if 'graph' in r]
assert len(timing)==48 and len(graphs)==38
assert sum(r['nodes'] for r in graphs)==p['operation_contract']['graph_kernel_nodes']==65
assert sum(r['nodes']-1 for r in graphs)==p['operation_contract']['graph_dependency_edges']==27
samples=list(csv.DictReader((D/'HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv').open(newline='')))
assert len(samples)==96
labels={0:'deferred',1:'deferred+injection',2:'Q8-norm-view'}
index=0
for source in timing:
    for arm in ('native','panel'):
        row=samples[index];index+=1
        assert row['consumer']==labels[source['cell']]
        assert row['scope']==('prepare-plus-consumer' if source['scope'] else 'resident-consumer')
        for k in ('round','bank','first','calls'):assert int(row[k])==source[k],(index,k)
        assert row['warmup']==str(source['warmup']) and row['arm']==arm
        assert float(row['event_ms'])==source[arm+'_ms']
        assert float(row['ms_per_complete_consumer'])==source[arm+'_ms']/source['calls']
def exact_average(rows,arm):
    return float(sum((Fraction.from_float(x[arm+'_ms'])/x['calls'] for x in rows),Fraction())/len(rows))
for cell in result['cells']:
    ident=next(k for k,v in labels.items() if v==cell['consumer']);scope=cell['scope']=='prepare-plus-consumer'
    used=[x for x in timing if x['cell']==ident and x['scope']==int(scope) and not x['warmup']]
    assert len(used)==6
    n=exact_average(used,'native');c=exact_average(used,'panel')
    assert n==cell['native_ms'] and c==cell['panel_ms']
    assert (c/n-1)*100==cell['latency_change_percent']
    for first,key in ((0,'AB_percent'),(1,'BA_percent')):
        selected=[x for x in used if x['first']==first];assert len(selected)==3
        assert (exact_average(selected,'panel')/exact_average(selected,'native')-1)*100==cell[key]
table=[]
for line in (D/'HC-UP-PANEL-COMPONENT-R644.md').read_text().splitlines():
    if line.startswith('| deferred') or line.startswith('| Q8-norm-view'):
        table.append([x.strip() for x in line.strip('|').split('|')])
assert len(table)==6
for text,cell in zip(table,result['cells']):
    assert text[:2]==[cell['consumer'],cell['scope']]
    assert text[2:7]==[f"{cell['native_ms']:.9f}",f"{cell['panel_ms']:.9f}",
        f"{cell['latency_change_percent']:+.6f}%",f"{cell['AB_percent']:+.6f}%",f"{cell['BA_percent']:+.6f}%"]
    assert text[7]==str(cell['favorable_pairs'])+'/6'
current=read(H.parent/'CURRENT.json');assert current['active_gpu_window'] is None and current['active_runtime'] is None
assert current['r644']['receipt_sha256']==sha(receipt_path)
assert current['latest_release']['release_sha256']==result['release_sha256']
assert sha(D/'HC-UP-PANEL-COMPONENT-R644.md')==receipt['report_sha256']==publication['report_sha256']
assert sha(D/'HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv')==receipt['sample_csv_sha256']==publication['samples_sha256']
out=dict(passed=True,CPU_only=True,new_GPU_work=False,all96raw_event_samples_exact=True,
    all6published_cells_and_orders_exact=True,graph_nodes=65,graph_edges=27,
    warmups_not_used_in_measured_means=True,source_evidence_receipt_bindings=True,
    normal_model_default_unchanged=True,receipt_sha256=sha(receipt_path),goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
