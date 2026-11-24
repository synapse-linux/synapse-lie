# SPDX-License-Identifier: MIT
"""Check saved parent startup conversion grids; never start device work."""
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
resource_path=H/'resource-bounds-audit.json'
resource=json.loads(resource_path.read_text());assert resource['passed']
build=R/'evidence/q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886'
strong=json.loads((build/'strong-closure.json').read_text())
source_pins={}
for name in ('kernels/hip/qwen_flash/activations.hip','kernels/hip/qwen_flash/scalar.hpp'):
    path=build/'workspace'/name;pin=strong['artifact_hashes']['workspace/'+name]
    assert sha(path)==pin
    source_pins[str(path.relative_to(R))]=pin
    text=path.read_text()
    if name.endswith('activations.hip'):
        assert 'hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),'in text
    else:
        assert 'inline constexpr unsigned kThreads = 256;'in text
        assert 'return static_cast<unsigned>((count + kThreads - 1) / kThreads);'in text
records=[]
for name,pin in resource['input_sha256'].items():
    if not name.endswith('kernel_trace.csv'):continue
    path=R/name;assert sha(path)==pin
    mtp='/1-profile-normal-mtp-'in name
    with path.open(newline='')as stream:
        reader=csv.DictReader(stream)
        assert {'Kernel_Name','Start_Timestamp','End_Timestamp','Dispatch_Id','Grid_Size_X','Workgroup_Size_X'}<=set(reader.fieldnames)
        rows=list(reader)
    embeds=[int(row['Start_Timestamp'])for row in rows if '::token_ops::EmbedKernel('in row['Kernel_Name']]
    assert embeds
    first=min(embeds)
    selected=[row for row in rows if int(row['End_Timestamp'])<=first and '::activations::(anonymous namespace)::NarrowKernel<__half>('in row['Kernel_Name']]
    counts=collections.Counter()
    identities=set()
    for row in selected:
        assert 0<int(row['Start_Timestamp'])<=int(row['End_Timestamp'])<=first
        assert tuple(int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z'))==(256,1,1)
        assert int(row['Grid_Size_Y'])==int(row['Grid_Size_Z'])==1
        identity=tuple(row[k]for k in ('Agent_Id','Queue_Id','Dispatch_Id'))
        assert identity not in identities;identities.add(identity)
        grid=int(row['Grid_Size_X']);assert grid in (245760,1313280)
        counts[grid]+=1
    assert counts=={245760:36,1313280:49 if mtp else 48}
    rounded=sum(grid*count for grid,count in counts.items())
    expected=resource['total_F32_elements']if mtp else resource['trunk_F32_elements']
    assert rounded==expected
    records.append(dict(path=name,sha256=pin,embedded_MTP=mtp,first_embed_start_ns=str(first),
        observed_startup_conversion_calls=len(selected),observed_global_grid_counts={str(k):v for k,v in sorted(counts.items())},
        source_derived_expected_element_count=expected,global_grid_span_equals_expected_elements=True,
        kernel_count_argument_directly_observed=False))
assert len(records)==2 and {r['embedded_MTP']for r in records}=={True,False}
out=dict(schema='lie.original-F32-parent-startup-stack-census.v1',observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    passed=True,source_and_saved_trace_only=True,resource_audit_sha256=sha(resource_path),launch_source_sha256=source_pins,
    traces=records,source_geometry_and_trace_grids_agree=True,new_model_payload_read=False,
    predictor_values_or_private_GPU_route_qualified=False,new_model_or_GPU_run=False,live_controller_or_default_changed=False,future_grant=False)
with(H/'startup-stack-census.json').open('x')as stream:json.dump(out,stream,indent=2);stream.write('\n')
print(json.dumps(dict(passed=True,actual_saved_parent_AR_startup_calls=84,actual_saved_parent_MTP_startup_calls=85,
    kernel_count_argument_directly_observed=False,private_GPU_qualified=False)))
