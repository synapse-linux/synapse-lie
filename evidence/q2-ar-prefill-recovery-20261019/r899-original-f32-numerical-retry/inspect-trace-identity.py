# SPDX-License-Identifier: MIT
"""Read-only trace custody supplement; never repairs or upgrades partial JSON."""
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

H=Path(__file__).resolve().parent
R=H/'lie-original-f32-numerical-20261109-r899'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
strong=read(R/'strong-closure.json');built=read(R/'client-build-result.json')
binary=R/'build/qwen-f32-stack-gpu'
assert sha(binary)==built['binary_sha256']
result=[]
for index in (14,22):
    files=list((R/f'trace-{index:02d}').rglob('*results.json'));assert len(files)==1
    path=files[0];assert sha(path)==strong['artifact_hashes'][str(path.relative_to(R))]
    raw=path.read_bytes()
    try:
        document=json.loads(raw);strict=True
    except UnicodeDecodeError:
        # Preserve every original byte. This projection is explicitly partial;
        # malformed UTF-8 never becomes a successful JSON/numerical gate.
        document=json.loads(raw.decode('utf-8','surrogateescape'));strict=False
    data=document['rocprofiler-sdk-tool'][0]
    objects={x['code_object_id']:x for x in data['code_objects'] if x['code_object_id']}
    symbols=[x for x in data['kernel_symbols'] if 'SmallGemmKernel' in x['kernel_name']]
    bound=[]
    for obj in objects.values():
        uri=urlparse(obj['uri'])
        if uri.scheme!='file':continue
        assert uri.path==read(R/'plan.json')['numerical_client']
        fields=parse_qs(uri.fragment,strict_parsing=True)
        assert set(fields)=={'offset','size'}
        offset=int(fields['offset'][0],0);size=int(fields['size'][0],0)
        assert 0<=offset<binary.stat().st_size and 0<size<=16*1024**2
        with binary.open('rb')as stream:stream.seek(offset);body=stream.read(size)
        digest=hashlib.sha256(body).hexdigest()
        assert len(body)==size and digest in built['embedded_image_sha256']
        reached=[x for x in symbols if x['code_object_id']==obj['code_object_id']]
        assert reached and all('SmallGemmKernel' in x['kernel_name'] for x in reached)
        bound.append(dict(code_object_id=obj['code_object_id'],source_image_sha256=digest,
            bytes=size,file_URI_binds_frozen_client=True,recorded_small_symbols=len(reached),
            HSA_memory_bytes_captured=False))
    if index==14:assert strict and len(bound)==1
    result.append(dict(case=index,strict_JSON_UTF8_valid=strict,raw_json_sha256=sha(path),
        code_objects=len(objects),file_backed_image_bindings=bound,
        memory_only_module_count=sum(urlparse(x['uri']).scheme=='memory' for x in objects.values()),
        code_object_snapshots_saved=False,complete_loaded_byte_custody=False))
report=dict(passed=True,source_sha256=sha(Path(__file__)),read_only_saved_metadata_projection=True,
    original_bytes_unchanged=True,records=result,CSV_and_full_array_numerical_review_unchanged=True,
    malformed_JSON_preserved=True,complete_dynamic_runtime_or_loaded_image_gate_closed=False,
    GPU_used=False,model_inference=False,performance_assessed=False,future_grant=False)
(H/'trace-identity-supplement.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True,partial_metadata_only=True,loaded_byte_gate_closed=False,GPU_used=False)))
