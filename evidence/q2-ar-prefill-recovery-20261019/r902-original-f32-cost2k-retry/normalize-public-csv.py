# SPDX-License-Identifier: MIT
"""Normalize public CSV newlines without changing any field or native evidence."""
import csv,hashlib,io,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
path=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ORIGINAL-F32-COST-R902.csv'
sha=lambda data:hashlib.sha256(data).hexdigest()
old=path.read_bytes();assert sha(old)==json.loads((H/'delivery.json').read_bytes())['public_csv_sha256']
new=old.replace(b'\r\n',b'\n');assert b'\r'not in new
assert list(csv.reader(io.StringIO(old.decode())))==list(csv.reader(io.StringIO(new.decode())))
with(H/'publication-initial.csv').open('xb')as f:f.write(old)
path.write_bytes(new)
raw=(H/'documentation-delivery.json').read_bytes();d=json.loads(raw)
with(H/'documentation-delivery-initial.json').open('xb')as f:f.write(raw)
name=str(path.relative_to(R));assert d['final_documentation_sha256'][name]==sha(old)
d['final_documentation_sha256'][name]=sha(new);d['initial_documentation_delivery_sha256']=sha(raw)
d['public_csv_line_endings']='LF; all CSV fields unchanged; initial CRLF file retained'
(H/'documentation-delivery.json').write_text(json.dumps(d,indent=2)+'\n')
record=dict(passed=True,original_csv_sha256=sha(old),final_csv_sha256=sha(new),all_fields_unchanged=True,native_evidence_changed=False,new_GPU_work=False)
(H/'public-csv-normalization.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
