# SPDX-License-Identifier: MIT
"""Normalize derived publication CSV line endings; never edit frozen artifacts."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
p=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/Q2-CODE-GLOBAL32-MODEL8K-R635-SAMPLES.csv'
raw=p.read_bytes();assert b'\r\n'in raw;p.write_bytes(raw.replace(b'\r\n',b'\n'))
j=json.loads((H/'result.json').read_text());j['performance_files_sha256'][str(p.relative_to(R))]=hashlib.sha256(p.read_bytes()).hexdigest();j['publication_CSV_line_endings']='LF; every numeric cell unchanged; frozen model files and original analysis CSV untouched'
(H/'result.json').write_text(json.dumps(j,indent=2)+'\n');receipt=R/'docs/development/validation/qwen-q2-code-global32-model8k-r635-2026-10-30.json';receipt.write_bytes((H/'result.json').read_bytes());p=H.parent/'CURRENT.json';c=json.loads(p.read_text());c['r635']['receipt_sha256']=hashlib.sha256(receipt.read_bytes()).hexdigest();p.write_text(json.dumps(c,indent=2)+'\n')
print('Derived CSV LF format normalized; numeric cells and frozen artifacts unchanged')
