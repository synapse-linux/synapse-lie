# SPDX-License-Identifier: MIT
"""Export repository LF copies; preserve original CSV bytes and every field."""
import csv
import hashlib
import io
import json
from pathlib import Path

H = Path(__file__).resolve().parent
original = H / 'csv-original-crlf'
original.mkdir(exist_ok=False)
records = []
for name, rows in [('timing-cells.csv', 13), ('timing-rounds.csv', 169)]:
    path = H / name
    raw = path.read_bytes()
    assert b'\r\n' in raw and raw.count(b'\r') == raw.count(b'\r\n')
    normalized = raw.replace(b'\r\n', b'\n')
    before = list(csv.reader(io.StringIO(raw.decode())))
    after = list(csv.reader(io.StringIO(normalized.decode())))
    assert before == after and len(before) == rows
    with (original / name).open('xb') as stream:
        stream.write(raw)
    path.write_bytes(normalized)
    records.append(dict(path=name, original_path=str((original / name).relative_to(H)),
        original_sha256=hashlib.sha256(raw).hexdigest(), LF_sha256=hashlib.sha256(normalized).hexdigest(),
        records_including_header=rows, all_fields_and_order_identical=True))
record = dict(passed=True, transformation='CRLF to LF only for derived CSV exports',
    original_frozen_GPU_transcript_or_arrays_changed=False, source_SHA256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    files=records, GPU_used=False, model_inference=False)
(H / 'csv-export-verification.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
