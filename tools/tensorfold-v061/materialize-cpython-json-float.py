# SPDX-License-Identifier: MIT
"""Materialize unchanged original shortest-float definitions, source only."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
vendor=root/'third_party/cpython-f6650f9ad7-json-float'
record=json.loads((vendor/'source.json').read_text())
if not record['complete'] or record['commit']!='f6650f9ad73359051f3e558c2431a109bc016664':
    raise ValueError('Incomplete or incorrect original CPython source')
for name,item in record['files'].items():
    data=(vendor/name).read_bytes()
    if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
        raise ValueError('Changed original source: '+name)
source=(vendor/'Python/pystrtod.c').read_bytes()
start=source.index(b'#define OFS_INF 0\n')
end=source.index(b'#endif  // _PY_SHORT_FLOAT_REPR == 1',start)
body=source[start:end]
if body.count(b'format_float_short(')!=2 or body.count(b'char * PyOS_double_to_string(')!=1:
    raise ValueError('Unexpected original float definition boundaries')
prefix=b'''/* SPDX-License-Identifier: LicenseRef-CPython-3.12.3 */
/* Original CPython3.12.3 Python/pystrtod.c shortest-float definitions, unchanged.
 * License and provenance: third_party/cpython-f6650f9ad7-json-float/{LICENSE,source.json}.
 * Runtime bindings are separate first-party C17 code; no Python interpreter. */
#include "json_float_shim/Python.h"
'''
out=root/'src/json_float_pinned.c'
out.write_bytes(prefix+body)
manifest={'schema':1,'commit':record['commit'],'source':'Python/pystrtod.c',
          'source_sha256':hashlib.sha256(source).hexdigest(),'body_start':start,'body_end':end,
          'body_sha256':hashlib.sha256(body).hexdigest(),'output':'src/json_float_pinned.c',
          'output_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),
          'whole_original_dtoa':'Python/dtoa.c','whole_original_dtoa_sha256':record['files']['Python/dtoa.c']['sha256'],
          'source_only':True,'build':False,'test':False,'sdk':False,'gpu':False}
receipt=root/'evidence/grammar-request-dev-r1/cpython-json-float-materialization.json'
with receipt.open('x') as f:json.dump(manifest,f,indent=2);f.write('\n')
print(json.dumps({'materialized':manifest['output'],'unchanged_body':manifest['body_sha256'],'source_only':True}))
