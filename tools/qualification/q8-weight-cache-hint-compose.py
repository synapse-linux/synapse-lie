# SPDX-License-Identifier: MIT
"""Compose only original weight-load hints; restore the native body exactly."""
import hashlib
import importlib.util
import json
from pathlib import Path

EDITS=(
    ('      v[j][i]=get_int_b2(w->qs,kqs+i);',
     '      v[j][i]=Q8CacheHintWeightWord(w->qs,kqs+i);'),
    ('    dw[j]=w->d;', '    dw[j]=Q8CacheHintWeightScale(&w->d);'),
)


def compose(raw):
    text=raw.decode()
    for before,after in EDITS:
        if text.count(before)!=1 or after in text:
            raise ValueError('Original Q8 weight-load anchor changed or ambiguous')
        text=text.replace(before,after,1)
    inverse=text
    for before,after in reversed(EDITS):
        if inverse.count(after)!=1:raise ValueError('Ambiguous native inverse')
        inverse=inverse.replace(after,before,1)
    if inverse.encode()!=raw:raise ValueError('Original numerical body did not restore exactly')
    result=text.encode()
    return result,dict(passed=True,source_sha256=hashlib.sha256(raw).hexdigest(),
        candidate_sha256=hashlib.sha256(result).hexdigest(),edits=2,inverse_exact=True,
        only_axis='Original Q8 weight code/scale non-temporal load hint',
        activation_loads_unchanged=True,original_codes_and_scale_bits_preserved=True,
        arithmetic_barrier_and_reduction_source_unchanged=True,
        intended_M=[16384,13312],intended_K=2560,intended_threads=64,
        intended_LDS_bytes=2560,new_precision_narrowing=False,new_mirror_bytes=0,
        actual_HIP_kernel_compiled=False,launch_verified=False,performance_measured=False)


if __name__=='__main__':
    import sys
    native,vector,destination=map(Path,sys.argv[1:])
    destination.mkdir(parents=True,exist_ok=True)
    body,record=compose(native.read_bytes())
    spec=importlib.util.spec_from_file_location('exact_native_materializer',Path(__file__).with_name('q8-cu-mode-compose.py'))
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    materialize=helper.extract(vector.read_bytes())
    (destination/'q8-weight-cache-hint-body.inc').write_bytes(body)
    (destination/'q8-native-materialize.inc').write_bytes(materialize)
    record['native_materializer_sha256']=hashlib.sha256(materialize).hexdigest()
    (destination/'composition.json').write_text(json.dumps(record,indent=2)+'\n')
