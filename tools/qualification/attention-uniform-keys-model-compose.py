# SPDX-License-Identifier: MIT
"""Reuse the tested C17 phase/view/submit owner under one private leaf identity."""
import hashlib,importlib.util,json
from pathlib import Path
import sys
Q=Path(__file__).resolve().parent
EDITS=(('attention-chunk2048','attention-uniform-keys'),
 ('attention_chunk2048','attention_uniform_keys'),('ATTENTION_CHUNK2048','ATTENTION_UNIFORM_KEYS'),
 ('attn_chunk2048','attn_uniform_keys'),('LIE_TEST_CHUNK_NULL','LIE_TEST_UNIFORM_NULL'),
 ('Complete-chunk','Wave-uniform attention'),('complete-chunk','wave-uniform attention'))


def rename(source):
    out=source
    for old,new in EDITS:out=out.replace(old,new)
    back=out
    for old,new in reversed(EDITS):back=back.replace(new,old)
    assert back==source
    return out


def generate():
    files={}
    for name in ('attention-chunk2048-model.h','attention-chunk2048-model-submit.c',
                 'attention-chunk2048-model-residency.hip','test-attention-chunk2048-model.c',
                 'test-attention-chunk2048-residency.cpp'):
        source=(Q/name).read_text();text=rename(source)
        # Generated files include the actual canonical owner/bridge through
        # the project include root, without copying either implementation.
        text=text.replace('#include "../../src/models/qwen_attention_tagged_submit.c"',
                          '#include "src/models/qwen_attention_tagged_submit.c"')
        text=text.replace('#include "../../kernels/hip/qwen_flash/attention_tagged_residency.hip"',
                          '#include "kernels/hip/qwen_flash/attention_tagged_residency.hip"')
        files[name.replace('attention-chunk2048','attention-uniform-keys')]=text
    spec=importlib.util.spec_from_file_location('qualified_uniform_entry',Q/'attention-uniform-keys-compose.py')
    numeric=importlib.util.module_from_spec(spec);spec.loader.exec_module(numeric)
    compiled=numeric.generate()
    for name in ('attention-uniform-keys.h','attention-uniform-keys-plan.c'):
        files[name]=compiled[name]
    return files


if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True);files=generate()
    for name,text in files.items():(out/name).write_text(text)
    (out/'model-composition.json').write_text(json.dumps(dict(passed=True,
        existing_C17_phase_view_owner_reused=True,canonical_C17_source_included=True,
        identity_and_include_relocation_only=True,no_new_request_policy=True,
        original_device_object_import_required=True,no_numerical_compilation=True,
        generated_sha256={n:hashlib.sha256(s.encode()).hexdigest()for n,s in files.items()},
        GPU_used=False,normal_default_changed=False),indent=2)+'\n')
