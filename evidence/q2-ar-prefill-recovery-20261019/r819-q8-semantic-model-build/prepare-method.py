# SPDX-License-Identifier: MIT
"""Prepare one new masked build; preserve qualified lifecycle and old failures."""
import ast
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
OLD = H.parent / 'r816-q8-selective-model-build'
LABEL = 'lie-q8-semantic-model-build-20261106-r819'


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def main():
    assert not (H / 'prepare.py').exists(), 'No implicit method replacement'
    raw = (OLD / 'prepare.py').read_bytes()
    assert raw == subprocess.check_output(['git', 'show', '8d6cbf697:' + str((OLD / 'prepare.py').relative_to(R))], cwd=R)
    text = raw.decode().replace('lie-q8-selective-model-build-20261106-r816', LABEL)
    text = text.replace('synapse-lie.q8-selective-model-build.v1', 'synapse-lie.q8-semantic-model-build.v1')
    text = replace_once(text,
        "        'tools/qualification/q8-generic-cu-model-build.py']",
        "        'tools/qualification/q8-generic-cu-model-build.py',\n"
        "        'tools/qualification/check-q8-generic-cu-semantic-seams.py']")
    text = replace_once(text,
        "    payload['inputs/caller-composition.json']=(json.dumps(proof,indent=2)+'\\n').encode()",
        """    payload['inputs/caller-composition.json']=(json.dumps(proof,indent=2)+'\\n').encode()
    header_name='vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp'
    original_header=payload[header_name]
    generated_header,header_proof=compose.compose_header(original_header)
    assert sha(original_header)==original_inventory[header_name]['sha256']
    payload['inputs/selected-executor.hpp']=original_header
    payload[header_name]=generated_header
    historical_header=SELECTED/'lie-q8-cu-normal-build-20261105-r757/workspace'/header_name
    payload[str(historical_header.relative_to(R))]=original_header
    payload['inputs/header-composition.json']=(json.dumps(header_proof,indent=2)+'\\n').encode()""")
    text = replace_once(text,
        "        selected_parent_contract_inverse_exact=same,numerical_GPU_compilations=0,",
        "        selected_parent_contract_inverse_exact=same,\n"
        "        complete_CPP_and_header_inverse_required=True,expected_actual_CTests=12,\n"
        "        semantic_seam_programs_per_mode=5,numerical_GPU_compilations=0,")
    (H / 'prepare.py').write_text(text)

    text = (OLD / 'check-package.py').read_text()
    text = replace_once(text,
        "        assert proof==read(w/'inputs/caller-composition.json')",
        """        assert proof==read(w/'inputs/caller-composition.json')
        header,header_proof=compose.compose_header((w/'inputs/selected-executor.hpp').read_bytes())
        assert header==(w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes()
        assert header_proof==read(w/'inputs/header-composition.json')
        assert proof['ordinary_AR_semantics_forwarded_to']==['indexer.k','indexer.q','shared.down']
        assert proof['private_executor_header_composition_required']
        assert c['expected_actual_CTests']==12 and c['semantic_seam_programs_per_mode']==5
        current=(w/'tools/qualification/check-q8-generic-cu-semantic-seams.py').read_text()
        assert 'ordinary&&!mtp&&!speculative&&!prefill' in current
        assert (w/'evidence/q2-ar-prefill-recovery-20261019/r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace/vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes()==(w/'inputs/selected-executor.hpp').read_bytes()""")
    text = text.replace('exact_model_composition_verified=True,',
        'exact_model_composition_verified=True,exact_private_header_and_default_exclusions_verified=True,')
    (H / 'check-package.py').write_text(text)

    text = (OLD / 'build-review.py').read_text().replace("receipt['actual_CTests']==10", "receipt['actual_CTests']==12")
    text = text.replace('len(tests)==10', 'len(tests)==12').replace('actual_CTests=10', 'actual_CTests=12')
    text = replace_once(text,
        "    names|={'q8-generic-actual-key','q8-generic-model-composition'}",
        "    names|={'q8-generic-actual-key','q8-generic-model-composition',\n"
        "        'q8-semantic-seams-normal','q8-semantic-seams-sanitized'}")
    text = replace_once(text,
        "    commands=read(w/'build/commands.json');assert commands==receipt['journal']",
        """    # Reconstruct both full translation units independently of a build's
    # successful receipt. Retain the exact selected parents and all edits.
    composer=builder.module(w,'compose')
    generated,cpp_proof=composer.compose((w/'inputs/selected-executor.cpp').read_bytes())
    header,hpp_proof=composer.compose_header((w/'inputs/selected-executor.hpp').read_bytes())
    source=w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    assert source.read_bytes()==generated and source.with_suffix('.hpp').read_bytes()==header
    assert receipt['shared_caller_composition']==cpp_proof==read(w/'inputs/caller-composition.json')
    assert receipt['shared_caller_header_composition']==hpp_proof==read(w/'inputs/header-composition.json')
    inverse=generated
    for before,after in reversed(composer.EDITS):
        assert inverse.count(after.encode())==1;inverse=inverse.replace(after.encode(),before.encode())
    assert inverse==(w/'inputs/selected-executor.cpp').read_bytes()
    inverse=header
    for before,after in reversed(composer.HEADER_EDITS):
        assert inverse.count(after.encode())==1;inverse=inverse.replace(after.encode(),before.encode())
    assert inverse==(w/'inputs/selected-executor.hpp').read_bytes()
    assert cpp_proof['ordinary_AR_semantics_forwarded_to']==['indexer.k','indexer.q','shared.down']
    assert cpp_proof['MTP_and_prefill_default_false_preserved'] and hpp_proof['default_ordinary_decode']is False
    assert cpp_proof['edits']==13 and hpp_proof['edits']==3
    for mode in ('normal','sanitized'):
        seams=read(w/('build/contracts/semantic-seams-'+mode+'/verification.json'))
        assert seams['passed'] and seams['CPU_only'] and seams['actual_caller_expressions']
        assert seams['numerical_leaf_mocked'] and not seams['model_inference'] and not seams['GPU_used']
        assert seams['composed_source_sha256']==hashlib.sha256(generated).hexdigest()
        assert seams['composed_header_sha256']==hashlib.sha256(header).hexdigest()
        assert len(seams['commands'])==5
        assert [x['actual_exit_code']for x in seams['commands']]==[7,0,1,1,1]
        assert [x['counters']['missing_or_wrong_forwarded_flags']for x in seams['commands']]==[6,0,1,1,1]
        assert all(x['compiler_exit']==0 and x['counters']['CPU_call_expression_cases']==96 for x in seams['commands'])
        assert seams['sanitizer']==('ASan/UBSan/LSan1'if mode=='sanitized'else'none')
    commands=read(w/'build/commands.json');assert commands==receipt['journal']""")
    text = text.replace('private_flag_and_shared_C17_link_verified=True,binaries=binaries,',
        'private_flag_and_shared_C17_link_verified=True,binaries=binaries,\n'
        '        full_CPP_header_inverse_verified=True,actual_source_expression_programs=10,\n'
        '        actual_source_expression_cases_per_program=96,semantic_leaf_mocked=True,')
    (H / 'build-review.py').write_text(text)
    text = (OLD / 'collect-build.py').read_text()
    text = replace_once(text, 'uncompressed_bytes=1024**3', 'uncompressed_bytes=2 * 1024**3')
    (H / 'collect-build.py').write_text(text)
    # prepare.py copies the qualified collector before filling input digests.
    # Restore this bounded collector while its stage input identity is formed.
    text = (H / 'prepare.py').read_text()
    text = replace_once(text,
        "        if name=='build-case.py':raw=raw.replace(b'workspace/build-ssm.py',b'workspace/build-model.py')",
        "        if name=='build-case.py':raw=raw.replace(b'workspace/build-ssm.py',b'workspace/build-model.py')\n"
        "        if name=='collect-build.py':raw=(H/'collect-build.py').read_bytes()")
    (H / 'prepare.py').write_text(text)
    for p in H.glob('*.py'):
        ast.parse(p.read_bytes(), filename=str(p))
    print('Prepared CPP/header-aware masked model build method;no remote stage or GPU activity.')


if __name__ == '__main__':
    main()
