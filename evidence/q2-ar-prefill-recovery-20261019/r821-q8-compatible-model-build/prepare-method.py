# SPDX-License-Identifier: MIT
"""Freeze corrected caller ABI without recompiling retained batch/numerical code."""
import ast
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r819-q8-semantic-model-build'
LABEL = 'lie-q8-compatible-model-build-20261106-r821'


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def main():
    assert not (H / 'prepare.py').exists()
    text = (OLD / 'prepare.py').read_text().replace('lie-q8-semantic-model-build-20261106-r819', LABEL)
    text = text.replace('synapse-lie.q8-semantic-model-build.v1', 'synapse-lie.q8-compatible-model-build.v1')
    text = once(text,
        "        'tools/qualification/check-q8-generic-cu-semantic-seams.py']",
        "        'tools/qualification/check-q8-generic-cu-semantic-seams.py',\n"
        "        'tools/qualification/check-q8-generic-cu-ABI.py']")
    text = text.replace('expected_actual_CTests=12', 'expected_actual_CTests=13')
    text = text.replace('semantic_seam_programs_per_mode=5', 'semantic_seam_programs_per_mode=6')
    (H / 'prepare.py').write_text(text)
    (H / 'collect-build.py').write_bytes((OLD / 'collect-build.py').read_bytes())
    text = (OLD / 'check-package.py').read_text()
    text = text.replace("c['expected_actual_CTests']==12 and c['semantic_seam_programs_per_mode']==5",
                        "c['expected_actual_CTests']==13 and c['semantic_seam_programs_per_mode']==6")
    text = once(text,
        "        assert proof['private_executor_header_composition_required']",
        "        assert proof['private_executor_header_composition_required']\n"
        "        assert proof['legacy_helper_signatures_preserved'] and not proof['numerical_bodies_duplicated']\n"
        "        assert header_proof['legacy_helper_declarations_preserved']\n"
        "        assert (w/'tools/qualification/check-q8-generic-cu-ABI.py').is_file()")
    (H / 'check-package.py').write_text(text)
    text = (OLD / 'build-review.py').read_text().replace("receipt['actual_CTests']==12", "receipt['actual_CTests']==13")
    text = text.replace('len(tests)==12', 'len(tests)==13').replace('actual_CTests=12', 'actual_CTests=13')
    text = once(text,
        "        'q8-semantic-seams-normal','q8-semantic-seams-sanitized'}",
        "        'q8-semantic-seams-normal','q8-semantic-seams-sanitized','q8-retained-executor-ABI'}")
    text = text.replace("len(seams['commands'])==5", "len(seams['commands'])==6")
    text = text.replace("==[7,0,1,1,1]", "==[7,0,1,1,1,0]")
    text = text.replace("==[6,0,1,1,1]", "==[6,0,1,1,1,0]")
    text = once(text,
        "        assert all(x['compiler_exit']==0 and x['counters']['CPU_call_expression_cases']==96 for x in seams['commands'])",
        "        assert all(x['compiler_exit']==0 for x in seams['commands'])\n"
        "        assert all(x['counters']['CPU_call_expression_cases']==96 for x in seams['commands'][:5])\n"
        "        assert seams['commands'][-1]['counters']['CPU_call_expression_cases']==48\n"
        "        assert len(seams['legacy_wrapper_call_expressions'])==3")
    text = once(text,
        "    commands=read(w/'build/commands.json');assert commands==receipt['journal']",
        """    abi=read(w/'build/contracts/retained-executor-ABI/verification.json')
    assert abi['passed'] and abi['retained_header_consumer_link_verified'] and abi['missing_legacy_link_refused']
    assert abi['numerical_leaves_mocked'] and not abi['complete_model_compile_verified']
    assert len(abi['original_helper_symbols'])==3
    assert [x['actual_exit_code']for x in abi['commands']]==[0,0,0,1,0,0]
    assert cpp_proof['legacy_helper_signatures_preserved'] and not cpp_proof['numerical_bodies_duplicated']
    assert hpp_proof['legacy_helper_declarations_preserved'] and hpp_proof['legacy_helper_wrappers_default_false']
    for arm in ('control','candidate'):
        compatibility=builder.check_executor_compatibility(w/'build/original-executor-ABI.o',w/('build/'+arm+'/executor.cpp.o'))
        assert compatibility==receipt['retained_executor_ABI'][arm]==read(w/('build/'+arm+'/executor-ABI.json'))
    commands=read(w/'build/commands.json');assert commands==receipt['journal']""")
    text = text.replace('actual_source_expression_programs=10,',
        'actual_source_expression_programs=12,retained_old_executor_ABI_verified=True,\n'
        '        actual_retained_signature_consumer_verified=True,')
    (H / 'build-review.py').write_text(text)
    for p in H.glob('*.py'):
        ast.parse(p.read_bytes(), filename=str(p))
    print('Prepared compatible masked model build,13CTest and real strong-symbol audit;no remote stage.')


if __name__ == '__main__':
    main()
