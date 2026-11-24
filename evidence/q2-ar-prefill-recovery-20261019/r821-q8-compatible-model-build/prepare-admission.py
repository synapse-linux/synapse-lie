# SPDX-License-Identifier: MIT
"""A new ABI-compatible build must pin R819's actual failed-link retirement."""
import ast
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r819-q8-semantic-model-build'


def function(text, name):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ''.join(text.splitlines(True)[node.lineno - 1:node.end_lineno])


def main():
    assert not (H / 'freeze-build.py').exists()
    text = (OLD / 'freeze-build.py').read_text()
    text = text.replace("P=E/'r817-q8-selective-model256k'", "P=E/'r819-q8-semantic-model-build'")
    text = text.replace("P/'window-plan.json'", "P/'masked-build-plan.json'")
    text = text.replace("P/'actual-window-driver-result.json'", "P/'actual-masked-build-driver-result.json'")
    text = text.replace('verify_closed_artifacts(old,strong,root)==50', 'verify_closed_artifacts(old,strong,root)==7158')
    text = text.replace("verified['artifact_hashes_verified']==50", "verified['artifact_hashes_verified']==7158")
    text = text.replace("E/'r818-q8-ordinary-caller-propagation/analysis.json'", "E/'r820-q8-caller-ABI-compatibility/analysis.json'")
    text = text.replace("repaired['actual_local_unit_tests']==9", "repaired['actual_local_unit_tests']==10")
    text = text.replace("repaired['actual_source_expression_programs']==10", "repaired['source_expression_programs']==12")
    text = text.replace("repaired['complete_model_compilation_verified']", "repaired['full_model_compilation_verified']")
    text = text.replace('and ten source-expression programs and 12 actual focused CTests',
                        'and twelve source-expression programs,retained ABI consumer and 13 actual focused CTests')
    old = function(text, 'predecessor_integrity')
    new = '''def predecessor_integrity(old,verified,external,strong,release,evidence):
    assert old['label']=='lie-q8-semantic-model-build-20261106-r819'
    assert verified['passed']is False and verified['external_passed']is True
    assert strong['passed']is False and release['passed']is False
    assert external['passed'] and external['boot_matches'] and external['receipts_match']
    assert external['model_metadata_unchanged'] and release['future_grant']is False
    assert evidence['failure_evidence_verified'] and evidence['external_retirement_passed']
    assert evidence['failed_command']=='link-control-bench' and evidence['actual_build_exit_code']==1
    assert evidence['actual_CTests']==12 and evidence['CTests_all_passed']is True
    assert evidence['complete_paired_model_build']is False
    assert evidence['retained_batch_requires_legacy_Moe_symbol']
    assert len(evidence['missing_original_strong_executor_symbols'])==3
    assert evidence['model_inference']is False and evidence['model_performance_measured']is False
    assert evidence['strong_sha256']==verified['strong_sha256']==release['strong_closure_sha256']
    assert evidence['release_sha256']==verified['release_sha256']==external['release_sha256']
    assert strong['commands']==[dict(role='build',actual_exit_code=1)]
    assert len(external['scans'])==2
    assert all(not s['owned_pids']and not s['kfd']and not any(s['groups'].values())for s in external['scans'])
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==7158
'''
    text = text.replace(old, new)
    (H / 'freeze-build.py').write_text(text)
    text = (OLD / 'test-predecessor.py').read_text()
    text = text.replace("P = H.parent / 'r817-q8-selective-model256k'", "P = H.parent / 'r819-q8-semantic-model-build'")
    text = text.replace("P / 'window-plan.json'", "P / 'masked-build-plan.json'")
    text = text.replace('==50', '==7158').replace('all50_original_artifact_hashes_verified', 'all7158_original_artifact_hashes_verified')
    text = text.replace("(5, 'control_diagnostic_exit', 1), (5, 'candidate_diagnostic_exit', 0),",
                        "(5, 'actual_CTests', 11), (5, 'CTests_all_passed', False),")
    text = text.replace("(5, 'candidate_actual_CU_calls', 1), (5, 'warmup_or_ABBA_started', True),",
                        "(5, 'failed_command', 'other'), (5, 'actual_build_exit_code', 0),")
    text = text.replace("(5, 'normal_promoted', True), (5, 'model_performance_measured', True),",
                        "(5, 'model_inference', True), (5, 'model_performance_measured', True),")
    (H / 'test-predecessor.py').write_text(text)
    for p in H.glob('*.py'):
        ast.parse(p.read_bytes(), filename=str(p))
    print('Prepared R819-failure-bound admission,7158artifact checks and fresh live gates;no stage.')


if __name__ == '__main__':
    main()
