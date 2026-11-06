# SPDX-License-Identifier: MIT
"""Bind a new masked build to the verified failed-but-retired R817 scope."""
import ast
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r816-q8-selective-model-build'


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new, 1)


def main():
    assert not (H / 'freeze-build.py').exists(), 'No silent refreeze'
    text = (OLD / 'freeze-build.py').read_text()
    text = text.replace("P=E/'r814-ssm-epilogue-vector-operator'", "P=E/'r817-q8-selective-model256k'")
    text = replace_once(text,
        "    assert verified['passed'] and verified['external_passed'] and external['passed']",
        "    evidence=read(P/'analysis.json')\n"
        "    predecessor_integrity(old,verified,external,strong,release,evidence)")
    text = replace_once(text,
        "    assert strong['passed'] and release['passed'] and release['future_grant']is False\n"
        "    assert read(P/'external-check-exit.json')['actual_exit_code']==0",
        "    assert strong['passed']is False and release['passed']is False and release['future_grant']is False\n"
        "    assert read(P/'actual-window-driver-result.json')['actual_child_exit_code']==1")
    text = text.replace("==31\n", "==50\n")
    text = replace_once(text,
        "    for name,pin in strong['artifact_hashes'].items():assert sha(root/name)==pin,name",
        "    assert verify_closed_artifacts(old,strong,root)==50")
    artifact_helper = '''
def verify_closed_artifacts(old,strong,root):
    # Original clients are retained at their frozen R816 build paths; the
    # R817 evidence transport intentionally avoids duplicate executable copies.
    for name,pin in strong['artifact_hashes'].items():
        path=R/old['local_inputs'][name]if name in ('qwen-control','qwen-candidate')else root/name
        assert sha(path)==pin,name
    return len(strong['artifact_hashes'])

'''
    text = replace_once(text, "\ndef main():", artifact_helper + "\ndef main():")
    text = replace_once(text,
        "    p=read(H/'validation-fixture.json');old=read(P/'window-plan.json')",
        "    precheck_controls=read(H/'predecessor-checks.json')\n"
        "    assert precheck_controls['passed'] and precheck_controls['failed_workload_not_relabelled']\n"
        "    assert precheck_controls['refused_mutations']==26\n"
        "    p=read(H/'validation-fixture.json');old=read(P/'window-plan.json')")
    text = text.replace('and 10 actual focused CTests', 'and 12 actual focused CTests')
    text = text.replace('One paired shared-C17 model host build', 'One paired shared-C17 model host build including complete CPP/header propagation and ten source-expression programs')
    text = replace_once(text,
        "    exported=read(H/'preparation.json');checked=read(H/'actual-package-check.json')",
        """    repaired=read(E/'r818-q8-ordinary-caller-propagation/analysis.json')
    assert repaired['passed'] and repaired['actual_local_unit_tests']==9
    assert repaired['actual_source_expression_programs']==10
    assert repaired['complete_model_compilation_verified']is False
    assert repaired['predecessor_release_sha256']==verified['release_sha256']
    for name,pin in repaired['source_sha256'].items():assert sha(R/name)==pin,name
    exported=read(H/'preparation.json');checked=read(H/'actual-package-check.json')""")
    helper = '''
def predecessor_integrity(old,verified,external,strong,release,evidence):
    # A failed numerical/selection gate remains a failure. Only its independently
    # proven retirement permits a separately frozen correction build.
    assert old['label']=='lie-q8-selective-model256k-20261106-r817'
    assert verified['passed']is False and verified['external_passed']is True
    assert strong['passed']is False and release['passed']is False
    assert external['passed'] and external['boot_matches'] and external['receipts_match']
    assert external['model_metadata_unchanged'] and release['future_grant']is False
    assert evidence['failure_evidence_verified'] and evidence['external_retirement_passed']
    assert evidence['control_diagnostic_exit']==0 and evidence['candidate_diagnostic_exit']==1
    assert evidence['candidate_actual_CU_calls']==0 and evidence['warmup_or_ABBA_started']is False
    assert evidence['normal_promoted']is False and evidence['model_performance_measured']is False
    assert evidence['strong_sha256']==verified['strong_sha256']==release['strong_closure_sha256']
    assert evidence['release_sha256']==verified['release_sha256']==external['release_sha256']
    assert strong['commands']==[dict(case=old['cases'][i],index=i,actual_exit_code=i)for i in (0,1)]
    assert len(external['scans'])==2
    assert all(not s['owned_pids']and not s['kfd']and not any(s['groups'].values())for s in external['scans'])
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==50

'''
    text = replace_once(text, "\ndef main():", helper + "\ndef main():")
    (H / 'freeze-build.py').write_text(text)
    ast.parse(text)
    print('Prepared failed-receipt-aware R817 retirement admission;no remote activity.')


if __name__ == '__main__':
    main()
