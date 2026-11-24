# SPDX-License-Identifier: MIT
"""Bind the saved complete indexer client to one bounded operator comparison."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r814-ssm-epilogue-vector-operator'
BUILD=E/'r837-indexer-word-client-link-complete'
LABEL='lie-indexer-word-operator-20261107-r838'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def main():
    assert not(H/'method-draft.json').exists()
    prior=read(BUILD/'masked-build-plan.json');proof=read(BUILD/'final-checks.json')
    assert proof['passed']and proof['external_retirement_passed']and proof['actual_CTests']==7
    assert proof['new_numerical_compilations']==0 and not proof['GPU_used']
    workspace=BUILD/prior['label']/'workspace'
    binary=workspace/proof['binary']['path'];assert sha(binary)==proof['binary']['sha256']
    for name in ('launch-window.py','drive-window.py','collect.py','safe-extraction.py','replay.py'):
        (H/name).write_bytes((OLD/name).read_bytes())
    test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r810-q2-feature64-operator'","OLD=H.parent/'r814-ssm-epilogue-vector-operator'")
    test=test.replace('assert "case / \'loaded-images\'" in (H/\'core-case.py\').read_text()',
        'assert "images = case" in (H/\'core-case.py\').read_text()')
    test=test.replace('assert "case / \'fixture.jsonl\'" in (H/\'core-case.py\').read_text()',
        'assert "case/\'fixture.jsonl\'" in (H/\'core-case.py\').read_text()')
    test=test.replace('assert "str(images)" in (H/\'core-case.py\').read_text()',
        'assert "images/(\'expected-\'" in (H/\'core-case.py\').read_text()')
    (H/'test-method.py').write_text(test)
    local={'fixture-numerical':str(binary.relative_to(R)),
        'core-case.py':str((H/'core-case.py').relative_to(R)),
        'review.py':str((H/'review.py').relative_to(R))}
    for name in ['review-indexer-word.py','review-indexer-float-carry.py',
                 'review-indexer-query-pair.py','prove-indexer-query-pair.py']:
        local[name]=str((workspace/'tools/qualification'/name).relative_to(R))
    spec=importlib.util.spec_from_file_location('indexer_case_contract',R/local['review-indexer-word.py'])
    review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
    images={}
    for role,pin in review.IMAGES.items():
        path=workspace/'inputs'/('expected-'+role+'.hsaco')
        assert sha(path)==pin==proof['exact_linked_images'][role]['expected_image_sha256']
        local['expected-'+role+'.hsaco']=str(path.relative_to(R))
        images[role]=dict(bytes=path.stat().st_size,sha256=pin)
    child=dict(schema='synapse-lie.indexer-word-component.v1',cases=['fixture'],
        numeric_cases=[list(s)for s in review.CASES],expected_images=review.IMAGES,
        performance_assessed=False,operator_performance_planned=True,array_encoding='LIEIXW01-interleaved16k')
    raw_bytes=8
    for ident,(kind,s,ref)in enumerate(review.carry.logical_records()):
        n,start,first,ratio,budget,blocks,pattern=s;words=(blocks+31)//32
        meta=dict(record=ident,kind=kind,reference=ref,rows=n,start=start,first=first,ratio=ratio,
            budget=budget,blocks=blocks,words=words,pattern=pattern,query_count=n*512+32,
            key_count=blocks*128+32,score_count=n*blocks+32,mask_count=n*words+32)
        raw_bytes+=8+len(json.dumps(meta,separators=(',',':')))
        if kind!='timed-reference':raw_bytes+=meta['query_count']*4+meta['key_count']*2+2*(meta['score_count']+meta['mask_count'])*4
    p=copy.deepcopy(read(OLD/'window-plan.json'))
    for key in ['previous_registry_event','previous_registry_sha256','predecessor','analysis_source_sha256',
                'method_checks_sha256','saved_image_control_audit_sha256','graph_symbols','model_path']:
        p.pop(key,None)
    p.update(schema='synapse-lie.indexer-word-window.v1',label=LABEL,method_only_draft=True,
        predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(BUILD/'masked-build-plan.json'),
        local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},
        staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
        installed_files=prior['installed_files'],boot_id=prior['boot_id'],model_assets=prior['model_assets'],registry_path=prior['registry_path'],
        CPU_review_requires=['Python standard library','libm.so.6:fmaf'],
        preflight_identities={'fixture-numerical':proof['binary']['build_info']},
        child_plans={'numerical':child},child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
        case_image_files={role:'expected-'+role+'.hsaco'for role in images},
        fixture_argv={'numerical':['../fixture-numerical','--qualify','arrays.bin.gz']},
        loaded_images={'numerical':images},expected_image_sha256={'expected-'+role+'.hsaco':v['sha256']for role,v in images.items()},
        image_role_purpose={'numerical':'Exact selected four-query F32 scorer reused in both arms;native versus word-publication mark only;all three complete actual loaded images required'},
        source_sha256={f:sha(R/f)for f in local.values()if Path(f).suffix=='.py'},
        build_proof_sha256=sha(workspace/'build/build-receipt.json'),
        array_archive_uncompressed_bytes=raw_bytes,raw_array_collection='All39complete operand records and168timed lossless references;'+str(raw_bytes)+'uncompressed bytes including headers;collect compressed original arrays',
        operation_contract=dict(numerical_cases=24,encoded_operand_records=39,logical_records=207,
            full_output_pairs=78,changed_input_graph_replays=3,captured_graphs=9,captured_nodes=52,
            captured_edges=43,graph_argument_values=442,distinct_timing_input_banks=3,
            timed_complete_array_comparisons=672,timing_rounds_per_depth=14,warmup_rounds_per_depth=2,
            measured_pairs_per_depth=12,contexts=[8192,32768,131072,262144],original_model_inference=False),
        numerical_contract=dict(operator='F32 indexer score plus exact stable top-k mask',target='gfx1151',
            queries='F32',keys='F16',scores='F32',mask='uint32 bitset',same_four_query_scorer=True,
            numerical_objects_recompiled=False,score_arithmetic_changed=False,new_precision_narrowing=False,
            stable_lowest_index_ties=True,ratio=4,budget=512,maximum_blocks=65600,
            sole_delta='Mask publication through one wave owner per complete word instead of global atomicOR'),
        comparison_contract=dict(calls_per_timing_arm=12,distinct_input_banks=3,
            contexts=[8192,32768,131072,262144],timing_rounds_per_depth=14,
            warmup_rounds_per_depth=2,measured_pairs_per_depth=12,balanced_AB_BA=True,
            discard_slow_samples=False,minimum_gain_threshold=None,
            timing_scope='Same-process GPU events over the complete shared scorer plus native or word mark;three rotating banks and graph replay;full array comparisons and copies outside events;not model PP/TG'),
        hypothesis='Publish complete mask words from wave ballots without changing scorer,ranking,histograms,threshold arithmetic,causal tail or barriers. Measure the complete operator at four declared context frontiers after complete numeric/graph/image qualification.',
        authorization='Standing owner .157 optimization test authorization,CPU100C,GLM off,owner-waived FDs/ports. One saved-client bounded synthetic indexer complete-operator qualification and four-depth timing;no model forward/build/install/tuning/cleanup/default change/future grant.')
    source=(OLD/'window-runner.py').read_text()
    body=function(source,'stage_bundle');at=body.index('    if set(expected) != ');end=body.index(':\n',at)
    source=source.replace(body,body[:at]+'    if set(expected) != '+repr(set(local))+body[end:])
    body=function(source,'validate_scope')
    node=next(n for n in ast.parse(body).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
    keys=set(ast.literal_eval(node.value))
    keys.discard('graph_symbols')
    expected={k:p[k]for k in sorted(keys)};at=body.index('    expected=');end=body.index('\n',at)
    source=source.replace(body,body[:at]+'    expected='+repr(expected)+body[end:])
    body=function(source,'validate_preflight')
    source=source.replace(body,'def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
    (H/'window-runner.py').write_text(source)
    (H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
    for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
    (H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(passed=True,staged_files=len(local),full_array_pairs=78,
        array_uncompressed_bytes=raw_bytes,retained_CTests=7,new_builds=0,GPU_used=False)))


if __name__=='__main__':main()
