# SPDX-License-Identifier: MIT
"""Independent frozen-source, actual CTest, member and full-image model review."""
from collections import Counter
import hashlib,importlib.util,json,os,shlex,subprocess,sys,traceback
from pathlib import Path
import xml.etree.ElementTree as ET
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())


def check(root):
    assert all(os.environ.get(n)=='-1' for n in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    w=root/'workspace';sys.path.insert(0,str(w/'tools/qualification'))
    spec=importlib.util.spec_from_file_location('builder',w/'tools/qualification/q8-generic-cu-model-build.py')
    builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder);c=builder.inputs(w)
    case=read(root/'build-case-result.json');assert case['actual_exit_code']==0 and not case['timed_out']
    receipt=read(w/'build/build-receipt.json')
    assert receipt['passed'] and receipt['numerical_GPU_compilations']==0
    assert receipt['shared_C17_compilations']==4 and receipt['host_HIP_compilations']==1
    assert receipt['full_executor_and_adapter_compilations']==4 and receipt['actual_CTests']==13
    assert not receipt['GPU_used'] and not receipt['model_inference'] and not receipt['normal_artifact_promoted']
    tests=ET.parse(w/'build/CTest.xml').getroot().findall('testcase')
    names={f'q8-{kind}-{mode}' for mode in ('normal','sanitized') for kind in
        ('context','context-sticky','graph-original','matrix-original')}
    names|={'q8-generic-actual-key','q8-generic-model-composition',
        'q8-semantic-seams-normal','q8-semantic-seams-sanitized','q8-retained-executor-ABI'}
    assert len(tests)==13 and {x.get('name')for x in tests}==names
    assert all(x.get('status','run')=='run' and not any(x.find(t)is not None for t in
        ('failure','error','skipped'))for x in tests)
    # Reconstruct both full translation units independently of a build's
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
        assert len(seams['commands'])==6
        assert [x['actual_exit_code']for x in seams['commands']]==[7,0,1,1,1,0]
        assert [x['counters']['missing_or_wrong_forwarded_flags']for x in seams['commands']]==[6,0,1,1,1,0]
        assert all(x['compiler_exit']==0 for x in seams['commands'])
        assert all(x['counters']['CPU_call_expression_cases']==96 for x in seams['commands'][:5])
        assert seams['commands'][-1]['counters']['CPU_call_expression_cases']==48
        assert len(seams['legacy_wrapper_call_expressions'])==3
        assert seams['sanitizer']==('ASan/UBSan/LSan1'if mode=='sanitized'else'none')
    abi=read(w/'build/contracts/retained-executor-ABI/verification.json')
    assert abi['passed'] and abi['retained_header_consumer_link_verified'] and abi['missing_legacy_link_refused']
    assert abi['numerical_leaves_mocked'] and not abi['complete_model_compile_verified']
    assert len(abi['original_helper_symbols'])==3
    assert [x['actual_exit_code']for x in abi['commands']]==[0,0,0,1,0,0]
    assert cpp_proof['legacy_helper_signatures_preserved'] and not cpp_proof['numerical_bodies_duplicated']
    assert hpp_proof['legacy_helper_declarations_preserved'] and hpp_proof['legacy_helper_wrappers_default_false']
    for arm in ('control','candidate'):
        compatibility=builder.check_executor_compatibility(w/'build/original-executor-ABI.o',w/('build/'+arm+'/executor.cpp.o'))
        assert compatibility==receipt['retained_executor_ABI'][arm]==read(w/('build/'+arm+'/executor-ABI.json'))
    commands=read(w/'build/commands.json');assert commands==receipt['journal']
    assert all(x['actual_exit_code']==0 for x in commands)
    compiled=[x for x in commands if x['label'].startswith('compile-') and x['label']!='compile-contracts']
    assert len(compiled)==9
    for x in compiled:
        argv=x['argv'];source=Path(argv[argv.index('-c')+1]);assert source.is_relative_to(w)
        if source.suffix=='.hip':assert '--offload-host-only' in argv
        elif source.suffix=='.c':assert '-std=c17' in argv
        else:assert source.suffix=='.cpp' and '-std=c++20' in argv
    members=lambda path:subprocess.check_output(['/usr/bin/ar','t',str(path)],text=True).splitlines()
    data=lambda path,name:subprocess.check_output(['/usr/bin/ar','p',str(path),name])
    for arm,value in [('control','0'),('candidate','1')]:
        for role in ('executor','adapter'):
            argv=receipt['model_compile_commands'][arm+'-'+role]
            assert '-DLIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN='+value in argv
        for role,row in receipt['archives'][arm].items():
            archive=w/row['path'];assert sha(archive)==row['sha256']
            original=w/'inputs'/archive.name;before=members(original);after=members(archive)
            assert len(after)==len(set(after))
            wanted={n for n in ('gpu_graphs.c.o','qwen_kernel_plan.c.o',
                'qwen_q8_generic_cu.c.o','qwen_q8_generic_cu_submit.c.o')if n in before}
            if role in ('core','matrix'):wanted.add('qwen_q8_generic_cu.c.o')
            if role=='model':wanted|={'executor.cpp.o','q8-generic-cu-bound.o',
                'q8_generic_cu_residency.hip.o','qwen_q8_generic_cu_submit.c.o'}
            if role=='adapter':wanted.add('gufo.cpp.o')
            assert set(row['changed_or_added_members'])==wanted
            for name in before:
                if name not in wanted:assert data(archive,name)==data(original,name),(arm,role,name)
    from hip_codeobjects import extract_codeobjects
    expected=Counter(c['selected_image_sha256'])+Counter([c['candidate_image_sha256']])
    binaries={}
    for arm,rows in receipt['binaries'].items():
        binaries[arm]={}
        for role,row in rows.items():
            binary=w/row['path'];assert sha(binary)==row['sha256']
            actual=extract_codeobjects(binary,root/('independent-images-'+arm+'-'+role))
            counts=Counter(sha(path)for path in actual)
            assert counts==expected and c['sentinel_image_sha256']not in counts
            assert dict(sorted(counts.items()))==row['images']['sha256_counts']
            globals=subprocess.check_output(['/usr/bin/nm','-g','--defined-only',str(binary)],text=True)
            for symbol in ('lie_gpu_graphs_current_body_route',
                'lie_qwen_matrix_observer_bind_generic_cu',
                'lie_hip_qwen_q8_generic_cu_enqueue','lie_qwen_q8_generic_cu_host_key'):
                assert any(line.endswith(' '+symbol)for line in globals.splitlines()),symbol
            binaries[arm][role]=dict(sha256=sha(binary),images=sum(counts.values()))
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),actual_CTests=13,
        numerical_GPU_compilations=0,actual_host_compilations=9,
        complete_selected_and_candidate_images_exact=True,untouched_archive_members_exact=True,
        private_flag_and_shared_C17_link_verified=True,binaries=binaries,
        full_CPP_header_inverse_verified=True,actual_source_expression_programs=12,retained_old_executor_ABI_verified=True,
        actual_retained_signature_consumer_verified=True,
        actual_source_expression_cases_per_program=96,semantic_leaf_mocked=True,
        GPU_used=False,model_inference=False,actual_model_launch_verified=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1])
    try:result=check(root);code=0
    except BaseException as exc:
        result=dict(passed=False,plan_sha256=sha(root/'plan.json'),error=repr(exc),
            traceback=traceback.format_exc(),GPU_used=False,future_grant=False);code=1
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(code)
