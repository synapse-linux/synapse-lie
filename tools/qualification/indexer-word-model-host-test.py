# SPDX-License-Identifier: MIT
"""Compile C17 policy, exact HIP host body and actual composed model expressions.

This is GPU-masked CPU control-flow/lifetime qualification. It does not compile
HIP, run a numerical kernel, qualify model output or measure performance.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess


def run(root,parent,output):
    if any(os.environ.get(k)!='-1' for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')):
        raise ValueError('Model host fixture requires masked GPU visibility')
    output.mkdir(parents=True,exist_ok=False)
    here=root/'tools/qualification'
    spec=importlib.util.spec_from_file_location('compose',here/'indexer-word-model-compose.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    generated,proof=mod.compose(root,parent.read_bytes())
    (output/'executor.cpp').write_bytes(generated)
    (output/'caller.inc').write_bytes(mod.probe(root,generated))
    (output/'composition.json').write_text(json.dumps(proof,indent=2)+'\n')
    journal=[]
    def command(label,argv):
        argv=list(map(str,argv))
        with (output/(label+'.stdout')).open('xb') as so,(output/(label+'.stderr')).open('xb') as se:
            result=subprocess.run(argv,cwd=root,stdout=so,stderr=se,timeout=120,
                env={**os.environ,'ASAN_OPTIONS':'detect_leaks=1:abort_on_error=1',
                     'UBSAN_OPTIONS':'halt_on_error=1'})
        journal.append(dict(label=label,argv=argv,actual_exit_code=result.returncode))
        (output/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
        if result.returncode:raise SystemExit(result.returncode)
    command('composition-controls',['python3','-B',here/'test-indexer-word-model-compose.py',
        '--root',root,'--parent',parent])
    tests=0
    for mode in ('normal','sanitized'):
        common=['-UNDEBUG','-Wall','-Wextra','-Werror','-g','-fno-fast-math','-ffp-contract=off',
                '-I'+str(root/'include'),'-I'+str(root/'kernels/hip/qwen_flash')]
        flags=['-O3'] if mode=='normal' else ['-O1','-fsanitize=address,undefined',
                '-fno-omit-frame-pointer','-fno-pie']
        objects=[]
        for name in ('qwen_indexer','qwen_indexer_pair','qwen_indexer_mark'):
            source=root/'src/models'/(name+'.c');target=output/(mode+'-'+name+'.o')
            command(mode+'-'+name,['gcc','-std=c17',*common,*flags,
                '-MD','-MF',str(target)+'.d','-c',source,'-o',target]);objects.append(target)
        for name,source in [('policy',root/'tests/test_qwen_indexer_mark.c'),
                            ('entry',here/'test-indexer-word-model-entry.cpp')]:
            target=output/(name+'-'+mode)
            compiler=['gcc','-std=c17'] if name=='policy' else ['g++','-std=c++20']
            command(mode+'-'+name+'-link',[*compiler,*common,*flags,
                '-MD','-MF',str(target)+'.d',source,*objects,
                *(['-no-pie'] if mode=='sanitized' else []),'-o',target])
            command(mode+'-'+name+'-run',[target]);tests+=1
        for kind,defs in (
            ('private',['-DLIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1',
                        '-DLIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=1',
                        '-DTEST_CARRY_ENTRY=1','-DTEST_WORD_ENTRY=1']),
            ('normal',['-DLIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1','-DTEST_CARRY_ENTRY=1']),
            ('unqualified',[])):
            target=output/(mode+'-'+kind)
            # Compile at O0 so missing target definitions cannot be hidden by DCE.
            command(mode+'-'+kind+'-link',['g++','-std=c++20',*common,*flags,'-O0',*defs,
                '-DLIE_INDEXER_WORD_MODEL_CALLER="'+str(output/'caller.inc')+'"',
                '-MD','-MF',str(target)+'.d',here/'test-indexer-word-model-dispatch.cpp',*objects,
                *(['-no-pie'] if mode=='sanitized' else []),'-o',target])
            for override in ('unset','0','1','invalid'):
                command(mode+'-'+kind+'-'+override,[target,override]);tests+=1
    dependencies={parent.resolve()}
    for file in output.glob('*.d'):
        for name in file.read_text().replace('\\\n','').split(':',1)[1].split():
            path=Path(name);dependencies.add((path if path.is_absolute() else root/path).resolve())
    for name in ('indexer_float_carry.hip','indexer_query_pair.hip','indexer_word_model.hip',
                 'indexer_word_model_entry.inc'):
        dependencies.add(root/'kernels/hip/qwen_flash'/name)
    dependencies.add(root/'adapters/gufo-state/qwen-indexer-word-candidate-edits.json')
    pins={str(p):dict(bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())for p in sorted(dependencies)}
    result=dict(passed=True,actual_commands=len(journal),CPU_test_executions=tests,
        composition=proof,normal_exit=0,ASan_UBSan_LSan_exit=0,compiler_dependencies=pins,
        HIP_compiled=False,full_model_compiled=False,GPU_used=False,
        numerical_outputs_qualified=False,performance_measured=False,
        normal_default_changed=False,future_grant=False)
    (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('compiler_dependencies','composition')}))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--parent',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();run(args.root.resolve(),args.parent.resolve(),args.output.resolve())
