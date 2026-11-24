# SPDX-License-Identifier: MIT
"""Actual source-bound enqueue fixtures; no HIP compile, model or remote work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
E=H.parent
R=H.parents[2]
B=R/'build/q2-indexer-word-entry-r827'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
    assert not B.exists()
    B.mkdir(parents=True)
    commands=[]

    def run(label,argv,want=0,env=None):
        with(H/(label+'.stdout')).open('xb')as out,(H/(label+'.stderr')).open('xb')as err:
            code=subprocess.run(list(map(str,argv)),cwd=R,stdout=out,stderr=err,env=env,timeout=120).returncode
        commands.append(dict(label=label,argv=list(map(str,argv)),actual_exit_code=code,expected_exit_code=want))
        (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
        assert code==want,(label,code,want)
        return(H/(label+'.stdout')).read_text()

    composer=R/'tools/qualification/indexer-word-mark-compose.py'
    extractor=R/'tools/qualification/indexer-word-host-entry.py'
    composed=B/'composed'
    base=[sys.executable,'-B',composer,'--parent',R/'kernels/hip/qwen_flash/indexer.hpp','--output',composed]
    composition=json.loads(run('compose-first',base))
    old=read(E/'r826-indexer-word-mark-preparation-coverage/analysis.json')
    assert composition['generated_sha256']==old['generated_source_sha256']
    initial={p.name:(p.stat().st_ino,p.stat().st_mtime_ns,sha(p))for p in composed.iterdir()}
    assert json.loads(run('compose-reuse-exact',base+['--reuse-exact']))==composition
    assert initial=={p.name:(p.stat().st_ino,p.stat().st_mtime_ns,sha(p))for p in composed.iterdir()}
    run('compose-no-overwrite',base,1)
    extra=composed/'unexpected';extra.write_text('synthetic negative input\n')
    run('compose-unexpected-file',base+['--reuse-exact'],1);extra.unlink()
    hip=composed/'indexer-word-mark.hip';raw=hip.read_bytes()
    hip.write_bytes(bytes([raw[0]^1])+raw[1:])
    run('compose-changed-body',base+['--reuse-exact'],1);hip.write_bytes(raw)
    entry=B/'entry.inc'
    args=[sys.executable,'-B',extractor,'--source',hip,'--output',entry]
    entry_receipt=json.loads(run('entry-first',args))
    entry_identity=(entry.stat().st_ino,entry.stat().st_mtime_ns,sha(entry))
    assert json.loads(run('entry-reuse-exact',args+['--reuse-exact']))==entry_receipt
    assert entry_identity==(entry.stat().st_ino,entry.stat().st_mtime_ns,sha(entry))
    run('entry-no-overwrite',args,1)
    original_entry=entry.read_bytes()
    entry.write_bytes(original_entry+b'changed\n')
    run('entry-changed-body',args+['--reuse-exact'],1);entry.write_bytes(original_entry)
    results={}
    objects={}
    for mode in ['normal','sanitized']:
        target=B/mode;target.mkdir()
        flags=['-O2']if mode=='normal'else['-O1','-g','-fno-omit-frame-pointer','-fsanitize=address,undefined']
        obj=[]
        for name in ['qwen_indexer','qwen_indexer_pair']:
            p=target/(name+'.o')
            run('compile-'+mode+'-'+name,['cc','-std=c17','-UNDEBUG','-Wall','-Wextra','-Werror',*flags,'-I',R/'include','-c',R/('src/models/'+name+'.c'),'-o',p])
            obj.append(p)
        objects[mode]=obj
        argv=['c++','-std=c++20','-UNDEBUG','-Wall','-Wextra','-Werror',*flags,'-I',R/'include',
              '-DLIE_INDEXER_WORD_ENTRY="'+str(entry)+'"',R/'tests/test_qwen_indexer_word_entry.cpp',*obj,'-o',target/'probe']
        run('link-entry-'+mode,argv)
        env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
        results[mode]=json.loads(run('run-entry-'+mode,[target/'probe'],env=env))
    assert results['normal']==results['sanitized'] and results['normal']['passed']
    assert results['normal']['refused_bindings']>=32
    mutants=[('unguarded',b'  if (!lie_qwen_indexer_float_carry_plan_make(binding, &plan)) return false;\n',b''),
             ('wrong-grid',b'dim3(plan.mark.x)',b'dim3(plan.mark.x+1)'),
             ('swapped-scalars',b'binding->ratio, binding->budget',b'binding->budget, binding->ratio'),
             ('wrong-kernel',b'IndexerWordMarkKernel',b'IndexerWrongMarkKernel')]
    for name,before,after in mutants:
        assert original_entry.count(before)==1
        path=B/(name+'.inc');path.write_bytes(original_entry.replace(before,after))
        exe=B/(name+'-probe')
        run('compile-mutant-'+name,['c++','-std=c++20','-O2','-UNDEBUG','-Wall','-Wextra','-Werror','-I',R/'include',
            '-DLIE_INDEXER_WORD_ENTRY="'+str(path)+'"',R/'tests/test_qwen_indexer_word_entry.cpp',*objects['normal'],'-o',exe])
        run('reject-mutant-'+name,[exe],7)
    plan=read(E/'r822-q8-compatible-model256k/window-plan.json')
    assert all(sha(R/name)==digest for name,digest in plan['source_sha256'].items())
    sources=[Path(__file__),composer,extractor,R/'tests/test_qwen_indexer_word_entry.cpp',
             R/'tools/qualification/indexer_word/CMakeLists.txt',R/'include/lie/qwen_indexer_pair.h',
             R/'include/lie/qwen_indexer.h',R/'src/models/qwen_indexer.c',R/'src/models/qwen_indexer_pair.c']
    out=dict(passed=True,source_sha256={str(p.relative_to(R)):sha(p)for p in sources},
        same_HIP_numerical_source_as_R826=True,generated_HIP_sha256=sha(hip),entry_sha256=sha(entry),
        actual_C17_binding_and_source_bound_host_entry=results['normal'],
        ASan_UBSan_LSan1_passed=True,wrong_host_entries_refused=[x[0]for x in mutants],
        actual_nonzero_fixture_exits_preserved=True,exact_reuse_preserves_files=True,
        source_CLI_negative_controls=5,actual_CTest_executed=False,actual_HIP_compiled=False,
        GPU_used=False,model_selection_qualified=False,normal_provider_or_selector_changed=False,
        R822_frozen_source_pins_exact=True,normal_selected='R757',future_grant=False)
    (H/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k!='source_sha256'}))


if __name__=='__main__':main()
