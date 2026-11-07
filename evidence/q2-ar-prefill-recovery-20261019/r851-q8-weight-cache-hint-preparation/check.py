# SPDX-License-Identifier: MIT
"""Actual host transport checks and local compile-only gfx1151 load sentinels."""
import hashlib
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
Q=ROOT/'tools/qualification'


def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def command(argv,label,env=None,expected=0):
    start=time.monotonic()
    child=subprocess.run(argv,capture_output=True,timeout=60,env=env)
    out=H/(label+'.stdout');err=H/(label+'.stderr')
    with out.open('xb')as f:f.write(child.stdout)
    with err.open('xb')as f:f.write(child.stderr)
    record=dict(argv=argv,actual_exit_code=child.returncode,expected_exit=expected,
                elapsed_s=time.monotonic()-start,stdout_sha256=sha(out),stderr_sha256=sha(err))
    with (H/'commands.jsonl').open('a')as f:f.write(json.dumps(record)+'\n')
    assert (child.returncode==expected if expected is not None else child.returncode!=0),record
    return child.stdout.decode()


def function(asm,name):
    marker=name+':'
    assert asm.count(marker)==1
    begin=asm.index(marker)
    end=re.search(r'(?m)^\.Lfunc_end\d+:',asm[begin:]);assert end
    return asm[begin:begin+end.end()]


def main():
    global H
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.output is not None:
        H=args.output.resolve()
        H.mkdir(parents=True,exist_ok=False)
    assert not(H/'verification.json').exists(),'Do not overwrite qualification'
    assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    (H/'check-source.py.exact').write_bytes(Path(__file__).read_bytes())
    command(['/usr/bin/clang','--version'],'compiler-version')
    helper=Q/'q8-weight-cache-hint-loads.h';test=Q/'test-q8-weight-cache-hint-loads.c'
    results=[]
    env=dict(os.environ,ASAN_OPTIONS='detect_leaks=1:halt_on_error=1',UBSAN_OPTIONS='halt_on_error=1')
    for language,compiler,std in [('c','/usr/bin/clang','c17'),('c++','/usr/bin/clang++','c++20')]:
        for enabled in (0,1):
            for san in (False,True):
                stem=language.replace('+','p')+'-'+str(enabled)+('-san'if san else'-normal')
                binary=H/stem
                argv=[compiler,'-x',language,'-std='+std,'-O3',
                      '-Wall','-Wextra','-Werror','-Wpedantic',
                      '-DLIE_Q8_WEIGHT_CACHE_HINT_ENABLED='+str(enabled),'-I'+str(Q),str(test),
                      str(Q/'q8-weight-cache-hint-host-adapter.c'),'-o',str(binary)]
                if san:argv+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
                command(argv,stem+'-compile')
                value=json.loads(command([str(binary)],stem+'-execute',env=env))
                assert value==dict(passed=True,hint_mode=enabled,scale_bit_checks=262144,
                                   code_word_checks=2097152,alignments=4,all_65536_scale_patterns=True,model_forward=False)
                results.append(dict(language=std,hint=enabled,sanitizers=san,**value))
    entries=[]
    for san in (False,True):
        label='entry-'+('san'if san else'normal')
        model=H/(label+'-c17-owner.o')
        flags=['-O3','-UNDEBUG','-Wall','-Wextra','-Werror','-I'+str(ROOT/'include')]
        if san:flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
        command(['/usr/bin/clang','-std=c17',*flags,'-c',str(ROOT/'src/models/qwen_vector.c'),
                 '-o',str(model)],label+'-C17-compile')
        binary=H/label
        command(['/usr/bin/clang++','-std=c++20',*flags,'-I'+str(Q),
                 '-DLIE_Q8_SCALE_ENTRY=lie_qualify_q8_weight_cache_hint',
                 '-DLIE_Q8_SCALE_KERNEL=mul_mat_vec_q8_k_weight_hint',
                 '-include',str(Q/'q8-weight-cache-hint-probe.h'),
                 str(ROOT/'tests/test_qwen_q8_compact_scale_binding.cpp'),str(model),
                 '-o',str(binary)],label+'-compile')
        value=json.loads(command([str(binary)],label+'-execute',env=env))
        assert value==dict(GPU_used=False,actual_3arg_launches=2,
                          pre_enqueue_refusals=40,sticky_error=True)
        entries.append(dict(sanitizers=san,host_launch_recorder=True,**value))
    spec=importlib.util.spec_from_file_location('weight_hint_composer',Q/'q8-weight-cache-hint-compose.py')
    composer=importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
    canonical=ROOT/'kernels/hip/qwen_flash/q8_k_cooperative_body.inc'
    vector=ROOT/'kernels/hip/qwen_flash/vector.hip'
    body=canonical.read_bytes();candidate,proof=composer.compose(body)
    negatives=[]
    def reject(name,raw):
        try:composer.compose(raw)
        except(ValueError,UnicodeDecodeError):negatives.append(name)
        else:raise AssertionError('Accepted source mutant: '+name)
    for i,(before,after)in enumerate(composer.EDITS):
        reject('missing-'+str(i),body.replace(before.encode(),b'/* missing load anchor */'))
        reject('duplicate-'+str(i),body+before.encode()+b'\n')
        reject('already-edited-'+str(i),body.replace(before.encode(),after.encode()))
    reject('already-composed',candidate)
    command([sys.executable,'-B',str(Q/'q8-weight-cache-hint-compose.py'),str(canonical),str(vector),str(H/'generated')],'compose')
    assert(H/'generated/q8-weight-cache-hint-body.inc').read_bytes()==candidate
    # A targeted load/codegen sentinel needs no ROCm SDK. This is not a compile
    # or resource qualification of the actual complete HIP numerical candidate.
    source=Q/'q8-weight-cache-hint-codegen.c';assemblies={};irs={}
    for enabled in (0,1):
        prefix=H/('sentinel-'+str(enabled))
        flags=['/usr/bin/clang','--target=amdgcn-amd-amdhsa','-mcpu=gfx1151',
            '-mno-wavefrontsize64','-mcumode','-nogpulib','-ffreestanding','-std=c17',
            '-O3','-Wall','-Wextra','-Werror','-I'+str(Q),'-DLIE_Q8_WEIGHT_CACHE_HINT_ENABLED='+str(enabled)]
        command(flags+['-S','-emit-llvm','-fno-discard-value-names',str(source),'-o',str(prefix)+'.ll'],'sentinel-'+str(enabled)+'-IR')
        command(flags+['-S',str(source),'-o',str(prefix)+'.s'],'sentinel-'+str(enabled)+'-ISA')
        irs[enabled]=Path(str(prefix)+'.ll').read_text();assemblies[enabled]=Path(str(prefix)+'.s').read_text()
    assert '!nontemporal'not in irs[0] and irs[1].count('!nontemporal')==2
    cache=[]
    for name in ['lie_q8_hint_code_probe','lie_q8_hint_scale_probe','lie_q8_hint_input_probe']:
        bodies={enabled:function(assemblies[enabled],name)for enabled in (0,1)}
        lines={enabled:[s.strip()for s in text.splitlines()if re.search(r'\b(?:global|flat|buffer)_load_',s)]for enabled,text in bodies.items()}
        assert lines[0]and lines[1]
        if name=='lie_q8_hint_input_probe':
            assert bodies[0]==bodies[1], 'Activation sentinel changed'
        else:
            assert all('slc'in s and'dlc'in s for s in lines[1]), 'Weight hint did not reach gfx1151 ISA'
            assert all('slc'not in s and'dlc'not in s for s in lines[0])
        cache.append(dict(function=name,control_loads=lines[0],hint_loads=lines[1],
                          full_asm_function_identical=bodies[0]==bodies[1]))
    # Refuse unsupported comparison values and compiler fallback before any use.
    for bad in ('2','-1'):
        command(['/usr/bin/clang','-std=c17','-O3','-I'+str(Q),
            '-DLIE_Q8_WEIGHT_CACHE_HINT_ENABLED='+bad,'-fsyntax-only',str(Q/'q8-weight-cache-hint-host-adapter.c')],'reject-hint-'+bad,expected=None)
        negatives.append('invalid-hint-'+bad)
    paths=[helper,test,Q/'q8-weight-cache-hint-host-adapter.c',source,canonical,vector,Q/'q8-weight-cache-hint-compose.py',
           Q/'q8-weight-cache-hint-probe.hip',Q/'q8-weight-cache-hint-probe.h',
           ROOT/'kernels/hip/qwen_flash/q8_compact_scales_entry.inc',Q/'q8-compact-scales-binding.h',Q/'q8-k-row-pairs-binding.h',
           Q/'q8_weight_cache_hint/CMakeLists.txt',ROOT/'tests/test_qwen_q8_compact_scale_binding.cpp',
           ROOT/'src/models/qwen_vector.c']
    out=dict(passed=True,CPU_only=True,source_sha256=sha(Path(__file__)),
        source_sha256_map={str(p.relative_to(ROOT)):sha(p)for p in paths},
        compiler_sha256=sha(Path('/usr/bin/clang')),actual_host_executions=results,
        actual_C17_owner_and_CXX20_entry_tests=entries,
        standalone_CMake_recipe_prepared=True,standalone_CMake_configured=False,
        reversible_native_body_composition=proof,negative_controls=negatives,
        compiled_local_gfx1151_load_sentinels=cache,
        local_sentinel_is_not_complete_HIP_or_loaded_GPU_evidence=True,
        actual_numerical_HIP_candidate_compiled=False,actual_model_caller_changed=False,
        numerical_GPU_parity_verified=False,performance_measured=False,
        Mini_R848_unchanged=True,new_GPU_window=False,future_grant=False)
    (H/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('source_sha256_map','actual_host_executions')}))


if __name__=='__main__':main()
