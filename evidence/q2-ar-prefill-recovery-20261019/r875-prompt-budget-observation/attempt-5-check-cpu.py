# SPDX-License-Identifier: MIT
"""Actual focused C17 builds/runs; no CMake/CTest, model or device claim."""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

H=Path(__file__).resolve().parent;R=H.parents[2]
OUT=H/'attempt-5';OUT.mkdir()
assert all(os.environ.get(k)=='-1'for k in('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
cmake=(R/'CMakeLists.txt').read_text()
match=re.search(r'add_library\(lie_core STATIC\s+(.*?)\)',cmake,re.S);assert match
core=match.group(1).split();assert all(n.endswith('.c')for n in core)
assert all(n in core for n in('src/core_prompt.c','src/core_retire.c','src/core_control.c'))
archive=R/'build/q2-product-recovery-r372/liblie_core.a';assert archive.is_file()
graph={};cmake_files=[R/'CMakeLists.txt',*sorted((R/'cmake').rglob('*.cmake'))]
for file in cmake_files:
    for entry in re.finditer(r'target_link_libraries\((lie_[a-zA-Z0-9_]+)\s+(.*?)\)',file.read_text(),re.S):
        graph.setdefault(entry[1],set()).update(re.findall(r'\blie_[a-zA-Z0-9_]+\b',entry[2]))
seen=set();pending=['lie_core']
while pending:
    target=pending.pop()
    if target in seen:continue
    seen.add(target);pending+=list(graph.get(target,set()))
seen.remove('lie_core')
# The selected image decoder is an optional CPU dependency with external PNG/JPEG.
seen.add('lie_vision_image_decode')
assert not any(n.startswith(('lie_gufo','lie_cuda','lie_qwen'))for n in seen)
helpers=[archive.parent/('lib'+n+'.a')for n in sorted(seen)]
assert all(p.is_file()for p in helpers)
system_flags=shlex.split(subprocess.check_output(['pkg-config','--libs','json-c','libuv','openssl','libzstd','icu-uc','libpng','libjpeg'],text=True))
cc=shutil.which('clang');assert cc
tests={'budget':('tests/test_prompt_budget.c',True),
       'JSON':('tests/test_http_prompt_budget.c',False),
       'scheduler':('tests/test_core_scheduler.c',True),
       'context':('tests/test_context_profile.c',True)}
tracked=core+[n for n,_ in tests.values()]+['tests/fake_executor.c','tests/fake_executor.h',
    'src/worker_internal.h','include/lie/core.h','include/lie/prompt_budget.h',
    'src/http/prompt_budget_wire.c','src/http/prompt_budget_wire.h','src/http/telemetry_detail.c','CMakeLists.txt',str(Path(__file__).relative_to(R)),*[str(p.relative_to(R))for p in cmake_files[1:]]]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
pins={n:sha(R/n)for n in tracked};rows=[]


def save(passed):
    value=dict(passed=passed,scope='Real C17 core with synthetic provider; NOT-INFERENCE',
        rows=rows,source_sha256=pins,CPU_only=True,remote_access=False,GPU_used=False,
        model_inference=False,actual_CMake_or_CTest_executed=False,
        unchanged_CPU_dependency_archives={str(p.relative_to(R)):sha(p)for p in helpers},
        old_private_core_archive_linked=False,all_dependencies_sanitizer_instrumented=False,
        all_current_core_target_sources_compiled=len(core),future_grant=False)
    (OUT/'result.json').write_text(json.dumps(value,indent=2)+'\n')


def run(name,argv,seconds=60):
    with(OUT/(name+'.stdout')).open('xb')as out,(OUT/(name+'.stderr')).open('xb')as err:
        result=subprocess.run(argv,cwd=R,stdout=out,stderr=err,timeout=seconds)
    rows.append(dict(name=name,argv=argv,actual_exit_code=result.returncode))
    if result.returncode:
        save(False);print(json.dumps(dict(passed=False,failed_command=name,actual_exit_code=result.returncode)))
        raise SystemExit(result.returncode)


for mode in('normal','sanitized'):
    directory=OUT/mode;directory.mkdir()
    flags=['-std=c17','-D_POSIX_C_SOURCE=200809L','-DLIE_VISION=0','-DLIE_DS4_CACHE_POLICY=1',
        '-DLIE_MTP_CREDIT_WINDOW_CANDIDATE=0','-DLIE_DIRECTIONAL_STEERING=1','-DLIE_MTP=1','-DLIE_CACHE_UTILITY=1','-O1','-g','-ffunction-sections','-fdata-sections',
        '-I'+str(R/'include'),'-I'+str(R/'src'),'-I'+str(R/'src/http'),
        '-I'+str(R/'third_party/ryu'),'-I/usr/include/json-c']
    if mode=='sanitized':flags+=['-fsanitize=address,undefined','-fno-omit-frame-pointer']
    objects=[]
    for n,source in enumerate(core):
        obj=directory/(Path(source).name+'.o')
        run(mode+'-core-'+str(n),[cc,*flags,'-c',str(R/source),'-o',str(obj)])
        objects.append(str(obj))
    fake=directory/'fake_executor.o'
    run(mode+'-fake',[cc,*flags,'-c',str(R/'tests/fake_executor.c'),'-o',str(fake)])
    for name,(source,uses_core)in tests.items():
        executable=directory/name;mapping=directory/(name+'.map')
        dependencies=[*objects,str(fake),'-Wl,--start-group',*[str(p)for p in helpers],'-Wl,--end-group']if uses_core else[str(R/'src/http/prompt_budget_wire.c')]
        run(mode+'-'+name+'-link',[cc,*flags,str(R/source),*dependencies,
            '-Wl,--gc-sections','-Wl,-Map='+str(mapping),*system_flags,'-lpthread','-lm','-ldl','-o',str(executable)])
        if uses_core:
            # An unchanged helper may come from the archive; a private core
            # member must never satisfy this current-worker-layout fixture.
            text=mapping.read_text()
            stems={Path(x).name.removesuffix('.c')for x in core}
            pulled=re.findall(re.escape(str(archive))+r'\(([^)]+)\)',text)
            assert not any(member.removesuffix('.o').removesuffix('.c')in stems for member in pulled)
        run(mode+'-'+name+'-execute',[str(executable)],30)
    # Compile the real HTTP caller too; final server linkage/CTest is separate.
    run(mode+'-HTTP-caller-compile',[cc,*flags,'-c',str(R/'src/http/telemetry_detail.c'),
        '-o',str(directory/'telemetry_detail.o')])
assert all(sha(R/n)==pin for n,pin in pins.items())
save(True)
print(json.dumps(dict(passed=True,compiled_core_sources_per_configuration=len(core),
    configurations=2,actual_test_executions=len(tests)*2,actual_commands=len(rows),
    actual_CMake_or_CTest_executed=False,remote_access=False,GPU_used=False)))
