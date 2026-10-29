# SPDX-License-Identifier: MIT
"""Compiler/CPU-only Q8 resource intake; never initialize or benchmark a GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r575-ssm-q8-address-preparation'
B=R/'build/q2-ssm-q8-address-r575'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


reuse_build=sys.argv[1:]==['--audit-existing']
assert not sys.argv[1:] or reuse_build
commands=[]
if reuse_build:
    first=json.loads((H/'first-analysis-failure.json').read_bytes())
    assert first['actual_exit_code']==1 and first['compilation_and_CPU_tests_passed']
    assert sha(H/'commands.json')==first['commands_sha256']
    for name,value in first['source_sha256'].items():assert sha(R/name)==value,name
    assert sha(R/first['object']['path'])==first['object']['sha256']
    assert sha(H/'images/co00.hsaco')==first['image_sha256']
    assert sha(H/'probe.ll')==first['IR_sha256']
    commands=json.loads((H/'commands.json').read_bytes())


def run(label,argv):
    if reuse_build:
        saved=next(row for row in commands if row['label']==label)
        assert saved['argv']==argv and saved['actual_exit_code']==0
        print(label,'reuse accepted exit0',flush=True)
        return
    with (H/(label+'.log')).open('xb') as log:
        result=subprocess.run(argv,cwd=R,stdout=log,stderr=subprocess.STDOUT,timeout=600)
    commands.append(dict(label=label,argv=argv,actual_exit_code=result.returncode))
    (H/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    print(label,result.returncode,flush=True)
    if result.returncode: raise SystemExit(result.returncode)


run('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification/ssm_q8_address'),
    '-B',str(B),'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
    '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON'])
run('build',['cmake','--build',str(B),'--parallel','2'])
run('CTest',['ctest','--test-dir',str(B),'-V','--output-on-failure'])
compile_rows=json.loads((B/'compile_commands.json').read_bytes())
command=shlex.split(next(row['command'] for row in compile_rows if row['file'].endswith('ssm-q8-address-compile.hip')))
out=command.index('-o');del command[out:out+2];command.remove('-c')
run('device-IR',command+['--offload-device-only','-S','-emit-llvm','-o',str(H/'probe.ll')])
ir=(H/'probe.ll').read_text()
assert 'llvm.amdgcn.raw.ptr.buffer.load.v4i32' in ir and 'llvm.amdgcn.raw.ptr.buffer.load.i16' in ir
assert 'llvm.amdgcn.make.buffer.rsrc' in ir
assert '822099968' in ir or '0x31004000' in ir
calls=[line.strip() for line in ir.splitlines() if 'call ' in line and ('raw.ptr.buffer.load' in line or 'make.buffer.rsrc' in line)]
assert len(calls)==4 and all('align ' not in line for line in calls if 'raw.ptr.buffer.load' in line)
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
spec=importlib.util.spec_from_file_location('q8_resource_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
obj=next(B.glob('CMakeFiles/ssm_q8_address_probe.dir/**/*.hip.o'))
images=sorted((H/'images').glob('co*.hsaco')) if reuse_build else extract_codeobjects(obj,H/'images')
assert len(images)==1;image=images[0]
metadata=isa.metadata([image]);assert len(metadata)==2
resources={}
for meta in metadata:
    symbol=meta['.name'];role='buffer' if 'ILb1E' in symbol else 'global'
    assert ('ILb1E' if role=='buffer' else 'ILb0E') in symbol and role not in resources
    assert meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
    assert meta['.private_segment_fixed_size']==meta['.group_segment_fixed_size']==0
    # Explicit pointers occupy16bytes. HIP adds its256byte implicit frame
    # because this diagnostic uses runtime blockDim; never confuse the two.
    expected_args=[dict(**{'.actual_access':access,'.address_space':'global',
        '.offset':offset,'.size':8,'.value_kind':'global_buffer'})
        for access,offset in [('read_only',0),('write_only',8)]]
    for kind,offset,size in [('block_count_x',16,4),('block_count_y',20,4),('block_count_z',24,4),
        ('group_size_x',28,2),('group_size_y',30,2),('group_size_z',32,2),
        ('remainder_x',34,2),('remainder_y',36,2),('remainder_z',38,2),
        ('global_offset_x',56,8),('global_offset_y',64,8),('global_offset_z',72,8),('grid_dims',80,2)]:
        expected_args.append({'.offset':offset,'.size':size,'.value_kind':'hidden_'+kind})
    assert meta['.kernarg_segment_size']==272 and meta['.args']==expected_args
    start,size,_=function_extent(image,symbol)
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151',
        '--start-address='+str(start),'--stop-address='+str(start+size),'--disassemble-symbols='+symbol,
        '-d',str(image)],text=True)
    (H/(role+'-ISA.txt')).write_text(text)
    counts=count_function(image,symbol,text);assert counts['full_function_byte_coverage']
    resources[role]=dict(metadata=meta,ISA=counts)
buffer=resources['buffer']['ISA']['instructions']
assert buffer.get('buffer_load_b128')==2
assert sum(count for name,count in buffer.items() if name.startswith('buffer_load') and name!='buffer_load_b128')==1
assert sum(count for name,count in buffer.items() if name.startswith('global_load'))==0
global_ops=resources['global']['ISA']['instructions']
assert sum(count for name,count in global_ops.items() if name.startswith('global_load'))>=3
assert sum(count for name,count in global_ops.items() if name.startswith('buffer_load'))==0
tests=(H/'CTest.log').read_text()
assert '100% tests passed out of 2' in tests
rows=[json.loads(line.split(': ',1)[1]) for line in tests.splitlines() if re.match(r'^[12]: \{',line)]
assert len(rows)==2 and rows[0]==rows[1]
assert rows[0]['unique_Q8_blocks']==1310720 and rows[0]['scale_code_loads']==3932160
sources=['tools/qualification/ssm-q8-address.h','tools/qualification/ssm-q8-buffer-load.hpp',
    'tools/qualification/ssm-q8-address-compile.hip','tools/qualification/test-ssm-q8-address.c',
    'tools/qualification/ssm_q8_address/CMakeLists.txt','tools/qualification/ssm-q8-address-prepare.py']
sdk=['/opt/rocm/include/ck/ck.hpp','/opt/rocm/include/ck/utility/amd_buffer_addressing_builtins.hpp']
record=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    numerical_shader_modified=False,normal_default_changed=False,original_raw_bytes_transported_on_GPU=False,
    explicit_kernel_argument_bytes=16,HIP_implicit_argument_bytes=256,full_metadata_argument_bytes=272,
    first_checker_exit_code=1,first_checker_source_and_failure_retained=True,
    accepted_compile_and_CPU_checks_reused=reuse_build,
    actual_GPU_byte_transport_qualified=False,compiler_only_probe=True,CPU_CTests=2,ASan_UBSan_LSan=True,
    CPU_offset_checks=rows[0],resource_flags='0x31004000',buffer_extent_bytes=44564480,
    exact_typed_builtin_calls=calls,no_fabricated_load_alignment=True,
    no_CK_dependency=True,external_code_copied=False,
    SDK_reference_sha256={name:sha(name) for name in sdk},
    SDK_version=(Path('/opt/rocm/.info/version')).read_text().strip(),
    compiler_version=subprocess.check_output(['/opt/rocm/llvm/bin/clang++','--version'],text=True),
    object=dict(path=str(obj.relative_to(R)),sha256=sha(obj)),
    image=dict(path=str(image.relative_to(R)),sha256=sha(image),bytes=image.stat().st_size),
    resources=resources,source_sha256={name:sha(R/name) for name in sources},
    next='Qualify full integer raw-byte transport with true2byte alignment, then bind the isolated Q8-load mechanism to the native numerical SSM body and exact outputs. No timing/default or model claim from compiler support.',future_grant=False)
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,buffer_load_b128=buffer['buffer_load_b128'],CPU_unique_blocks=1310720,
    resources={role:dict(VGPR=row['metadata']['.vgpr_count'],SGPR=row['metadata']['.sgpr_count'],packets=row['ISA']['instruction_packets']) for role,row in resources.items()})),flush=True)
