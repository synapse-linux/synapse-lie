# SPDX-License-Identifier: MIT
from pathlib import Path
import ast,hashlib,io,json,tarfile
R=Path.cwd();E=R/'evidence/q2-ar-prefill-recovery-20261019';H=E/'r866-mini-context-server-build';O=E/'r863-q8-weight-hint-model-build';P=E/'r790-mtp-matrix-views-normal-build-r2'
read=lambda p:json.loads(Path(p).read_bytes());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(P/'masked-build-plan.json');w=P/p['label']/'workspace';parent=read(w/'build-receipt.json')
remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')
old=read(O/'validation-fixture.json');oldlabel=old['label'];label='lie-mini-context-server-build-20261107-r866';schema='synapse-lie.mini-context-server-build.v1'
sdk={x['path']:x for x in old['installed_files']}
refs=set()
recipe=parent['link_commands']['server']
for x in recipe['argv']:
 if x.endswith(('.o','.a')) and not x.startswith('-'):refs.add(str(Path(x) if x.startswith('/') else Path(recipe['cwd'])/x))
known=[(str(remote/p['label']/'workspace'),w),(str(remote/'lie-q8-cu-normal-build-20261105-r757/workspace'),E/'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'),(str(remote/'lie-attention-tagged-normal-build-20261105-r718-r2/workspace'),R)]
pins=[]
for name in sorted(refs):
 match=[f/str(Path(name).relative_to(prefix)) for prefix,f in known if name.startswith(prefix+'/')];assert len(match)==1 and match[0].is_file(),name
 f=match[0];row=dict(path=name,sha256=sha(f),bytes=f.stat().st_size);pins.append(row)
 if name in sdk:assert sdk[name]==row
 sdk[name]=row
files={str(f.relative_to(R)) for f in (R/'include').rglob('*.h')}|{str(f.relative_to(R)) for f in (R/'src/http').glob('*.h')}|{'src/http/response.c','tests/test_http_errors.c','LICENSE'}
mapping={name:R/name for name in files};mapping.update({'build-server.py':H/'build-server.py','parent-build-receipt.json':w/'build-receipt.json'})
contract=dict(retained_link_inputs=pins,source_sha256={n:sha(f) for n,f in mapping.items() if f.suffix in ['.c','.h','.py']},parent_server_sha256=parent['binaries']['server']['sha256'],HTTP_fix_commit='525639a189a82d735c78fe74d3bed7e34104a380',numerical_compilation=False)
cmake='''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.20)
project(mini_http_fix C)
enable_testing()
foreach(mode normal sanitized)
 add_executable(http-errors-${mode} ../src/http/response.c ../tests/test_http_errors.c)
 set_target_properties(http-errors-${mode} PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS OFF)
 target_compile_definitions(http-errors-${mode} PRIVATE _POSIX_C_SOURCE=200809L)
 target_include_directories(http-errors-${mode} PRIVATE ../include ../src)
 target_compile_options(http-errors-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
 target_link_options(http-errors-${mode} PRIVATE -Wl,--gc-sections)
 target_link_libraries(http-errors-${mode} PRIVATE json-c)
 if(mode STREQUAL "sanitized")
  target_compile_options(http-errors-${mode} PRIVATE -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined)
  target_link_options(http-errors-${mode} PRIVATE -fsanitize=address,undefined)
 endif()
 add_test(NAME http-errors-${mode} COMMAND http-errors-${mode})
 set_tests_properties(http-errors-${mode} PROPERTIES ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1;ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1" TIMEOUT 60)
endforeach()
'''
data={n:f.read_bytes() for n,f in mapping.items()};data['contract.json']=(json.dumps(contract,indent=2)+'\n').encode();data['host-tests/CMakeLists.txt']=cmake.encode()
(H/'package').mkdir()
with tarfile.open(H/'package/workspace.tar.gz','w:gz') as t:
 for name,bits in sorted(data.items()):
  i=tarfile.TarInfo(name);i.size=len(bits);i.mode=0o400;t.addfile(i,io.BytesIO(bits))
manifest={n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in sorted(data.items())}
(H/'package/workspace-inputs.json').write_text(json.dumps(manifest,indent=2)+'\n');(H/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
for n in ['build-controller.py','owned-build-helpers.py','helper-preservation.json','build-case.py','launch-build.py','drive-build.py','external-build-check.py','collect-build.py','safe-extraction.py','observe-live.py','test-build-method.py']:
 s=(O/n).read_text().replace(oldlabel,label).replace(old['schema'],schema)
 if n=='build-case.py':s=s.replace('build-model.py','build-server.py')
 if n=='build-controller.py':
  lines=s.splitlines(keepends=True);node=next(x for x in ast.parse(s).body if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='INSTALLED' for y in x.targets));lines[node.lineno-1:node.end_lineno]=['INSTALLED = '+repr(sorted(sdk))+'\n'];s=''.join(lines)
 (H/n).write_text(s)
old.update(label=label,schema=schema,installed_files=[sdk[x] for x in sorted(sdk)])
for n in old['local_inputs']:
 f=H/('package/'+n if n.startswith('workspace') else n);old['local_inputs'][n]=str(f.relative_to(R));old['staged_sha256'][n]=sha(f);old['staged_sizes'][n]=f.stat().st_size
old['runner_source_sha256']=sha(H/'build-controller.py');old['local_source_inventory_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
(H/'validation-fixture.json').write_text(json.dumps(old,indent=2)+'\n')
print(json.dumps(dict(passed=True,files=len(data),retained_inputs=len(pins),SDK_pins=len(sdk),GPU_used=False)))
