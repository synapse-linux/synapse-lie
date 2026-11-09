# SPDX-License-Identifier: MIT
"""Fresh retry; preserve all R898 sources, failure and original input custody."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
A=H.parent/'r898-original-f32-numerical';B=H.parent/'r897-original-f32-matched-build-kit'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=read(A/'window-plan.json');old_label=old['label'];label='lie-original-f32-numerical-20261109-r899'
prior=A/old_label;remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')
assert read(A/'verification.json')['external_passed'] and not read(A/'verification.json')['passed']
base=B/read(B/'masked-build-plan.json')['label'];build=read(base/'workspace/build/build-result.json')
commands=read(base/'workspace/build/numerical-client/commands.json')[-2:]
old_dir=str(remote/read(B/'masked-build-plan.json')['label']/'workspace/build/numerical-client')
recipe=[]
for row in commands:
 argv=[x.replace(old_dir,'<ROOT>/build') for x in row['argv']]
 if row['name']=='compile':
  argv[argv.index('-c')+1]='<ROOT>/qwen_f32_stack_gpu.c'
 recipe.append(dict(name=row['name'],argv=argv,cwd=row['cwd']))
for n in ['owned-helpers.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py','review.py']:
 text=(A/n).read_text().replace(old_label,label)
 (H/n).write_text(text)
for src,dst in [('tools/qualification/qwen_f32_stack_gpu.c','qwen_f32_stack_gpu.c'),('tools/qualification/qwen_f32_stack_oracle.h','qwen_f32_stack_oracle.h'),('tools/qualification/qwen_f32_stack_build.py','build-method.py'),('tools/qualification/hip_codeobjects.py','hip_codeobjects.py')]:shutil.copyfile(R/src,H/dst)
client=build['numerical_client'];installed={x['path']:dict(x)for x in old['installed_files']}
for n,pin in client['actual_compile_dependency_sha256'].items():installed.setdefault(n,dict(path=n,bytes=1,sha256=pin))
for n,pin in client['actual_link_dependency_sha256'].items():installed.setdefault(n,dict(path=n,bytes=1,sha256=pin))
strong=read(prior/'strong-closure.json');reused={}
for n in ['inputs/inputs.json','inputs/router.original-f32.bin','inputs/alpha-beta.original-f32.bin']:
 assert sha(prior/n)==strong['artifact_hashes'][n]
 source=str(remote/old_label/n);pin=strong['artifact_hashes'][n]
 installed[source]=dict(path=source,bytes=(prior/n).stat().st_size,sha256=pin)
 reused[n]=dict(path=source,sha256=pin,bytes=(prior/n).stat().st_size)
new_staged={'core-case.py','review.py','window-runner.py','owned-helpers.py','build-client.py','build-method.py','hip_codeobjects.py','qwen_f32_stack_gpu.c','qwen_f32_stack_oracle.h'}
text=(A/'window-runner.py').read_text().replace(old_label,label)
lines=text.splitlines(True)
for node in ast.parse(text).body:
 if isinstance(node,ast.Assign)and node.targets[0].id in ('STAGED','INSTALLED'):
  key=node.targets[0].id;lines[node.lineno-1:node.end_lineno]=[key+' = '+repr(new_staged if key=='STAGED'else list(installed))+'\n']
text=''.join(lines)
text=text.replace("assert plan['numerical_client_sha256'] == 'b705fc7a77edfe23571ce395a0d23ff019e87d77342e6e8f9e4da747cf62e7ab'", "assert plan['numerical_client_sha256'] is None\n    assert plan['new_host_compile_or_link'] is True")
text=text.replace("    assert plan['numerical_client'] == "+repr(old['numerical_client']), "    assert plan['numerical_client'] == "+repr(str(remote/label/'build/qwen-f32-stack-gpu')))
(H/'window-runner.py').write_text(text)
text=(A/'core-case.py').read_text()
start=text.index("    assert sha(Path(plan['numerical_client']))")
end=text.index('    result = dict(passed=False',start)
prefix='''    for name, pin in plan['staged_sha256'].items():
        assert sha(root / name) == pin, name
    env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
    with(root/'client-build.stdout').open('xb')as output,(root/'client-build.stderr').open('xb')as errors:
        built=subprocess.run([sys.executable,'-B',str(root/'build-client.py'),str(root)],env=env,stdout=output,stderr=errors,timeout=180)
    assert built.returncode==0,'Corrected client build failed'
    client_build=read(root/'client-build-result.json');assert client_build['passed']
    expected_client=client_build['binary_sha256']
    assert sha(Path(plan['numerical_client']))==expected_client
    (root/'inputs').mkdir()
    import shutil
    for name,row in plan['reused_inputs'].items():
        source=Path(row['path']);assert source.stat().st_size==row['bytes'] and sha(source)==row['sha256']
        shutil.copyfile(source,root/name)
        assert sha(root/name)==row['sha256']
'''
text=text[:start]+prefix+text[end:]
text=text.replace("assert sha(Path(plan['numerical_client'])) == plan['numerical_client_sha256']", "assert sha(Path(plan['numerical_client'])) == expected_client")
(H/'core-case.py').write_text(text)
# The independent review additionally requires the real corrected compile/link.
text=(H/'review.py').read_text().replace("    case = read(root / 'case-result.json')", """    built=read(root/'client-build-result.json')
    assert built['passed'] and built['GPU_masked'] and not built['numerical_GPU_units_compiled']
    assert len(built['commands'])==2 and all(x['actual_exit_code']==0 for x in built['commands'])
    assert built['embedded_images_exact'] and len(built['embedded_image_sha256'])==6
    assert built['embedded_image_sha256']==plan['expected_fixture_image_sha256']
    assert built['fixed_client_source_sha256']==plan['staged_sha256']['qwen_f32_stack_gpu.c']
    case = read(root / 'case-result.json')""")
(H/'review.py').write_text(text)
plan=dict(old)
plan.update(label=label,numerical_client=str(remote/label/'build/qwen-f32-stack-gpu'),numerical_client_sha256=None,
 previous_registry_event=read(A/'external-check.json')['registry_tail'],
 previous_registry_sha256=None,new_host_compile_or_link=True,new_numerical_GPU_compile=False,
 original_model_payload_bytes_read=0,catalog_read_limit_bytes=0,reused_inputs=reused,
 numerical_client_commands=recipe,expected_fixture_image_sha256=client['embedded_image_sha256'],
 external_compile_dependency_sha256=client['actual_compile_dependency_sha256'],
 external_link_dependency_sha256=client['actual_link_dependency_sha256'],
 fixed_client_source_sha256=sha(H/'qwen_f32_stack_gpu.c'),
 authorization_basis='Standing owner authorization; one corrected C17 fixture compile/link masked, then exact 48-case numerical retry. Reuse verified R898 bounded original inputs, no new GGUF read. Owner-waived leases/ports, fresh live admission/thermal/retirement, no future grant.')
plan.pop('original_inputs',None)
plan['local_inputs']={n:str((H/n).relative_to(R))for n in new_staged}
plan['staged_sha256']={n:sha(H/n)for n in new_staged}
plan['staged_sizes']={n:(H/n).stat().st_size for n in new_staged}
plan['installed_files']=list(installed.values());plan['test_fixture_only_not_admission']=True
(H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(prepared=True,cases=48,masked_host_compiles=1,masked_links=1,reused_original_input_bytes=6236160,new_GGUF_payload_read=0,remote_stage=False)))
