# SPDX-License-Identifier: MIT
"""Masked compile/link of one F32 leaf and its shared caller; no binary run."""
from collections import Counter
import hashlib,importlib.util,json,os,shlex,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(root/'plan.json');assert sha(root/'plan.json')==read(root/'admission.json')['plan_sha256']
assert all(os.environ.get(x)=='-1'for x in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
out=root/'build';(out/'include/lie').mkdir(parents=True)
for name in ('qwen_f32_projection.h','hip_qwen_f32_projection.h'):
 (out/'include/lie'/name).write_bytes((root/name).read_bytes())

def dependencies(path,cwd):
 raw=path.read_text().replace('\\\n',' ');lines=[x.strip()for x in raw.splitlines()if x.strip()]
 assert lines and ':'in lines[0]
 assert all(':'in x and not x.split(':',1)[1].strip()for x in lines[1:])
 return sorted({str((Path(cwd)/x).absolute())for x in shlex.split(lines[0].split(':',1)[1])})

def run(name,argv,cwd):
 argv=[x.replace('<ROOT>',str(root))for x in argv]
 with(out/(name+'.stdout')).open('xb')as stdout,(out/(name+'.stderr')).open('xb')as stderr:
  result=subprocess.run(argv,cwd=cwd,stdout=stdout,stderr=stderr,timeout=180)
 journal.append(dict(name=name,argv=argv,cwd=cwd,actual_exit_code=result.returncode))
 (out/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
 assert result.returncode==0,name
 return argv

journal=[];dependency_pins={};result=dict(passed=False,GPU_masked=True,model_inference=False,future_grant=False)
try:
 for row in p['build_commands']:
  argv=[x.replace('<ROOT>',str(root))for x in row['argv']]
  if row['kind']=='compile':
   dep=str(out/(row['name']+'-pre.d'));pre=list(argv)
   for option in ('-o','-MF'):
    index=pre.index(option);del pre[index:index+2]
   pre.remove('-c');pre.remove('-MD');pre+=['-M','-MF',dep]
   run(row['name']+'-headers',pre,row['cwd'])
   pins={name:sha(Path(name))for name in dependencies(Path(dep),row['cwd'])}
   assert sum(Path(name).stat().st_size for name in pins)<64*1024**2
  else:pins={}
  actual=run(row['name'],row['argv'],row['cwd'])
  if row['kind']=='compile':
   post=dependencies(Path(actual[actual.index('-MF')+1]),row['cwd'])
   assert set(post)==set(pins),'Compiler dependency set changed'
   assert all(sha(Path(name))==pin for name,pin in pins.items())
   dependency_pins[row['name']]=pins
  else:
   path=Path(next(x.split('=',1)[1]for x in actual if x.startswith('-Wl,--dependency-file=')))
   dependency_pins[row['name']]={name:sha(Path(name))for name in dependencies(path,row['cwd'])}
 spec=importlib.util.spec_from_file_location('current_codeobject_reader',root/'hip_codeobjects.py')
 image=importlib.util.module_from_spec(spec);spec.loader.exec_module(image)
 new=image.extract_codeobjects(out/'f32_projection.o',out/'new-images')
 assert len(new)==1
 new_sha=sha(new[0]);clients={}
 for role,basename in p['built_clients'].items():
  path=out/basename;images=image.extract_codeobjects(path,out/(role+'-images'))
  actual=[sha(x)for x in images]
  assert Counter(actual)==Counter(p['parent_image_sha256'][role]+[new_sha]),'Unexpected numerical module change'
  clients[role]=dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,embedded_image_sha256=actual)
 result.update(passed=True,new_image_sha256=new_sha,new_image_bytes=new[0].stat().st_size,
  clients=clients,actual_header_and_link_dependency_sha256=dependency_pins,
  original_numerical_images_preserved=True,old_archives_rewritten=False,
  compile_units=2,client_links=2,actual_GPU_launch=False)
except BaseException as error:result['error']=repr(error)
(root/'build-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k not in('clients','actual_header_and_link_dependency_sha256')}))
raise SystemExit(0 if result['passed']else 1)
