import hashlib,importlib.util,json,sys
from pathlib import Path
image=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-q8-cu-normal-build-20261105-r757/independent-captured/co03.hsaco');decoder=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-hc-down-unroll4-build-20261105-r763/workspace/tools/qualification/hc-down-unroll4-audit.py')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(image)=='fe9d701bfff837488e03a04f7a286fe1e508adcc502915ca5ef4e16b01207e59' and sha(decoder)=='df930169ca18a3655264412c61516ae119ae2898506881918e72ff51b0059daa'
sys.path.insert(0,str(decoder.parent))
spec=importlib.util.spec_from_file_location('existing_hc_native_decoder',decoder)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
name='_ZN3lie8qwen_hip2hc25HcMoeHalfIssueFenceKernelEPfPK6__halfPKfS7_S7_jjS7_jS7_S2_jfPS3_S7_S2_'
row=m.metadata(image,'/opt/rocm/llvm/bin/llvm-readelf')[name]
raw=m.descriptor(image,name)
print(json.dumps(dict(passed=True,read_only=True,GPU_work_started=False,
 image_sha256=sha(image),decoder_sha256=sha(decoder),metadata=row,descriptor_hex=raw.hex())))
