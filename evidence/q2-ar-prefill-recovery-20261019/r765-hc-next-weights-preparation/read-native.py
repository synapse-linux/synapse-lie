# SPDX-License-Identifier: MIT
"""Read only the hash-bound existing native image with retained generic decoders."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
b757 = E / 'r757-q8-cu-normal-build-r6'
p757 = json.loads((b757 / 'masked-build-plan.json').read_bytes())
image = b757 / p757['label'] / 'independent-captured/co03.hsaco'
b763 = E / 'r763-hc-down-unroll4-build-r2'
p763 = json.loads((b763 / 'masked-build-plan.json').read_bytes())
decoder = b763 / p763['label'] / 'workspace/tools/qualification/hc-down-unroll4-audit.py'
remote_base = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'
remote_image = remote_base + p757['label'] + '/independent-captured/co03.hsaco'
remote_decoder = remote_base + p763['label'] + '/workspace/tools/qualification/hc-down-unroll4-audit.py'
source = '''import hashlib,importlib.util,json,sys
from pathlib import Path
image=Path(IMAGE);decoder=Path(DECODER)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(image)==IMAGE_SHA and sha(decoder)==DECODER_SHA
sys.path.insert(0,str(decoder.parent))
spec=importlib.util.spec_from_file_location('existing_hc_native_decoder',decoder)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
name='_ZN3lie8qwen_hip2hc25HcMoeHalfIssueFenceKernelEPfPK6__halfPKfS7_S7_jjS7_jS7_S2_jfPS3_S7_S2_'
row=m.metadata(image,'/opt/rocm/llvm/bin/llvm-readelf')[name]
raw=m.descriptor(image,name)
print(json.dumps(dict(passed=True,read_only=True,GPU_work_started=False,
 image_sha256=sha(image),decoder_sha256=sha(decoder),metadata=row,descriptor_hex=raw.hex())))
'''.replace('IMAGE_SHA', repr(sha(image))).replace('DECODER_SHA', repr(sha(decoder))).replace(
    'IMAGE', repr(remote_image)).replace('DECODER', repr(remote_decoder))
compile(source, 'saved-native-HC-read', 'exec')
(H / 'native-read-source.py').write_text(source)
actual = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
    input=source.encode(), capture_output=True, timeout=45)
(H / 'native-read.stdout.json').write_bytes(actual.stdout)
(H / 'native-read.stderr').write_bytes(actual.stderr)
(H / 'native-read-exit.json').write_text(json.dumps(dict(actual_exit_code=actual.returncode)) + '\n')
assert actual.returncode == 0, actual.stderr.decode(errors='replace')
value = json.loads(actual.stdout)
assert value['passed'] and value['image_sha256'] == sha(image)
print(json.dumps(dict(passed=True, read_only=True, GPU_work_started=False,
    used_VGPR=value['metadata']['.vgpr_count'], LDS_bytes=value['metadata']['.group_segment_fixed_size'])))
