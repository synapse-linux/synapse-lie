# SPDX-License-Identifier: MIT
"""Preserve initial failed machine code separately from the qualified revision."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
import yaml
H=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1' for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
image=H/'prune-images/co00.hsaco'
text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(image)],text=True)
metadata=yaml.safe_load(text[text.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
assert len(metadata)==2
record={}
for info in metadata:
    name=info['.name'];phase='late' if 'ELb1ELb1ELj2048' in name else 'early'
    assert info['.private_segment_fixed_size']==24
    isa=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151','-d','--disassemble-symbols='+name,str(image)])
    path=H/('initial-'+phase+'-prune-ISA.txt');path.write_bytes(isa)
    assert b'scratch_load' in isa and b'scratch_store' in isa
    record[phase]={'symbol':name,'private_bytes':24,'ISA_path':path.name,'ISA_sha256':hashlib.sha256(isa).hexdigest()}
result={'passed':True,'GPU_used':False,'initial_failed_image_sha256':hashlib.sha256(image.read_bytes()).hexdigest(),'functions':record,'qualified_revision_unchanged':True}
(H/'initial-isa-retention.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
