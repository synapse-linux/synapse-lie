# SPDX-License-Identifier: MIT
"""One final focused regression group after shared owner/adapter integration."""
import json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
for name,project in [('q2-owner','q2_panel_owner'),('q2-model','q2_panel_model'),('hc-owner','hc_up_panel_model')]:
 b=R/'build/hc-up-panel-model-r645'/name
 for suffix,argv in [('configure',['cmake','-G','Ninja','-S',str(R/'tools/qualification'/project),'-B',str(b)]),
  ('build',['cmake','--build',str(b),'--parallel','2']),
  ('CTest',['ctest','--test-dir',str(b),'--output-on-failure','--output-junit',str(H/(name+'-final.xml'))])]:
  p=subprocess.run([sys.executable,'-B',str(H/'run-command.py'),name+'-final-'+suffix,*argv],cwd=R)
  if p.returncode:raise SystemExit(p.returncode)
