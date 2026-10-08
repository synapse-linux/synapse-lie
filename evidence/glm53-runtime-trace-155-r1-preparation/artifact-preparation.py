# SPDX-License-Identifier: MIT
import csv,datetime,gzip,hashlib,json,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path.cwd();prep=root/'evidence/glm53-runtime-trace-155-r1-preparation'
data=json.loads((root/'config/glm53-runtime-attribution-155-r1.json').read_text())
notifications=json.loads("{\"start\":{\"prompt\":\"GLM .155 owner-reserved notification ONLY/no ACK: new runtime-trace plan1251dc3f3ed61482f535c8b5566045c53a00ae97b1c5a1c715e34a608638ecb8. Same source26ab0ec5/exe7f72b1bf, unchanged lie-bench core physical2048/chunk2048/cap4096/C1greedy/TG128/warm0/rep1/cacheOFF/originalUSB Flash. Installed ROCm1.1 trace via child-only preload (kernel/HIP/memcpy/allocation), no counter collection/deps/build/new numerical code. Purpose: verify executed Qwen paths and attribute excessive PP/TG/setup cost; profiled times NOT performance qualification. Bound1200s CPU98; fresh boot/FS/global/resources/451hashes/model6stats/original52/110474256 EXNB, collect/hash/strong whole closure/release/final notices. Original full model previous run CLOSED0. Own other-host intents NONE; root16157e76ff8 NON-USE persists, no .157/.158/TB/DS4 touch. No confirmation requested.\",\"res\":[{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0f71e-b42a-7f80-b04b-780e3c4bd45c\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0f9e0-98e7-7ff2-8bd1-b4ce767f18a3\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0fb43-105f-7bc3-98b8-84d12528db0d\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0fb73-1367-7313-b771-6e721a4155bc\\\"}\"}],\"isError\":false}}]},\"final\":{\"prompt\":\"GLM .155 trace1251dc3f CLOSED0 (same binary7f72b1bf/source26ab0ec5, canonical physical2048/TG128). Installed ROCm tracing produced139MiB kernel/HIP/memcpy/allocation evidence; no new build/code/deps/services/tuning/cleanup. CPUpeak94.125C. Release14:19:22.881019Z SHA59a9baa073d56b3f6c4389a2aa7d9c22bbb154527726576075e8837cfdf56770; independent strong14:20:31.420438Z confirms own supervisor/child/group gone,KFDempty,original52/110474256free,all collected hashes and model6stats unchanged. No GPU handle/lease/window remains; .155 owner assignment persists, notification ONLY/no ACK. Runtime attribution being analyzed; profiled timings are NOT comparable performance. Own .157/.158/TB intents NONE; root16157e76ff8 NON-USE persists through whole closure.\",\"res\":[{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0f71e-b42a-7f80-b04b-780e3c4bd45c\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0f9e0-98e7-7ff2-8bd1-b4ce767f18a3\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0fb43-105f-7bc3-98b8-84d12528db0d\\\"}\"}],\"isError\":false}},{\"status\":\"fulfilled\",\"value\":{\"content\":[{\"type\":\"text\",\"text\":\"{\\\"threadId\\\":\\\"01a0fb73-1367-7313-b771-6e721a4155bc\\\"}\"}],\"isError\":false}}]},\"terminal\":{\"chunk_id\":\"d7b559\",\"wall_time_seconds\":0.0000159,\"exit_code\":0,\"original_token_count\":94,\"output\":\"{\\\"event\\\": \\\"release\\\", \\\"run_id\\\": \\\"glm53-runtime-trace-155-r1\\\", \\\"at\\\": \\\"2026-10-08T14:19:22.881019+00:00\\\", \\\"boot\\\": \\\"0313add9-6287-4d22-badd-990e2a37d6fb\\\", \\\"lease\\\": {\\\"device\\\": 52, \\\"inode\\\": 110474256}, \\\"actual_exit_code\\\": 0, \\\"child_retired\\\": true, \\\"group_retired\\\": true, \\\"kfd_clients\\\": [], \\\"collection_sha256\\\": \\\"c98f56d37404ce8e24306c569f2a4bf72dc252977468d1877691f6dc300aa6d8\\\"}\\n\"},\"live_handle\":null}")
assert notifications['live_handle'] is None and notifications['terminal']['exit_code']==0
with (prep/'notifications-and-terminal.json').open('x') as f:json.dump(notifications,f,indent=2);f.write('\n')
with (prep/'analysis-reader-failure.json').open('x') as f:json.dump({'actual_exit_code':1,'command_kind':'offline intermediate summary only','error':'CSV rows were assumed timestamp-sorted; assertion rejected out-of-order runtime fill kernel','model_or_GPU_failure':False,'GPU_replayed':False,'corrected_analyzer_sorts_timestamps':True},f,indent=2);f.write('\n')
with (prep/'read-only-discovery-failures.json').open('x') as f:json.dump({'actual_exit_codes':[1,2,2,2,2,2],'scope':'read-only source discovery attempts, not builds or numerical tests','details':['No AGENTS.md inside linked worktree; actual canonical parent/repository policy read successfully','Nonexistent matrix/core/bench globs; resolved via rg --files','Nonexistent session_batch.inc; actual file prefill.inc read successfully','Nonexistent bench_executor.c; actual executor.c read successfully','Gufo historical source directory contains no requested qwen/ds4 globs','Prelude located in selected quant subset, not matrix subset'],'raw_GPU_exit_code':0},f,indent=2);f.write('\n')
for name,key in [('plan-preparation.py','glm_trace155_prepare_script'),('preflight.py','glm_trace155_preflight_script')]:
 pass
fig,axes=plt.subplots(1,2,figsize=(12.8,6.5),layout='constrained')
fig.suptitle('GLM5.3-Flash: actual GPU stage costs\nFunctional diagnostic on .155; unchanged 2048-token lie-bench / TG128',fontsize=14)
csvpath=root/'docs/figures/glm53-runtime-attribution-155-r1.csv'
with csvpath.open('x',newline='') as f:
 writer=csv.writer(f);writer.writerow(['phase','stage','calls','kernel_sum_seconds','share_percent'])
 for ax,phase in zip(axes,['prefill','decode']):
  stages=data['phases'][phase]['stages'];shown=stages[:8]
  remainder={'name':'Remaining stages','duration_ns':sum(x['duration_ns'] for x in stages[8:]),'kernel_sum_percent':sum(x['kernel_sum_percent'] for x in stages[8:])}
  shown=shown+[remainder];values=[x['duration_ns']/1e9 for x in shown]
  colors=['#bb4430' if i==0 else '#36789b' for i in range(len(shown))]
  ax.barh([x['name'] for x in shown],values,color=colors);ax.invert_yaxis()
  ax.set_xlabel('GPU kernel sum (seconds)');ax.set_title(phase.capitalize());ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
  ax.set_xlim(0,max(values)*1.37)
  for index,(item,value) in enumerate(zip(shown,values)):
   ax.text(value+max(values)*.02,index,format(item['kernel_sum_percent'],'.1f')+'%',va='center',fontsize=9)
  for item in stages:writer.writerow([phase,item['name'],item['calls'],item['duration_ns']/1e9,item['kernel_sum_percent']])
for ext in ['png','svg']:fig.savefig(root/('docs/figures/glm53-runtime-attribution-155-r1.'+ext),dpi=160)
plt.close(fig)
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
raw=root/'evidence/glm53-runtime-trace-155-r1'
archive=root/'evidence/glm53-runtime-trace-155-r1-compressed';archive.mkdir()
compressed=[]
for path in sorted(raw.glob('*.csv')):
 target=archive/(path.name+'.gz')
 with path.open('rb') as source,target.open('xb') as output:
  with gzip.GzipFile(filename=path.name,mode='wb',fileobj=output,mtime=0,compresslevel=9) as dest:shutil.copyfileobj(source,dest)
 with gzip.open(target,'rb') as source:assert hashlib.file_digest(source,'sha256').hexdigest()==H(path)
 compressed.append({'original':str(path.relative_to(root)),'original_bytes':path.stat().st_size,'original_sha256':H(path),'gzip':str(target.relative_to(root)),'gzip_bytes':target.stat().st_size,'gzip_sha256':H(target),'uncompressed_sha256_verified':True})
with (archive/'manifest.json').open('x') as f:json.dump({'schema':'synapse-lie.glm53-lossless-trace-archive.v1','originals_retained':True,'GPU_rerun':False,'files':compressed},f,indent=2);f.write('\n')
receipt={'schema':'synapse-lie.glm53-runtime-trace-qualification.v1','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'plan_sha256':H(root/'config/glm53-runtime-trace-155-r1-plan.json'),'source_checkpoint_at_execution':'26ab0ec510d03b0b5cee209ee9efac44e3214fe2','same_original_model_and_physical_tokens':True,'same_executable':'7f72b1bf0cc8e400097df5ab795af3713167f65bb339f390b259b9b2a75f28da','command':json.loads((raw/'command.json').read_text()),'strong_closure':json.loads((raw/'strong-closure.json').read_text()),'attribution_sha256':H(root/'config/glm53-runtime-attribution-155-r1.json'),'analyzer_sha256':H(root/'tools/analyze-glm53-runtime-trace.py'),'raw_artifacts':{str(p.relative_to(root)):H(p) for p in raw.iterdir() if p.is_file()},'archive_manifest_sha256':H(archive/'manifest.json'),'preparation_artifacts':{str(p.relative_to(root)):H(p) for p in prep.iterdir() if p.is_file()},'performance_qualified':False,'quality_neutrality_qualified':False,'runtime_numerical_changed':False,'profiling_only':True}
with (root/'config/glm53-runtime-trace-qualification.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps({'actual_exit_code':0,'archive_bytes':sum(x['gzip_bytes'] for x in compressed),'uncompressed_bytes':sum(x['original_bytes'] for x in compressed),'all_originals_retained':True,'count':len(compressed),'receipt_sha256':H(root/'config/glm53-runtime-trace-qualification.json')}))
