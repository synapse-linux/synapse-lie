# SPDX-License-Identifier: MIT
"""Retain source/build preparation without claiming automatic GPU acceptance."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
b=read(H/'build-receipt.json');receipt=read(R/'docs/development/validation/qwen-iq2-global32-normal-preparation-2026-10-30.json');record=read(E/'CURRENT.json')['r590']
assert read(H/'publication-thermal/result.json')['exit_code']==1
assert sha(R/record['receipt'])==record['sha256']
assert len(read(H/'retained-inventory.json')['files'])==8
report=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-GLOBAL32-NORMAL-PREPARATION-R590.md'
report.write_text('<!-- SPDX-License-Identifier: MIT -->\n# IQ2 global32 automatic normal preparation — R590\n\nThe accepted R589 small aggregate benefit is wired into the normal optimized\n`gfx1151` build. Existing shared C17 ordinary-prefill, original-format, shape\nand physical 2K–8K admission remains. Native tails, later contexts, AR and MTP\nkeep their existing callers. Normal selection reads no private environment.\n\nThis is local source/host/ISA/product qualification. No GPU/model run occurred.\nR584 stays selected until actual automatic-caller/image and performance gates.\n\nAll 38 focused CTests pass, including normal and ASan/UBSan/LSan enqueue\nrecorders, 12 exact arguments, 9 valid and 22 refusing bindings per process,\n516 context checks per process, and sticky failure without a native retry.\nSix full provider configurations verify normal/private/format-only/target\nboundaries. The first gfx1100 fixture was correctly refused by the existing\ntarget guard; unexecuted work resumed with supported gfx1150, without changing\nproduction guards. A later report generator NameError occurred after successful\narchive verification; its actual failure is retained and only report generation\nresumed. No model/GPU work or build was repeated for that presentation failure.\n\nGlobal32/native functions, complete metadata and codebook/sign tables remain\nexact. The arithmetic suffix and C17 selector/executor/core archives are\nunchanged. Bench, server and captured bench share 37 images and one fatbin;\n35 other complete images match. Replacement complete images have new hashes\nand must be matched explicitly in the forthcoming runtime capture.\n\nR589 aggregate +0.078357% PP, its negative 8K cell and adverse diagnostic\nprofiles remain unchanged evidence; this preparation adds no speed claim.\nBuffer32 remains private OFF, MTP optimization paused, broader targets open.\n\n[Machine receipt](../../../../../development/validation/qwen-iq2-global32-normal-preparation-2026-10-30.json).\n')
write(H/'result.json',receipt)
source_files={name:dict(sha256=sha(R/name),base64=base64.b64encode((R/name).read_bytes()).decode())for name in b['source_sha256']}
write(H/'final-sources.raw.json',dict(SPDX_License_Identifier='MIT',files=source_files))
logs={str(p.relative_to(H)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())for p in H.rglob('*.log')}
write(H/'logs.raw.json',dict(SPDX_License_Identifier='MIT',files=logs))
print(json.dumps(dict(passed=True,GPU_used=False,unique_CTests=38,archive_files=8,receipt=record)),flush=True)
