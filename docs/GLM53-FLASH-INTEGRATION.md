<!-- SPDX-License-Identifier: MIT -->
# GLM5.3-Flash with the existing antirez compression

This worktree starts from Q2 checkpoint
`da66cdfe6d285297718ea73973f550cb61540e3d`, after the IQ2 scalar LDS
component completed and its .157 GPU window was released. The owner
explicitly requested this current-branch fork. Branch:
`feature/glm53-flash-antirez`. Integration has not started.

The owner-selected model already exists on `192.168.5.157`:
`/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf`.
Read-only stat reports 96505816384 bytes, device54/inode786094 and
mtime1787989371366313995ns. The optional sibling
`GLM-5.3-Flash-Vision-Encoder.gguf` is also present (1127280960 bytes).
These observations do not determine the architecture or individual tensor
quantizations. Preserve the original files and compression; no conversion
or new lossy format is requested.

Start by inspecting bounded GGUF metadata and tensor layouts, then identify
the model-specific operations missing from the current executor. Reuse the
applicable original-format kernels only after validating their contracts.
Keep LIE's C17 runtime, reactive scheduling and OpenAI protocol ownership;
follow the transitional numerical/backend rules in [BACKEND.md](BACKEND.md).
GPU execution and any heavyweight model operations require a new window
under [COORDINATION.md](COORDINATION.md). This branch reserves no GPU.

The Q2 source, patches, build recipes and reports are inherited. Its ignored
build directories and raw evidence remain in `../antirez-compat-audit`;
they were not duplicated into this worktree. Qualified Q2 binaries and
measurements remain references, not GLM qualification. DS4-owned source,
services, caches, model files and evidence must remain unchanged.

[Fork receipt](../config/glm53-flash-integration-fork-plan.json).
