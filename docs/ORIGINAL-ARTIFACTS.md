<!-- SPDX-License-Identifier: MIT -->
# Original tokenizer and numerical artifact input — source only

The later [shared prompt normalization](PROMPT-MESSAGES-SOURCE.md) increment
adds original message/tool-argument/probe bodies and extracts shared native JSON
reading from grammar ownership. Actual template/render/encoder/client selection
is still incomplete; the artifact-loader checkpoint is not broader qualification.

The subsequent [native output-decoder increment](TOKENIZER-DECODE-SOURCE.md)
adds shared C17 BPE/ByteLevel decoding bodies, metadata ownership and original
streaming/stop bodies. It is uncompiled/unselected; actual rendering/encoding/client/HTTP integration
remains open. The artifact-loader checkpoint below retains its earlier scope.

Following `f4075f83`, `lie_original_artifacts` is a shared C17 startup component,
independent of HTTP and model forward. It connects the unchanged original
preparation outputs to serial/collective client consumers. This increment is
uncompiled and untested. Preparation tools are unexecuted; no installed artifact,
tokenizer, SDK, model or performance acceptance is implied. Build/test deferral
remains in force.
[Source-only checkpoint receipt](benchmarks/2026-10-08/original-artifacts-source/checkpoint.json).

## Exact original operations

The marker preparation tool now imports the actual shared
`tensorfold.cuda.chat_template.ChatTemplate`; its earlier family-local reference
does not exist in the frozen capsule. It still calls original Tokenizer,
TemplateTokens and message_markers with the checkpoint template. No vendor
source or marker-discovery algorithm changes.

Grammar preparation still calls HF PreTrainedTokenizerFast and original
XGrammar TokenizerInfo.from_huggingface/serialize_json. Runtime passes those
exact bytes to the retained original adapter's DeserializeJSON. The optional
source is0.2.8; installed reference identity remains to be established. The old
reference omitted this dependency, so grammar is not qualified.

LSE preparation still compiles unchanged `_parts`/`_finish` with the original
Triton tool. The loader reads its actual cubins, symbols and descriptors into
the existing CUDA Driver API bundle. Original1024 tiles, four warps, reduction
and two launches stay unchanged. No runtime JIT/Python or alternate reduction
is introduced. Artifact generation remains deferred and requires coordinated
SDK/GPU admission; source does not prove that a matching image exists.

## Package contract

| Selected feature | Fixed persistent input |
|---|---|
| Serial markers | `markers.json` from build-original-serial-markers.py |
| Grammar | `grammar-tokenizer-info` and its `grammar-tokenizer-info.json` sidecar from build-original-grammar-tokenizer.py |
| Raw logprobs | `lse/manifest.json`, `lse/parts.cubin`, `lse/finish.cubin` from build-original-logprob-lse.py |

Only selected features are read. Serial loads the original marker result even
when it is empty/unavailable; its fallback remains recorded. Runtime creates no
artifacts/directories/dependencies. Physical prompts still use original text
rendering/tokenization preparation; this component does not add a text frontend.

`--original-artifacts DIR` selects the owner before GPU weight loading and
supplies real serial engine markers, grammar compiler input and serial/collective
LSE images. Conflicting separate marker/TokenizerInfo arguments are refused.
Without the package, existing explicit files and compiled-in LSE remain usable.
Package LSE takes precedence over the compiled-in image.

Admission checks original pins/source hash, vocabulary, ordered stops, actual
bounded checkpoint tokenizer/template digests, artifact lengths/SHA-256/ELF,
symbols, four-warps/one-CTA metadata and zero optional scratch/launch flags.
Frozen versions are Tokenizers0.23.1, NumPy2.1.0, Transformers5.17.0,
PyTorch9186a08b2c and Triton3.7.1+gitf797708c.nv26.7. Jinja2 identity remains
in the marker receipt; no installed version is inferred. Consistent input
receipts do not prove authenticity, independent qualification or numerical parity.

## Ownership and resources

Open performs bounded synchronous HOST startup I/O outside reactive inference
dispatch/capture. It reads no model weights and creates no worker, queue,
event, SDK context or numerical work. The bounded JSON parser is shared with
model configuration; its transient reserve remains held until document close.
Independent C17 SHA-256 hashes only metadata/images; its checks are deferred.

The owner retains immutable arrays, TokenizerInfo and cubins; views are loans
through close. The client closes it after engine/compiler/module consumers;
failed retirement status4 preserves the package and parents. Partial input
failure returns a closable owner; no partial view is published.

`owned_host_bytes` counts retained first-party object/payload storage. Parser
reserve is transient; SDK modules/XGrammar opaque allocations remain separately
scoped. The client reports `artifact_owned_host_bytes` and checks these bytes
beside the original capacity estimate, preserving estimator formulas. Reads
precede inference timing. Existing reactive scheduling, compute/capture streams,
layer progression and request arithmetic are unchanged.

Functional reader and real-client bindings are present. Actual artifacts,
dependency/SDK identities, digest/parser/lifetime/failure/sanitizer checks,
capture/model identity and repeated matched cold/warm long-context PP/TG remain
unverified. No speedup or whole-engine1:1 qualification is claimed.
