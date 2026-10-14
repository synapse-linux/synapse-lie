<!-- SPDX-License-Identifier: MIT -->
# Pinned LLVM math source reference

Four files are retained verbatim from official LLVM commit
`1f126a6dea50d185c0781743a667390037ae88bd`: `MathOps.td`, `MathToLLVM.cpp`,
`NVPTXInstrInfo.td` and the complete `llvm/LICENSE.TXT`. Their original URLs,
byte lengths and SHA-256 identities are recorded in `provenance.json`.

This pin is declared by the retained Triton compiler's
[cmake/llvm-hash.txt](https://github.com/triton-lang/triton/blob/f797708c0626e5f9840ca5b0a98790e2c7cb09ad/cmake/llvm-hash.txt).
Matching it supplies a source reference, not installed NVIDIA-wheel identity.
Math float unary operations default to no fast-math flags; MathToLLVM retains
those attributes. The NVPTX direct approximate sin/cos patterns require afn.
These facts do not prove which final instructions the actual original uses.

The upstream files are Apache-2.0 WITH LLVM-exception; the original license
is kept intact. This README is first-party MIT. No compiler/package, LLVM
implementation body or upstream types are installed, executed, linked or
included in the engine build. Unused investigation references are removed;
their retrieval identities remain in local evidence.

[Shared rotary source and remaining gates](../../docs/CUDA-ROPE-SOURCE.md).
