<!-- SPDX-License-Identifier: MIT -->
# GLM numerical ports

`src/models/glm53/kda_kernel.hip.inc` retains the KDA decode kernel from
[antirez/ds4](https://github.com/antirez/ds4/blob/b1b4ea03645434423e5cb4f39818fdc075e49825/rocm/ds4_rocm_glm.cuh),
commit `b1b4ea03645434423e5cb4f39818fdc075e49825`. The extraction receipt
is `config/glm53-kda-port.json`. The new C boundary and GPU resource wrapper
are LIE-owned; no upstream model executor, CPU forward, loader or service is imported.

The original-format GPU projections and DSA/mHC equations follow this same
pinned upstream. `iq2_grid.inc` is the selected256-entry IQ2_XXS codebook from
`ds4.c`; `config/glm53-projection-port.json` records its exact source/hash.
`numeric.hip.inc` and `dsa.hip.inc` are private numerical implementations; the
C17 layer/session graph is LIE-owned. No complete upstream executor is imported.
All selected constants/ports remain covered by the notices below.

Upstream license:

```text
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
