<!-- SPDX-License-Identifier: MIT -->
# Building LIE

[Documentation](../README.md) · [Run the server](USAGE.md)

LIE targets Linux. Original-weight Qwen3.8 Flash Next records cover Unsloth
UD-Q4_K_XL on AMD Strix Halo (`gfx1151`) and Strix Point (`gfx1150`), and
original Antirez Q2 and Q4 on Strix Halo. The [model catalog](MODELS.md)
records the optional providers and their qualification limits. Model weights
come from their publishers. GPU inference requires a GPU-enabled build.

The Q2 numerical optimizations default to `LIE_QWEN_Q2_OPTIMIZED=ON`.
For a format-only control, pass `-DLIE_QWEN_Q2_OPTIMIZED=OFF` to both the
provider build and consumer configuration (or to `cmake/BuildTarget.cmake`).
Changing this selection requires rebuilding the provider; a consumer refuses
archives built with another selection. The retained numerical source and
qualification limits are recorded in the [Q2 integration](../Q2-MAIN-HANDOFF.md).

## Dependencies

Install development headers and libraries using your distribution's package
manager. Package names vary; CMake checks the dependencies below.

| Dependency | Used by | Required when |
| --- | --- | --- |
| C17 compiler, CMake ≥ 3.21, Threads and libm | Shared engine and tools. | Always. |
| Make and Ninja | Single-command HIP build. | `make strix-halo` or `make strix-point`; Spark uses Make only. |
| OpenSSL Crypto | State identity, integrity and KVC interchange. | Always. |
| Zstandard | Lossless checkpoint blocks. | `LIE_CHECKPOINT_COMPRESSION=ON` (default). |
| pkg-config, json-c and llhttp (`libllhttp.pc`) | HTTP parsing, protocol and tools. | Full build. |
| libcurl | Monitor, native HTTP benchmark clients and provider helpers. | Full build. |
| libyaml (`yaml-0.1.pc`) | Structured YAML model and profile configuration. | Full build, including `make spark`. |
| libpng | Native benchmark PNG exports and provider components. | Full build. |
| libuv 1.52.1 | Event loop and network lifecycle. | Bundled by default; no system package required. |
| C++20, ROCm/HIP, hipBLAS, hipBLASLt, rocBLAS and hipCUB/rocPRIM | Transitional GPU provider. | `LIE_GUFO_RUNTIME=ON`. |
| ICU `uc` | Reusable C17 Unicode-set registry and UTF8 input decoding. | `LIE_UNICODE_ICU=ON` (default). |
| ICU `i18n` and JPEG | Coupled provider components. | GPU provider build. |
| ARM64 and CUDA 13+ with `nvcc` | DGX Spark SM 12.1 engine compilation. | `make spark`. |

`libsynapse-core` is not currently a dependency. Source/archive verification
uses CMake. All benchmark clients, CSV/JSON reports and SVG/PNG exports use C17.
The C17 programs run without Python. Development tests also use C++20 and a
Python interpreter for in-tree host-fixture generation.

The Spark HTTP SDK needs libyaml development files in its build image
(`libyaml-dev` on Ubuntu). The runtime library alone does not provide `yaml.h`
or `yaml-0.1.pc`; a build stops at dependency discovery when those files are
missing. An isolated SDK image can supply them without changing host packages.

libuv is included as unmodified upstream sources at version 1.52.1 and built as
a static library. Configure `-DLIE_SYSTEM_LIBUV=ON` to use system libuv ≥ 1.52.1.
Other dependencies remain system libraries. See [provenance](../../third_party/README.md).

## GPU inference build

With the dependencies above installed, run from the repository root:

```sh
make strix-halo
```

Use `make strix-point` for `gfx1150`. These targets fetch and verify the pinned
provider source, compile the default state-access HIP provider and build the
server, benchmark, report, monitor, KVC tool and steering preparation tool.
Executables are in `build/strix-halo/` or `build/strix-point/`. They need no
Python interpreter. The command does not download weights, install packages or
start a server.

Application compilation uses two jobs by default; `make strix-halo JOBS=4`
changes it. Provider compilation uses one job. Repeating the command reuses
the provider only after verifying source, build options, archives and GPU
target. A changed provider gets a new build directory; old build and failure
logs remain intact in `build/` and `evidence/`. Run logs and actual child exit
codes are in `evidence/strix-halo-build/` or `evidence/strix-point-build/`.

On a local DGX Spark shell, `make spark` configures `LIE_TARGET_PLATFORM=dgx-spark`
and compiles the native CUDA HTTP server, public core benchmark, report and
separate kernel diagnostic for SM 12.1 into `build/spark/`. It records
configure/build exits under `evidence/spark-build/` without executing the model.
The server and public benchmark share the C17 core and CUDA Qwen executor;
they do not require the Gufo provider. A bounded original Antirez Q2 core/HTTP
functional check passes on `.158`; broader capability and performance acceptance
remain separate. See the [validation receipt](../development/validation/spark-develop-2026-10-19.json).
CUDA compilation requires the existing CUDA 13+ toolkit; the target does not
install dependencies. Remote builds remain subject to the coordination gate.

The normal build omits the separate Gufo comparison executable. To build that
control or select other CMake options, use the advanced recipe below.

### Advanced CMake build and comparison control

Run from the repository root. Choose unused labels when preserving an existing
build; the source fetcher refuses to replace an existing source directory.

```sh
cmake -P cmake/provider/Fetch.cmake
lie_target_arch=gfx1151 # Strix Halo; use gfx1150 for Strix Point.
cmake -DLABEL=qwen-hip -DLIE_HIP_ARCHITECTURE="$lie_target_arch" -P cmake/provider/Build.cmake
cmake -DLABEL=qwen-reference-hip -DLIE_C17_SAMPLING=OFF -DLIE_C17_ROW_READER=OFF \
  -DLIE_HIP_ARCHITECTURE="$lie_target_arch" -P cmake/provider/Build.cmake
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DLIE_GUFO_RUNTIME=ON -DLIE_GUFO_STATE_ACCESS=ON \
  -DLIE_HIP_ARCHITECTURE="$lie_target_arch" \
  -DGUFO_SOURCE="$PWD/.deps/gufo-state-access-qwen-hip" \
  -DGUFO_BUILD="$PWD/build/qwen-hip" \
  -DGUFO_REFERENCE_BUILD="$PWD/build/qwen-reference-hip"
cmake --build build/release -j2
```

The fetcher acquires official Gufo sources at the recorded pin. The build helper
creates a separate state-access variant for the default DS4 runtime cache;
source and archive hashes are verified before linking. The benchmark control
uses a complete OFF provider, including its numerical/controller archives;
mixing an OFF sampler with ON request-state layouts is rejected. Configure
`-DLIE_GUFO_REFERENCE_BENCH=OFF` to build only LIE without this comparison control.
The provider build helper uses Ninja by default. Pass
`-DLIE_PROVIDER_BUILD_GENERATOR="Unix Makefiles"` on a host with Make.

Original IQ2/Q2 Qwen storage support is default ON in the owned provider
(`LIE_QWEN_Q2_FORMATS`). To disable it, pass `-DLIE_QWEN_Q2_FORMATS=OFF` to both
provider commands and the application configure command. The verifier binds
the exact format recipe and patch and refuses mismatched selections or older
receipts. This adds original IQ2_XXS experts, padded Q2_K down storage and exact
F16 HC injection widening. Recognizing the unused MXFP4 predictor descriptor
does not enable its MTP execution. The [format contract](../Q2-FORMAT-CONTRACT.md)
states the supported geometry; current-provider GPU quality/performance remain
under qualification.

`LIE_QWEN_F32_PREFILL_ATTENTION` defaults to `ON` in the owned Qwen provider.
It retains F32 query, softmax and context arithmetic in prefill attention, using
the existing HIP fallback. This repairs a reproduced cache-boundary-dependent
premature EOS; KV storage and scalar decode are unchanged. Prefill can be slower.
Pass `-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF` to the provider build and application
configure commands to retain the previous half-WMMA control for comparison.
Rebuild explicitly: archive verification rejects mixed selections, and SSD
prefix identities separate the two arithmetic policies. The independent upstream
reference remains unchanged. See the [retained diagnostic](../development/validation/q2-eos-f32-attention-gpu-2026-10-10.json)
for the tested scope; full task quality and performance qualification are pending.

Prefill attention observation is default ON. To disable it, pass
`-DLIE_ATTENTION_DISPATCH_STATS=OFF` to **both provider build commands and the
application configure command**. Rebuild the complete private providers and
clients; the verifier rejects mismatched options, non-boolean identities or older
observer-free receipts. The optional Point coordinator uses these same complete
CMake provider recipes for both variants.
Sparse WMMA prefill through 1,048,576 visible tokens is default ON in the owned
variant (`LIE_LONG_CONTEXT_WMMA`). Short visible spans keep the existing workspace;
long spans use a separately compiled larger workspace. To retain the 262,144-token
WMMA limit and its scalar fallback, pass `-DLIE_LONG_CONTEXT_WMMA=OFF` to both
provider builds and the application configure command. The receipt verifier
rejects mismatched or missing selections. This option changes numerical dispatch;
original-weight correctness, resource use and performance at long depths remain
under qualification. Both comparison arms must keep this option equal unless it
is the declared variable being measured.
The resulting programs
are `build/release/synapse-lie-server`, `synapse-lie-bench`,
`synapse-lie-bench-gufo-reference`, `synapse-lie-monitor` and `synapse-lie-kvc`.
The opt-in provider also builds the native diagnostic `lie-steering-build` for
[paired-prompt direction preparation](USAGE.md#directional-steering).
`synapse-lie-bench-report` is also available for offline reporting. The benchmark
executables do not need adjacent scripts or a Python interpreter.

To build the native HTTP benchmark client without a GPU provider or model files:

```sh
cmake -S . -B build/bench -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DLIE_GUFO_RUNTIME=OFF
cmake --build build/bench --target synapse-lie-bench synapse-lie-bench-report -j2
build/bench/synapse-lie-bench --suite http-curve --help
```

This client talks to an already running server. Canonical Gufo prompt generation,
depth calibration, request collection and CSV/JSON/SVG/PNG export are C17.
The same binary also retains direct/core benchmarks when built with a provider.
Historical Python launch supervisors and opt-in test oracles are development
tools; neither is invoked by the native client or required to run its reports.

No service is installed or started. Continue with the [usage guide](USAGE.md).
On the project's shared GPU host, use the [coordination protocol](../COORDINATION.md)
before a GPU build or model run.

## CPU development and tests

This configuration builds the server without a model provider and exercises
synthetic fixtures. A server without a model reports readiness 503.
No Gufo checkout, provider archive or `LIE_GUFO_STATE_ACCESS` selection is
required. `BUILD_TESTING` defaults to `ON`; the owned host/lifetime fixtures
remain enabled. These development fixtures require C++20 and a Python
interpreter for their in-tree source generators; neither is a runtime
dependency of the C17 server or benchmark.

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DLIE_SANITIZERS=ON
cmake --build build/debug -j2
env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  ctest --test-dir build/debug --output-on-failure
```

`LIE_GUFO_SOURCE_TESTS=ON` additionally builds the upstream reader, file-mapping
and Qwen catalogue compatibility fixtures. This development-only opt-in
requires independently fetched pristine sources at the recorded pin in
`.deps/gufo-f783fedb`. Their source hashes remain checked; missing or modified
sources fail configuration when the option is selected. These fixtures do not
link a model executor into the server or benchmark. The separate tokenizer,
chat-template and row-reader oracle options retain their existing opt-ins.
An explicitly selected transitional Qwen/HIP adapter still needs its verified
provider sources and archives; this build/test boundary does not retire the
remaining provider Model/Session implementation.

For the shared C core alone, without HTTP dependencies:

```sh
cmake -S . -B build/core -DCMAKE_BUILD_TYPE=Release \
  -DLIE_CORE_ONLY=ON -DBUILD_TESTING=OFF
cmake --build build/core -j2
```

## Build options

| Option | Default | Effect |
| --- | --- | --- |
| `LIE_SYSTEM_LIBUV` | `OFF` | Select system libuv instead of the bundled static library. |
| `LIE_GUFO_RUNTIME` | `OFF` | Link the explicitly selected HIP provider. |
| `LIE_GUFO_STATE_ACCESS` | `OFF` | Enable the verified provider state-access variant. |
| `LIE_UNICODE_ICU` | `ON` | Build `lie_grammar_unicode`, using public ICU C APIs. OFF omits it for a minimal core; C17 provider sampling requires ON. ICU remains a third-party dependency. |
| `LIE_C17_SAMPLING` | `ON` | Use owned C selection/history, speculative probabilities, grammar runtimes, regex syntax/assertion/expression/derivative/DFA construction and Unicode-set/input handling; OFF selects the provider control. Provider and application builds must agree. |
| `LIE_C17_ROW_READER` | `ON` | Use the shared C17 n-gram row planner and bounded I/O pool. OFF selects the original provider path; provider and application builds must agree. Model/performance qualification is pending. |
| `LIE_ROW_READER_ORACLE` | `OFF` | Build CPU-only comparisons against independently pinned pristine Gufo. Requires the recorded source; uses synthetic rows, not model weights or a GPU. |
| `LIE_C17_CHAT_TEMPLATE` | `ON` | Select the shared C17 Qwen text renderer in the adapter. OFF retains the previous text-rendering control. Tokenization and multimodal rendering stay in the provider; this consumer option does not alter numerical provider archives. |
| `LIE_CHAT_TEMPLATE_ORACLE` | `OFF` | Development-only CPU byte/refusal comparison against verified pristine Gufo text-renderer sources under `GUFO_SOURCE`; requires C++20 and ICU `uc`, and opens no model or GPU. |
| `LIE_VISION_WEIGHT_DECODE` | `ON` | Decode F16/Q8_0 projector weights once for the BF16 GPU encoder. OFF accepts BF16 dense weights only; provider and application builds must agree. |
| `LIE_DIRECTIONAL_STEERING` | `ON` | Build experimental activation operators; requires the verified state-access provider variant and matching archive selection. Public controls/GPU qualification remain pending. |
| `LIE_LONG_CONTEXT_WMMA` | `ON` | Enable a separate sparse-WMMA workspace through 1M visible tokens. Requires the owned source variant and matching provider/application selection. OFF retains the 262k WMMA limit and scalar fallback. Long-depth GPU qualification remains pending. |
| `LIE_QWEN_F32_PREFILL_ATTENTION` | `ON` | Use F32 Q/softmax/context arithmetic in Qwen prefill attention. Bypasses half-WMMA attention, including its long-context workspace; preserves F16 KV storage. Provider/application selections must match. |
| `LIE_CORE_ONLY` | `OFF` | Build the engine without HTTP or provider integration. |
| `LIE_DS4_CACHE_POLICY` | `ON` | Use progressive checkpoints and text-prefix matching by default. |
| `LIE_DS4_RUNTIME_CACHE` | `ON` | Use DS4 model payloads for runtime checkpoints; requires KVC interchange. |
| `LIE_KVC_INTERCHANGE` | `ON` | Build KVC codecs and the offline inspection tool. |
| `LIE_CACHE_UTILITY` | `ON` | Select utility-based retention; `OFF` selects LRU. |
| `LIE_CHECKPOINT_COMPRESSION` | `ON` | Enable Zstandard checkpoint blocks; DS4 payloads bypass this extra codec. |
| `LIE_SANITIZERS` | `OFF` | Instrument CPU code with ASan and UBSan. |
| `BUILD_TESTING` | `ON` | Build and register native development tests. |
| `LIE_MTP` | `ON` | Build the model-neutral MTP feature; predictor/encoder admission remains explicit. |
| `LIE_VISION` | `ON` | Build the model-neutral vision feature; predictor/encoder admission remains explicit. |
| `LIE_LEGACY_PYTHON_TESTS` | `OFF` | Additionally run independent historical Python test oracles; requires Python only when explicitly enabled. |

KV disk persistence is selected at runtime, using an explicit directory and quotas.
It is disabled by default. Live device-session retention is enabled by default
in state-capable inference builds; serialized RAM snapshots default off.
