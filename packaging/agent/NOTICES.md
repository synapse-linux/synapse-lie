<!-- SPDX-License-Identifier: MIT -->
# lie-agent archive notices

First-party lie-agent C17 source, helper, SDK, runner, examples, documentation
and build definitions are MIT. The included licenses/LICENSE contains the
copyright and permission text.

The executable includes Ryu binary64 conversion code from
ulfjack/ryu@4c0618b0e44f7ef027ebae05d2cc7812048f7c8f. LIE selects the upstream
BSL-1.0 alternative. Copyright 2018, 2019 Ulf Adams.
licenses/Ryu-BSL-1.0.txt retains its license;
licenses/ryu-source.json records the source-file hashes and retained alternatives.

json-c, SQLite, libcurl, OpenSSL Crypto, libc, libm and their transitive shared
libraries are external system dependencies. This archive does not copy those
libraries. Their packages retain their own licenses and notices. Read the
binary's actual dependencies and the target distribution's metadata before
redistributing a complete runtime. A native-core or mDNS composition has
additional dependencies and provenance that require a separate inventory;
build.json identifies those features but is not a full software bill of materials.
The native_core flag means the common C core is linked; gufo_runtime separately
identifies the opt-in embedded provider. Neither flag proves model serving.

licenses/notice-index.json records the SHA256 and size of retained notice and
source-provenance documents. Full-core archives retain the repository's source
notices under licenses/core-sources; this reference collection can include
optional code absent from the executable. An embedded Gufo composition also
retains the unmodified license/notice bundle from the independently fetched,
verified f783fedb source under licenses/gufo-upstream. No upstream implementation
source is copied into the archive. mDNS archives retain the independent SDK's
MIT text, including the inherited Continuity attribution. Avahi and the shared
SDK remain external dependencies; their complete runtime packages keep their
own notices. A static sanitizer SDK composition includes its instrumented code
and the same SDK MIT notice.

tmux, Git, ripgrep and Node are externally provisioned executables. They are
not copied, installed or downloaded by this archive. Trusted plugins require
Node 22.23.0. Optional compiled first-party examples contain no TypeScript runtime
dependency; TypeScript 5.9.3 is a build tool with its own Apache-2.0 license and
is not redistributed in the examples archive.

The separate codemode archive includes unchanged qualified Pi codemode 1.4.0
and QuickJS-WASI 3.6.2 payloads, bundled add-ons and their reviewed upstream
notices. Its notices/sources.json records immutable source references, text
hashes, selected license alternatives and the explicitly inferred WASI SDK
toolchain attribution. The published WASM binary was not rebuilt or attested.
The aggregate retains MIT, Apache/LLVM-exception, BSD, CC0, Unicode and other
upstream terms. Node and the complete target runtime inventory remain external.
No model, credential, session database or workspace content is included.
An opt-in embedded provider is compiled into that composition's executable;
its GPU runtime libraries remain external. A development archive does not
establish first-release qualification.
