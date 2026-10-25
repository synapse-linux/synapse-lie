<!-- SPDX-License-Identifier: MIT -->
# Codemode notice source collection

This collection retains the reviewed upstream notice set for the exact
separately pinned codemode/QuickJS-WASI npm payloads, including their bundled
add-ons. The optional codemode archive installs this collection beside unchanged
payloads. No runtime implementation is vendored in this source directory.
Original license texts and extracted source credits retain their upstream terms.

sources.json binds the downloaded texts and source-header references to
immutable upstream commits, Git blob IDs and SHA256. Pi's missing npm license
is recovered from its matching monorepo tag. QuickJS-WASI's npm license matches
the pinned upstream file. The existing npm runtime files remain unchanged.

The selected tagged WASM recipe uses QuickJS-NG and a WASI SDK32 toolchain,
with additional URL/encoding/headers/structured-clone/crypto modules in the
published payload. The inventory includes source attributions for Ada3.4.3,
Mbed TLS, WASI libc and LLVM components. Toolchain selection is inferred from
the source recipe, not attested by rebuilding the published WASM artifact.
IDNA mapping/normalization tables match the recorded historical source after
local include and whitespace removal. The normalization source cites the pinned
Uni-Algo revision. Unicode and CC0 legal texts and source-specific copyright
credits are retained. Those implementation files are not copied here.

LIE selects MIT for Ada/IDNA and Uni-Algo, Apache-2.0 for Mbed TLS/Everest and
CC0 for expected/dlmalloc; original alternative texts remain unmodified.
Preserve the separate MIT, Apache/LLVM-exception, BSD, CC0, Unicode and other
upstream terms. The aggregate binary is not only first-party MIT. This inventory
does not attest a reproduced WASM build or a complete target/Node software bill
of materials. Final artifact and target/runtime qualification remain release gates.
