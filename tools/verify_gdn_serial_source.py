# SPDX-License-Identifier: MIT
"""Check selected serial GDN arithmetic against the pinned TensorFold CUDA body."""

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn.cu"
NATIVE = ROOT / "kernels/cuda/gdn_decode.cu"
ORIGINAL_SHA256 = "9c280d8389c8732d709e2786e99c44d70b66621f95a23909f28a3c0439314bbd"


def replace_once(body: str, old: str, new: str) -> str:
    if body.count(old) != 1:
        raise ValueError(f"GDN source normalization expected exactly one occurrence of {old!r}")
    return body.replace(old, new, 1)


def section(source: str, begin: str, end: str) -> str:
    return source[source.index(begin):source.index(end, source.index(begin))].rstrip()


def main() -> None:
    original_bytes, native_bytes = ORIGINAL.read_bytes(), NATIVE.read_bytes()
    original_hash = hashlib.sha256(original_bytes).hexdigest()
    native_hash = hashlib.sha256(native_bytes).hexdigest()
    if original_hash != ORIGINAL_SHA256:
        raise ValueError("Pinned TensorFold GDN source changed")
    original, native = original_bytes.decode(), native_bytes.decode()

    update_begin = "__device__ __forceinline__ void update("
    original_update = section(original, update_begin, "\ntemplate <int NK, int NV>")
    native_update = section(native, update_begin, "\ntemplate <int NK, int NV,bool GUARDED,bool STICKY>")
    if native_update != original_update:
        raise ValueError("GDN recurrent update differs from the original")

    original_chain = section(original, "template <int NK, int NV>\n__global__ void __launch_bounds__(1024) chain_kernel(",
                             "\ntemplate <int NK, int NV>\n__global__ void __launch_bounds__(1024) replay_kernel(")
    native_chain = section(native, "template <int NK, int NV,bool GUARDED,bool STICKY>\n__global__ void __launch_bounds__(1024) chain_kernel(",
                           "\ntemplate <int NK, int NV,bool GUARDED>\n__global__ void __launch_bounds__(1024) replay_kernel(")
    substitutions = (
        ("template <int NK, int NV,bool GUARDED,bool STICKY>", "template <int NK, int NV>"),
        ("float* __restrict__ b_save,const unsigned *guard,unsigned *status) {\n"
         "    /* Only the serial variant writes its status. Other value-head CTAs can\n"
         "     * write it in this launch, so its entry read must also be atomic. */\n"
         "    if constexpr(STICKY) { if(atomicOr(status,0u))return; }\n"
         "    else if constexpr(GUARDED) { if(*guard)return; }",
         "float* __restrict__ b_save) {"),
        ("    bool nonfinite = false;\n", ""),
        ("            if constexpr(STICKY) {\n"
         "                nonfinite |= !isfinite(o);\n"
         "                if (lane == 0) nonfinite |= !isfinite(gs);\n"
         "            }\n", ""),
        ("            for (int i = 0; i < 4; ++i) {\n"
         "                state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];\n"
         "                if constexpr(STICKY) nonfinite |= !isfinite(s[j][i]);\n"
         "            }",
         "            for (int i = 0; i < 4; ++i) state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];"),
        ("    /* The serial caller needs the same final State, BF16 output and FP32 sum\n"
         "     * check as its former separate scan. One sticky status write is enough;\n"
         "     * no numerical value or instruction in the original update is changed. */\n"
         "    if constexpr(STICKY) { if(nonfinite) atomicOr(status,0x80000000u); }\n", ""),
    )
    for old, new in substitutions:
        native_chain = replace_once(native_chain, old, new)
    if native_chain != original_chain:
        raise ValueError("GDN chain arithmetic differs from the original after guard normalization")

    original_replay = section(original, "template <int NK, int NV>\n__global__ void __launch_bounds__(1024) replay_kernel(",
                              "\n}  // namespace")
    native_replay = section(native, "template <int NK, int NV,bool GUARDED>\n__global__ void __launch_bounds__(1024) replay_kernel(",
                            "\n}  // namespace")
    native_replay = replace_once(native_replay, "template <int NK, int NV,bool GUARDED>", "template <int NK, int NV>")
    native_replay = replace_once(native_replay,
                                 "float* __restrict__ b_save, int rows, float* __restrict__ state_out,const unsigned *guard) {\n"
                                 "    if constexpr(GUARDED) { if(*guard)return; }",
                                 "float* __restrict__ b_save, int rows, float* __restrict__ state_out) {")
    if native_replay != original_replay:
        raise ValueError("GDN replay arithmetic differs from the original after guard normalization")

    print(json.dumps({"original_source_sha256": original_hash, "native_source_sha256": native_hash,
                      "selected_serial_gdn_update_chain_replay_source_equal": True,
                      "excluded_native_only_work": ["upstream guard", "nonfinite observation", "sticky fault status"],
                      "cuda_compiled": False, "gpu_values_compared": False}, sort_keys=True))


if __name__ == "__main__":
    main()
