#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check all combinations of the measured Q2 prompt and verification selectors."""
import argparse
from pathlib import Path
import subprocess
import tempfile

from c8_factorial import FLAGS
from c8_prefill_gates import fixture, piece
from report import check, sha

ROOT = Path(__file__).resolve().parents[3]
SWITCHES = (*FLAGS, "LIE_DIAG_QWEN_GDN_PAIR", "LIE_DIAG_QWEN_BATCH_HC_UP")


def source(provider, automatic=False):
    """Extract the actual branch predicates. Keep HIP and device pointers out of this check."""
    prefill = fixture(provider, False, serial=True, automatic=automatic).split("int main(")[0]
    kernel = provider/"src/models/qwen38_flash_next/kernels/rocm"
    batch = kernel/"batch.cpp"
    check(sha(batch) == "4bb007f4af2edcdae9d7c1c3bcefd6f6fd2e5c86988d5e31e54b4d2e95bf39e4",
          "changed verifier source")
    code = batch.read_text()
    shape = piece((ROOT/"src/models/qwen_recurrent.c").read_text(),
                  "bool lie_qwen_gdn_pair_shape(", "bool lie_qwen_gdn_pair_begin(")
    row_limit = piece(code, "constexpr std::uint32_t kDecodeRows =", "bool Fail(")
    target = piece((kernel/"executor.hpp").read_text(), "enum class MtpBatchTarget ", ";") + ";"
    packed = piece(code, "const bool wide_q2 = target_forward", "if (!lie_hip_qwen_small_gemm_rows_hc_packed")
    eligible = piece(code, "const bool batch_gdn =", "if (batch_gdn)")
    defer = piece(code, "static const bool pair_requested =", "for (const auto& item : items)")
    return prefill + r"""
#include <algorithm>
#include <cstring>
#include <vector>
namespace core { enum class GgmlType { kF16, kF32 }; }
""" + shape + row_limit + target + r"""
struct MtpBatchTargetScope {
    static inline MtpBatchTarget route;
    static auto Current() { return route; }
};
static bool pack(unsigned rows, bool target_forward, MtpBatchTarget route, unsigned cols=320) {
    struct { struct { core::GgmlType type; unsigned rows, cols; } up; }
        m{{core::GgmlType::kF16, 10240, cols}};
    """ + packed + r"""
        return true;
    }
    return false;
}
static bool pair(unsigned sessions, unsigned positions, MtpBatchTarget route,
                 bool speculative=true, bool rotated=false, unsigned vision=0, bool steering=false) {
    struct Session {
        bool mtp_enabled_, lie_gdn_rotated_, steering;
        unsigned vision;
        bool LieSteeringActive() const { return steering; }
        auto VisionLayout() const { return *this; }
        unsigned PrefixLength() const { return vision; }
    } ordinary{true,false,false,0}, last{true,rotated,steering,vision};
    struct Item { Session *session; bool speculative; std::vector<int> tokens; };
    std::vector<Item> items(sessions, {&ordinary,true,std::vector<int>(positions)});
    items.back().session = &last;
    items.back().speculative = speculative;
    const unsigned rows = sessions*positions;
    struct { unsigned ssm_num_k_heads, ssm_num_v_heads, ssm_head_dim, ssm_conv_kernel; } c{16,48,128,4};
    MtpBatchTargetScope::route = route;
    """ + eligible + defer + r"""
    return deferred_pair;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const unsigned mask = std::atoi(argv[1]);
    for (unsigned start : {0u,2048u,4096u,6144u}) {
        const auto ar = select_gates(8,16384,start,false);
        const auto mtp = select_gates(8,16384,start,true);
        assert(ar.panel && ar.hc);
        assert(mtp.panel == bool(mask&1) && mtp.hc == bool(mask&2));
        for (auto v : {select_gates(7,16384,start,true), select_gates(8,262273,start,true),
                       select_gates(8,16384,8192,true)})
            assert(!v.panel && !v.hc);
        for (auto v : {select_gates(8,16384,start,true,false),
                       select_gates(8,16384,start,true,true,true),
                       select_gates(8,16384,start,true,true,false,true)})
            assert(!v.panel && !v.hc);
    }
    using T = MtpBatchTarget;
    for (auto route : {T::kQ2, T::kQ4, T::kNone}) {
        for (unsigned rows=1; rows<=17; ++rows) {
            assert(pack(rows,true,route) == (route==T::kQ2 && (mask&8) && rows>8 && rows<=16));
            assert(!pack(rows,false,route) && !pack(rows,true,route,321));
        }
        for (unsigned n=1; n<=8; ++n) {
            assert(!pair(n,1,route));
            assert(pair(n,2,route) == (route==T::kQ2 && (mask&4) && n==8));
        }
    }
    assert(!pair(8,2,T::kQ2,false) && !pair(8,2,T::kQ2,true,true));
    assert(!pair(8,2,T::kQ2,true,false,1) && !pair(8,2,T::kQ2,true,false,0,true));
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--automatic", action="store_true", help="Check the C8 prefill default source")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp)/"routes"
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if args.sanitize else []
        subprocess.run(["c++", "-std=c++20", "-I", str(ROOT/"include"), *flags,
                        "-x", "c++", "-", "-o", str(output)], input=source(args.provider, args.automatic),
                       text=True, check=True)
        # Some switches are read once per process. Exercise unset defaults separately.
        for mask in [None, *range(16)]:
            env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
            if mask is not None:
                env.update({flag: str(mask >> bit & 1) for bit, flag in enumerate(SWITCHES)})
            expected = (3 if args.automatic else 0) if mask is None else mask
            subprocess.run([str(output), str(expected)], env=env, check=True)
    print("CPU selector checks passed. Defaults and 16 combinations. No model or GPU execution.")
