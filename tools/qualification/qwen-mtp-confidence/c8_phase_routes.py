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


def source(provider, automatic=False, paired=False, narrow=False, down16=False):
    """Extract the actual branch predicates. Keep HIP and device pointers out of this check."""
    prefill = fixture(provider, False, serial=True, automatic=automatic, paired=paired,
                      narrow=narrow, down16=down16).split("int main(")[0]
    kernel = provider/"src/models/qwen38_flash_next/kernels/rocm"
    batch = kernel/"batch.cpp"
    expected = ("1a2c1f49bf165a31fded59842073ac972c9a71b65d026c47ec31e4946e407d46" if paired else
                "4bb007f4af2edcdae9d7c1c3bcefd6f6fd2e5c86988d5e31e54b4d2e95bf39e4")
    if narrow:
        expected = "90f155cdb525835b3c775bdfb1623131ab4a5a63039dcf5c1dfb9b6e7ca3f70e"
    if down16:
        expected = "1ddeba8e7dc1cd541514ee74581508ce19abe1e3d2507d5fc5b98d9c635a96d8"
    check(sha(batch) == expected, "changed verifier source")
    code = batch.read_text()
    shape = piece((ROOT/"src/models/qwen_recurrent.c").read_text(),
                  "bool lie_qwen_gdn_pair_group_shape(", "bool lie_qwen_gdn_pair_begin(")
    row_limit = piece(code, "constexpr std::uint32_t kDecodeRows =", "bool Fail(")
    target = piece((kernel/"executor.hpp").read_text(), "enum class MtpBatchTarget ", ";") + ";"
    packed = piece(code, "const bool wide_q2 = target_forward", "if (!lie_hip_qwen_small_gemm_rows_hc_packed")
    eligible = piece(code, "const bool batch_gdn =", "if (batch_gdn)")
    marker = "const bool deferred_pair =" if paired else "static const bool pair_requested ="
    if narrow:
        marker = "const auto pair_shape ="
    defer = piece(code, marker, "for (const auto& item : items)")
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
    const auto options_ = select_options(8,16384);
    struct { struct { core::GgmlType type; unsigned rows, cols; } up; }
        m{{core::GgmlType::kF16, 10240, cols}};
    """ + packed + r"""
        return true;
    }
    return false;
}
static bool pair(unsigned sessions, unsigned positions, MtpBatchTarget route,
                 bool speculative=true, bool rotated=false, unsigned vision=0, bool steering=false,
                 bool mixed=false) {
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
    unsigned rows = sessions*positions;
    if (mixed) {
        items.back().tokens.pop_back();
        --rows;
    }
    struct { unsigned ssm_num_k_heads, ssm_num_v_heads, ssm_head_dim, ssm_conv_kernel; } c{16,48,128,4};
    MtpBatchTargetScope::route = route;
    const auto options_ = select_options(8,16384);
    """ + eligible + defer + r"""
    return deferred_pair;
}
int main(int argc, char **argv) {
    assert(argc == 2);
    const unsigned mask = std::atoi(argv[1]);
    for (auto v : {select_options(7,16384), select_options(8,262273),
                   select_options(8,16384,1024), select_options(8,16384,2048,true)})
        assert(!v.lie_q2_verify_gdn_narrow && !v.lie_q2_verify_down16);
    assert(select_options(8,16384).lie_q2_verify_down16 ==
           (bool(mask & 32) && bool(mask & 64)));
    if (!std::getenv("LIE_DIAG_QWEN_GDN_PAIR")) {
        for (auto v : {select_options(7,16384), select_options(8,262273),
                       select_options(8,16384,1024), select_options(8,16384,2048,true)})
            assert(!v.lie_q2_verify_gdn_pair && !v.lie_q2_verify_hc_up &&
                   !v.lie_c8_q2_mtp_gdn_panel16 && !v.lie_c8_q2_mtp_prefill_hc);
    }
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
            const bool allowed = n==8 || (n>=2 && (mask&16));
            assert(pair(n,2,route) == (route==T::kQ2 && (mask&4) && allowed));
            assert(!pair(n,2,route,true,false,0,false,true));
            assert(!pair(n,2,route,false) && !pair(n,2,route,true,true));
            assert(!pair(n,2,route,true,false,1) && !pair(n,2,route,true,false,0,true));
        }
    }
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path)
    parser.add_argument("--sanitize", action="store_true")
    parser.add_argument("--automatic", action="store_true", help="Check the C8 prefill default source")
    parser.add_argument("--paired", action="store_true", help="Check per-executor C8 verifier defaults too")
    parser.add_argument("--narrow", action="store_true", help="Also exercise complete pairs at widths 2–7")
    parser.add_argument("--down16", action="store_true", help="Check isolated Q2 verifier down and Rows4 fallback")
    args = parser.parse_args()
    args.narrow |= args.down16
    with tempfile.TemporaryDirectory() as temp:
        output = Path(temp)/"routes"
        flags = ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"] if args.sanitize else []
        paired = args.paired or args.narrow
        subprocess.run(["c++", "-std=c++20", "-I", str(ROOT/"include"), *flags,
                        "-x", "c++", "-", "-o", str(output)],
                       input=source(args.provider, args.automatic or paired, paired, args.narrow, args.down16), text=True, check=True)
        # Some switches are read once per process. Exercise unset defaults separately.
        switches = (*SWITCHES, "LIE_DIAG_QWEN_GDN_NARROW") if args.narrow else SWITCHES
        if args.down16:
            switches += ("LIE_DIAG_QWEN_Q2_VERIFY_DOWN16", "LIE_DIAG_QWEN_BATCH_Q2_DOWN_ROWS")
        cases = 1 << len(switches)
        for mask in [None, *range(cases)]:
            env = dict(ASAN_OPTIONS="detect_leaks=1:halt_on_error=1", UBSAN_OPTIONS="halt_on_error=1")
            if mask is not None:
                env.update({flag: str(mask >> bit & 1) for bit, flag in enumerate(switches)})
            default = 15 if paired else 3 if args.automatic else 0
            expected = default if mask is None else mask
            subprocess.run([str(output), str(expected)], env=env, check=True)
    print(f"CPU selector checks passed. Defaults and {cases} combinations. No model or GPU execution.")
