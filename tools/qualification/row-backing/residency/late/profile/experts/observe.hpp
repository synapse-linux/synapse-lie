// SPDX-License-Identifier: MIT
// Offline qualification only. One final prompt row, first layer, before combination.
#pragma once
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <vector>
extern "C" {
#include "artifact_sha256.h"
}

namespace q4_sample {
constexpr size_t row = 2047, slots = 10, hidden = 2560, width = 640;
constexpr size_t first = row * slots;
using Digest = std::array<char, 65>;

inline bool read(void* output, const void* src, size_t bytes, hipStream_t stream) {
    return src && hipMemcpyAsync(output, src, bytes, hipMemcpyDeviceToHost, stream) == hipSuccess &&
           hipStreamSynchronize(stream) == hipSuccess;
}

template<class T, size_t N>
bool copy(std::array<T, N>& dst, const void* input, size_t offset, hipStream_t stream) {
    return input && read(dst.data(), static_cast<const T*>(input) + offset, N * sizeof(T), stream);
}

// Hash only the exact routed expert slices observed by the diagnostic.
inline bool identity(Digest& dst, const void* weights, unsigned id, size_t bytes, hipStream_t stream) {
    std::vector<unsigned char> data(bytes);
    if (!weights || id >= 512 ||
        !read(data.data(), static_cast<const unsigned char*>(weights) + id * bytes, bytes, stream))
        return false;
    lie_artifact_sha256 h{};
    lie_artifact_sha256_init(&h);
    lie_artifact_sha256_update(&h, data.data(), bytes);
    lie_artifact_sha256_finish(&h, dst.data());
    return true;
}

struct Row {
    bool active{}, wide{}, pair{}, collected{};
    std::array<int, slots> ids{};
    std::array<Digest, slots * 3> digest{};
    std::array<float, hidden> input{};
    std::array<unsigned short, hidden> narrowed{};
    std::array<float, width * slots> gate{}, up{}, middle{};
    std::array<unsigned short, width * slots> half_middle{};
    std::array<float, hidden * slots> down{};
    template<class T> bool start(const T& l, const void* x, const void* route, bool tiled,
                                 hipStream_t stream) {
        if (active || collected || l.ffn_down_exps.lie_mxfp4_plane128_bytes ||
            !copy(input, x, row * hidden, stream) || !copy(ids, route, first, stream))
            return false;
        wide = tiled;
        for (size_t i = 0; i < slots; ++i) {
            if (!identity(digest[i*3], l.ffn_gate_exps.data, ids[i], 640*10*144, stream) ||
                !identity(digest[i*3+1], l.ffn_up_exps.data, ids[i], 640*10*144, stream) ||
                !identity(digest[i*3+2], l.ffn_down_exps.data, ids[i], 2560*20*17, stream))
                return false;
        }
        active = true;
        return true;
    }

    bool finish(const void* projected, hipStream_t stream) {
        if (!active || pair == wide || !copy(down, projected, first * hidden, stream))
            return false;
        const char* path = std::getenv("G01_EXPERT_SAMPLE");
        if (!path || std::strcmp(path, wide ? "trial.bin" : "base.bin")) return false;
        FILE* file = std::fopen(path, "wbx");
        if (!file) return false;
        auto put = [file](const auto& a) { return std::fwrite(a.data(), 1, sizeof(a), file) == sizeof(a); };
        bool ok = put(ids) && put(digest) && put(input) && put(narrowed) && put(gate) &&
                  put(up) && put(middle) && put(half_middle) && put(down);
        active = false;
        collected = std::fclose(file) == 0 && ok;
        return collected;
    }
};
static thread_local Row sample;
}  // namespace q4_sample
