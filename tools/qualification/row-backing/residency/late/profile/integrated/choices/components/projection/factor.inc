// SPDX-License-Identifier: MIT
// Private qualification only. These copies synchronize the stream.
enum Arm { Base, Gate, Down, Wide, Invalid };

inline Arm arm() {
    const char* value = std::getenv("G01_FACTOR");
    if (value) {
        if (!std::strcmp(value, "base")) return Base;
        if (!std::strcmp(value, "gate")) return Gate;
        if (!std::strcmp(value, "down")) return Down;
        if (!std::strcmp(value, "wide")) return Wide;
    }
    return Invalid;
}

inline const char* sample_path(bool half_gate) {
    if (half_gate) return arm() == Wide ? "trial.bin" : "gate.bin";
    return arm() == Base ? "base.bin" : "down.bin";
}

inline bool chunk(const void* x, const void* ids, const void* weights, const void* middle,
                  bool half_gate, const void* down, hipStream_t stream) {
    Digest a{}, b{}, c{}, d{}, e{};
    constexpr size_t assignments = 2048 * slots;
    std::array<float, slots> scores{};
    if (!identity(a, x, 0, 2048 * hidden * sizeof(float), stream) ||
        !identity(b, ids, 0, assignments * sizeof(int), stream) ||
        !identity(c, weights, 0, assignments * sizeof(float), stream) ||
        !identity(d, middle, 0, assignments * 640 * (half_gate ? 2 : 4), stream) ||
        !identity(e, down, 0, assignments * hidden * sizeof(float), stream) ||
        !copy(scores, weights, first, stream)) return false;
    std::fprintf(stderr, "G01_CUT %s %s %s %s %s", a.data(), b.data(), c.data(), d.data(), e.data());
    for (float weight : scores) std::fprintf(stderr, " %a", double(weight));
    std::fputc('\n', stderr);
    return true;
}
