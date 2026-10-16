// SPDX-License-Identifier: MIT
// Exact pinned original C++ pool; fake-device callbacks in the CPU fixture.
struct qfn_stack_pool : public ggml_hip_pool {
    int device;
    char *base = nullptr;
    size_t capacity = 0;
    size_t top = 0;
    std::vector<std::pair<char *, size_t>> live;

    explicit qfn_stack_pool(int device) : device(device) {}

    ~qfn_stack_pool() override {
        if (base) (void)hipFree(base);
    }

    void reserve(size_t bytes) {
        if (bytes <= capacity) return;
        /* Growing invalidates outstanding pointers, so it only happens while
         * nothing is live; the arena starts generous to keep that true. */
        if (top != 0) {
            fprintf(stderr, "qfn_stack_pool: arena exhausted with live allocations\n");
            abort();
        }
        (void)hipDeviceSynchronize();
        if (base) (void)hipFree(base);
        size_t next = capacity ? capacity : (size_t) 256 << 20;
        while (next < bytes) next *= 2;
        HIP_CHECK(hipMalloc((void **) &base, next));
        capacity = next;
    }

    void * alloc(size_t size, size_t * actual_size) override {
        ggml_hip_set_device(device);
        const size_t aligned = (size + 255) & ~(size_t) 255;
        if (top + aligned > capacity) reserve(top + aligned);
        char *ptr = base + top;
        top += aligned;
        live.emplace_back(ptr, aligned);
        if (actual_size) *actual_size = aligned;
        return ptr;
    }

    void free(void * ptr, size_t /*size*/) override {
        if (!ptr) return;
        if (live.empty() || live.back().first != ptr) {
            fprintf(stderr, "qfn_stack_pool: non-LIFO free\n");
            abort();
        }
        top -= live.back().second;
        live.pop_back();
    }
};
