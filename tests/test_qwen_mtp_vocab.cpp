// SPDX-License-Identifier: MIT
#include "lie/qwen_mtp_vocab.h"
#include "lie/session_storage.h"
#include "lie/qwen_session_control.h"
#include "lie/gguf.h"
#include "third_party/gufo-mtp-a38917ab/draft_vocab.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using Reference = gufo::models::qwen38_flash_next::MtpDraftVocab;
static unsigned allocation_call, fail_allocation;
extern "C" void *__real_calloc(std::size_t, std::size_t);
extern "C" void *__wrap_calloc(std::size_t n, std::size_t bytes) {
    if (fail_allocation && ++allocation_call == fail_allocation) return nullptr;
    return __real_calloc(n, bytes);
}
static bool special(void *, std::int32_t id) { return id == 499 || id == 503; }
static bool common(std::int32_t id) { return id >= 0 && (id < 100 || special(nullptr, id)); }
static std::uint32_t random_step(std::uint32_t &r) { return r = r * 1664525u + 1013904223u; }

int main() {
    std::size_t comparisons = 0;
    for (std::uint32_t slots : {3u, 8u, 64u}) {
        lie_qwen_mtp_vocab *owned = nullptr;
        assert(lie_qwen_mtp_vocab_open(1024, 100, slots, 32, SIZE_MAX,
            special, nullptr, &owned, nullptr) == LIE_OK);
        const auto bytes = lie_qwen_mtp_vocab_owned_bytes(owned);
        assert(bytes >= 1024 / 8 + slots * sizeof(std::int32_t));
        assert(lie_qwen_mtp_vocab_specials(owned) == 2);
        assert(lie_qwen_mtp_vocab_prefix(owned) == 100);
        assert(lie_qwen_mtp_vocab_count(owned) == 2);
        assert(!lie_qwen_mtp_vocab_pending_head_matches(owned, true));
        auto epoch = lie_qwen_mtp_vocab_epoch(owned);
        Reference reference(slots - 2);
        std::vector<std::int32_t> history;
        std::uint32_t random = 0xfde251c1u;
        for (unsigned cycle = 0; cycle < 3000; ++cycle) {
            if (cycle % 41 == 0) {
                reference.Reset(); lie_qwen_mtp_vocab_reset(owned); history.clear();
                assert(!lie_qwen_mtp_vocab_pending_head_matches(owned, true));
                assert(!lie_qwen_mtp_vocab_pending_head_matches(owned, false));
                assert(lie_qwen_mtp_vocab_epoch(owned) != epoch);
                epoch = lie_qwen_mtp_vocab_epoch(owned);
            }
            const auto n = random_step(random) % 11;
            for (unsigned i = 0; i < n; ++i) {
                std::int32_t id = static_cast<std::int32_t>(random_step(random) % 550);
                if (i % 7 == 0) id = -1;
                history.push_back(id);
            }
            const auto before = lie_qwen_mtp_vocab_count(owned);
            const bool subset = (cycle % 2) != 0;
            lie_qwen_mtp_vocab_pending_head_mark(owned, subset);
            assert(lie_qwen_mtp_vocab_pending_head_matches(owned, subset));
            assert(!lie_qwen_mtp_vocab_pending_head_matches(owned, !subset));
            lie_qwen_mtp_vocab_pending_head_clear(owned);
            assert(!lie_qwen_mtp_vocab_pending_head_matches(owned, subset));
            lie_qwen_mtp_vocab_pending_head_mark(owned, subset);
            std::vector<std::int32_t> added;
            reference.CatchUp(history, common, &added);
            std::uint32_t first = UINT32_MAX;
            assert(lie_qwen_mtp_vocab_catch_up(owned, history.data(), history.size(), &first, nullptr) == LIE_OK);
            assert(first == before);
            assert(lie_qwen_mtp_vocab_pending_head_matches(owned, subset) ==
                   (before == lie_qwen_mtp_vocab_count(owned)));
            assert(lie_qwen_mtp_vocab_scanned(owned) == reference.scanned());
            assert(lie_qwen_mtp_vocab_quiet(owned) == reference.Quiet());
            const auto *ids = lie_qwen_mtp_vocab_ids(owned);
            assert(ids[0] == 499 && ids[1] == 503);
            assert(lie_qwen_mtp_vocab_count(owned) == 2 + reference.rare().size());
            for (std::size_t i = 0; i < reference.rare().size(); ++i)
                assert(ids[2 + i] == reference.rare()[i]);
            assert(lie_qwen_mtp_vocab_count(owned) - first == added.size());
            for (std::size_t i = 0; i < added.size(); ++i) assert(ids[first + i] == added[i]);
            for (std::int32_t anchor : {-1, 0, 99, 100, 101, 499, 503, 549}) {
                assert(lie_qwen_mtp_vocab_fits(owned, anchor) == reference.Fits(anchor, common));
                ++comparisons;
            }
            assert(lie_qwen_mtp_vocab_owned_bytes(owned) == bytes);
        }
        const auto count = lie_qwen_mtp_vocab_scanned(owned);
        std::uint32_t first = 777;
        assert(count > 0);
        assert(lie_qwen_mtp_vocab_catch_up(owned, history.data(), count - 1, &first, nullptr) == LIE_INVALID);
        assert(first == 777 && lie_qwen_mtp_vocab_scanned(owned) == count);
        history.push_back(1024);
        assert(lie_qwen_mtp_vocab_catch_up(owned, history.data(), history.size(), &first, nullptr) == LIE_INVALID);
        assert(first == 777 && lie_qwen_mtp_vocab_scanned(owned) == count);
        lie_qwen_mtp_vocab_close(&owned); assert(!owned);
        lie_qwen_mtp_vocab_close(&owned);
    }
    for (unsigned fault = 1; fault <= 3; ++fault) {
        lie_qwen_mtp_vocab *owned = nullptr;
        allocation_call = 0; fail_allocation = fault;
        assert(lie_qwen_mtp_vocab_open(1024, 100, 8, 32, SIZE_MAX,
            special, nullptr, &owned, nullptr) == LIE_RESOURCE_LIMIT);
        assert(!owned);
        fail_allocation = 0;
    }
    lie_qwen_session_host host; lie_qwen_session_host_init(&host);
    assert(lie_qwen_mtp_vocab_open(1024, 100, 8, 32, 1,
        special, nullptr, &host.mtp_vocab, nullptr) == LIE_RESOURCE_LIMIT);
    assert(!host.mtp_vocab);
    assert(lie_qwen_mtp_vocab_open(1024, 100, 2, 32, SIZE_MAX,
        special, nullptr, &host.mtp_vocab, nullptr) == LIE_UNSUPPORTED);
    assert(!host.mtp_vocab);
    assert(lie_qwen_mtp_vocab_open(1024, 100, 8, 32, SIZE_MAX,
        special, nullptr, &host.mtp_vocab, nullptr) == LIE_OK);
    assert(lie_qwen_session_host_owned_bytes(&host) == lie_qwen_mtp_vocab_owned_bytes(host.mtp_vocab));
    const std::array<std::int32_t, 2> rare{500, 700};
    std::uint32_t first = 0;
    assert(lie_qwen_mtp_vocab_catch_up(host.mtp_vocab, rare.data(), rare.size(), &first, nullptr) == LIE_OK);
    assert(!lie_qwen_mtp_vocab_quiet(host.mtp_vocab));
    const auto before_restore = lie_qwen_mtp_vocab_epoch(host.mtp_vocab);
    // A one-token remainder may be a temporary credit limit. The predictor
    // parent is still reusable if the next serial grant permits speculation,
    // but even the same subset must not expose the preceding draft token.
    lie_qwen_mtp_length c8{};
    lie_qwen_mtp_length_init(&c8, 7, 8);
    lie_qwen_mtp_length_set_ds4_cycle(&c8, true);
    for (bool subset : {false, true}) {
        lie_qwen_mtp_vocab_pending_head_mark(host.mtp_vocab, subset);
        assert(lie_qwen_mtp_length_defer_head(&c8, true, true, 1, 2));
        lie_qwen_mtp_vocab_pending_head_clear(host.mtp_vocab);
        lie_qwen_mtp_length_set_ds4_pending(&c8, 8319, 42);
        std::int32_t parent = -1;
        assert(!lie_qwen_mtp_length_get_ds4_pending(&c8, 8318, &parent));
        assert(lie_qwen_mtp_length_get_ds4_pending(&c8, 8319, &parent) && parent == 42);
        assert(!lie_qwen_mtp_vocab_pending_head_matches(host.mtp_vocab, subset));
        assert(!lie_qwen_mtp_vocab_pending_head_matches(host.mtp_vocab, !subset));
        assert(!lie_qwen_mtp_length_defer_head(&c8, true, true, 1, 8));
        lie_qwen_mtp_length_clear_ds4_pending(&c8);
        assert(!lie_qwen_mtp_length_get_ds4_pending(&c8, 8319, &parent));
        assert(lie_qwen_mtp_vocab_epoch(host.mtp_vocab) == before_restore);
    }
    lie_qwen_mtp_vocab_pending_head_mark(host.mtp_vocab, true);
    assert(lie_qwen_mtp_vocab_pending_head_matches(host.mtp_vocab, true));
    lie_qwen_mtp_length policy{}; lie_qwen_mtp_length_init(&policy, 7, 1);
    const auto restored_policy = policy;
    lie_session_buffer tokens{nullptr, 0, 0, LIE_SESSION_STORAGE_I32};
    lie_session_buffer logits{nullptr, 0, 0, LIE_SESSION_STORAGE_F32};
    const std::int32_t token = 42; const float logit = 0.75F;
    assert(lie_session_buffer_append(&tokens, &token, 1) == LIE_OK);
    assert(lie_session_buffer_append(&logits, &logit, 1) == LIE_OK);
    assert(lie_qwen_snapshot_restore_commit(&host, &policy, &restored_policy,
        &tokens, &logits, 1, 1, nullptr) == LIE_OK);
    assert(!tokens.data && !logits.data && host.valid);
    assert(lie_qwen_mtp_vocab_epoch(host.mtp_vocab) != before_restore);
    assert(!lie_qwen_mtp_vocab_pending_head_matches(host.mtp_vocab, true));
    assert(lie_qwen_mtp_vocab_scanned(host.mtp_vocab) == 0);
    assert(lie_qwen_mtp_vocab_count(host.mtp_vocab) == 2);
    assert(!lie_qwen_mtp_vocab_fits(host.mtp_vocab, 500));
    assert(lie_qwen_mtp_vocab_catch_up(host.mtp_vocab, rare.data(), rare.size(), &first, nullptr) == LIE_OK);
    bool reset_failed = true;
    const auto reset_leaf = +[](void *context, lie_error *) -> lie_status {
        return *static_cast<bool*>(context) ? LIE_BACKEND_FAILED : LIE_OK;
    };
    const lie_qwen_session_control_operations operations{
        reset_leaf, reset_leaf, reset_leaf, nullptr, nullptr};
    assert(lie_qwen_session_reset(&host, &operations, &reset_failed, nullptr) == LIE_BACKEND_FAILED);
    assert(!host.valid && lie_qwen_mtp_vocab_scanned(host.mtp_vocab) == 2);
    reset_failed = false;
    assert(lie_qwen_session_reset(&host, &operations, &reset_failed, nullptr) == LIE_OK);
    assert(host.valid && lie_qwen_mtp_vocab_scanned(host.mtp_vocab) == 0);
    lie_qwen_session_host_release(&host);
    assert(!host.mtp_vocab && lie_qwen_session_host_owned_bytes(&host) == 0);
    lie_qwen_session_host_release(&host);
    lie_qwen_mtp_vocab_device plan{};
    assert(lie_qwen_mtp_vocab_device_plan(LIE_GGUF_Q8_0, 2560, 1024, &plan));
    assert(plan.row_bytes == 2720 && plan.allocation_bytes == 2789376);
    assert(!lie_qwen_mtp_vocab_device_plan(LIE_GGUF_Q4_K, 2560, 1024, &plan));
    assert(!lie_qwen_mtp_vocab_device_plan(LIE_GGUF_Q8_0, 2559, 1024, &plan));
    assert(!lie_qwen_mtp_vocab_device_plan(LIE_GGUF_Q8_0, 2560, 1025, &plan));
    std::printf("Gufo versus C17 MTP vocabulary: %zu anchor decisions and lifetime/allocation gates passed. CPU only.\n", comparisons);
}
