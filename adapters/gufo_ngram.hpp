/* SPDX-License-Identifier: MIT */
/* Transitional type bindings only. Row scheduling, storage and hashing are C17.
 * Included once by the verified ngram.cpp variant, never by public LIE headers. */
#ifndef LIE_GUFO_NGRAM_HPP
#define LIE_GUFO_NGRAM_HPP
#include "lie/prefill.h"
#include "lie/qwen_ngram.h"
#include "lie/qwen_row_backing.h"
#include "lie/row_reader.h"
#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace gufo::models::qwen38_flash_next {
static_assert(Config::kMaxPleNgram <= LIE_QWEN_NGRAM_ORDER);
static_assert(Config::kMaxPleHeads <= LIE_QWEN_NGRAM_HEADS);
void HashNgramRows(const Config &c, NgramHistory &history, std::span<const std::int32_t> tokens,
                   std::span<std::uint32_t> rows) {
    lie_qwen_ngram_options o;
    lie_qwen_ngram_options_init(&o);
    o.order = c.ple_ngram_size;
    o.heads_per_order = c.ple_heads_per_ngram;
    o.eos_token = c.ple_eos_token;
    std::copy(c.ple_multipliers.begin(), c.ple_multipliers.end(), o.multipliers);
    std::copy(c.ple_head_vocab.begin(), c.ple_head_vocab.end(), o.vocab);
    std::copy(c.ple_head_offsets.begin(), c.ple_head_offsets.end(), o.offsets);
    if (o.order < 2 || c.ple_heads != (o.order - 1) * o.heads_per_order ||
        !lie_qwen_ngram_plan(&o, history.prev.data(), history.prev.size(), tokens.data(),
                             tokens.size(), rows.data(), rows.size(), history.prev.data(),
                             history.prev.size()))
        throw std::invalid_argument("invalid n-gram row plan");
}
bool NgramTable::LieClose(std::string* error) {
    lie_closing_=true;
    if(active_&&!WaitRead()) {
        if(error)*error="n-gram read retirement failed";
        return false;
    }
    auto rc=lie_row_stage_close(&stage_);
    if(rc!=LIE_ROW_OK) {
        if(error)*error="n-gram staging retirement status "+std::to_string(unsigned(rc));
        return false;
    }
    int detail=0;
    rc=lie_row_reader_close(&reader_,&detail);
    if(rc!=LIE_ROW_OK) {
        if(error)*error="n-gram reader retirement status "+std::to_string(unsigned(rc))+
            " error "+std::to_string(detail);
        return false;
    }
    selected_=prepared_active_=active_=false;
    return true;
}
NgramTable::~NgramTable() {
    std::string error;
    if(!LieClose(&error)) {
        std::fprintf(stderr,"%s\n",error.c_str());std::abort();
    }
}
std::unique_ptr<NgramTable> NgramTable::Open(int fd,std::uint64_t offset,
    std::uint64_t rows,std::uint32_t dim,core::GgmlType type,std::string* error) {
    std::unique_ptr<NgramTable> result;
    if(!LieOpen(fd,offset,rows,dim,type,&result,error))return nullptr;
    return result;
}
bool NgramTable::LieOpen(int fd,std::uint64_t offset,std::uint64_t rows,
    std::uint32_t dim,core::GgmlType type,std::unique_ptr<NgramTable>* retained,
    std::string* error) {
    if(!retained||*retained) {
        if(error)*error="invalid retained n-gram output";
        return false;
    }
    if (type != core::GgmlType::kBF16 && type != core::GgmlType::kIQ4_NL) {
        if (error)
            *error = "unsupported n-gram table format";
        return false;
    }
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    // Retain every chunk size admitted by the C core; the generic reader's
    // conservative defaults are not the provider's maximum prefill geometry.
    o.max_rows = size_t(LIE_PREFILL_MAX_CHUNK) * Config::kMaxPleHeads;
    if (!dim || dim > SIZE_MAX / o.max_rows / sizeof(float)) {
        if (error)
            *error = "unsupported n-gram row geometry";
        return false;
    }
    lie_row_stage_options staging;
    lie_row_stage_options_init(&staging);
    const size_t maximum = o.max_rows * dim * sizeof(float);
    if (maximum > SIZE_MAX - staging.max_bytes) {
        if (error)
            *error = "n-gram staging geometry overflow";
        return false;
    }
    // Two bounded prepared buffers plus an independent legacy demand ticket.
    o.requests = 3;
    o.max_output_bytes = maximum + staging.max_bytes;
    o.descriptor = fd;
    o.offset = offset;
    o.rows = rows;
    o.elements = dim;
    o.encoding = type == core::GgmlType::kBF16 ? LIE_WEIGHT_ENCODING_BF16 : LIE_WEIGHT_ENCODING_IQ4_NL;
    // Model-owned C17 policy; the device gate verifies this target before use.
    // No change to generic readers, encoded values, pool size or KV retention.
#ifdef LIE_HIP_ARCHITECTURE
    o.io = lie_qwen_ngram_reader_io(o.encoding, dim, o.io, LIE_HIP_ARCHITECTURE);
#endif
    // Private cold-load comparison only; not a per-request switch or KV policy.
    const char* cache_candidate = std::getenv("LIE_QWEN_PLE_CACHE64K");
    o.cache_bytes = lie_qwen_ngram_cache_budget(o.encoding, dim, o.cache_bytes,
        cache_candidate && cache_candidate[0] == '1' && cache_candidate[1] == '\0');
    retained->reset(new NgramTable());
    auto& table=*retained;
    const char* architecture = nullptr;
#ifdef LIE_HIP_ARCHITECTURE
    architecture = LIE_HIP_ARCHITECTURE;
#endif
    lie_qwen_row_storage_info storage{};
    auto rc = lie_qwen_row_storage_create(&o, architecture, &table->reader_, &storage);
    std::fprintf(stderr, "LIE_QWEN_ROW_STORAGE status=%u selected=%u reused=%u bytes=%llu "
        "copy_ns=%llu verify_ns=%llu scratch_bytes=%zu reader_status=%u close_status=%u\n",
        unsigned(storage.backing_status), unsigned(storage.selected), unsigned(storage.reused),
        static_cast<unsigned long long>(storage.bytes),
        static_cast<unsigned long long>(storage.copy_ns),
        static_cast<unsigned long long>(storage.verify_ns), storage.scratch_bytes,
        unsigned(storage.reader_status), unsigned(storage.close_status));
    if (rc != LIE_ROW_OK) {
        if (error)
            *error = "cannot open bound n-gram table (row reader status " +
                     std::to_string(static_cast<unsigned>(rc)) + ", backing status " +
                     std::to_string(unsigned(storage.backing_status)) + ", close status " +
                     std::to_string(unsigned(storage.close_status)) + ")";
        return false;
    }
    staging.reader = table->reader_;
    if (lie_row_stage_create(&staging, &table->stage_) != LIE_ROW_OK) {
        if (error)
            *error = "cannot allocate n-gram staging owner";
        return false;
    }
#ifdef LIE_GUFO_ISOLATED_PREFILL
    table->lie_reused_backing_ = storage.selected && storage.reused &&
                                 storage.bytes == UINT64_C(102400491520);
#endif
    table->rows_ = rows;
    table->row_dim_ = dim;
    (void)lie_weight_row_bytes(o.encoding, dim, &table->row_bytes_);
    return true;
}
lie_row_status NgramTable::BindPrepared(lie_row_ticket ticket, const lie_row_stage_key &key) {
    std::lock_guard<std::mutex> lock(binding_mutex_);
    if (lie_closing_ || active_ || selected_)
        return LIE_ROW_INVALID;
    auto rc = lie_row_stage_poll(stage_, ticket, nullptr);
    if (rc != LIE_ROW_OK && rc != LIE_ROW_PENDING)
        return rc;
    prepared_ticket_ = ticket;
    prepared_key_ = key;
    selected_ = true;
    return LIE_ROW_OK;
}
void NgramTable::UnbindPrepared() noexcept {
    std::lock_guard<std::mutex> lock(binding_mutex_);
    selected_ = false; // Does not release an active gather or a caller's stage ticket.
}
bool NgramTable::Read(std::span<const std::uint32_t> rows, std::span<float> out) {
    return StartRead(rows, out) && WaitRead();
}
bool NgramTable::StartRead(std::span<const std::uint32_t> rows, std::span<float> out) {
    // Preserve the transitional one-gather public interface. The C reader owns
    // the actual queue, resources, deduplication and completion lifetime.
    std::lock_guard<std::mutex> lock(binding_mutex_);
    if (lie_closing_ || active_)
        return false;
    if (selected_) {
        selected_ = false;
        if (rows.size() > out.size() / row_dim_)
            return false;
        bool more = false;
        auto rc = lie_row_stage_copy_start_next(stage_, prepared_ticket_, &prepared_key_,
            rows.data(), rows.size(), out.data(), out.size(), &more);
        if (rc != LIE_ROW_OK)
            return false; // No fallback after explicit selection.
        // The C owner retains this output borrow. Only collection at the PLE
        // dependency copies ready rows into the pinned/graph-visible buffer.
        selected_ = more;
        active_ = prepared_active_ = true;
        return true;
    }
    active_ = lie_row_reader_submit(reader_, rows.data(), rows.size(), out.data(), out.size(),
                                    LIE_ROW_DEMAND, 0, &ticket_) == LIE_ROW_OK;
    return active_;
}
bool NgramTable::WaitRead() {
    std::lock_guard<std::mutex> lock(binding_mutex_);
    if (!active_)
        return false;
    if (prepared_active_) {
        lie_row_completion completion{};
        const auto rc = lie_row_stage_copy_finish(stage_, prepared_ticket_, true, &completion);
        if (rc != LIE_ROW_OK) return false;
        active_ = prepared_active_ = false;
        if (completion.status != LIE_ROW_OK)
            selected_ = false;
        return completion.status == LIE_ROW_OK;
    }
    lie_row_completion completion{};
    auto rc = lie_row_reader_wait(reader_, ticket_, &completion);
    active_ = false;
    return rc == LIE_ROW_OK && completion.status == LIE_ROW_OK;
}
lie_row_status NgramTable::CollectRead(lie_row_completion *out) {
    // Existing inference owner only. Never wait for the I/O pool. Its eventfd
    // is a readiness hint, while collect is the authoritative retirement.
    // Do not consume/drain notifications here: preparation shares that fd.
    std::lock_guard<std::mutex> lock(binding_mutex_);
    if (!active_ || !out)
        return LIE_ROW_INVALID;
    if (prepared_active_) {
        const auto rc = lie_row_stage_copy_finish(stage_, prepared_ticket_, false, out);
        if (rc != LIE_ROW_OK)
            return rc; // Retain the active claim on a malformed retirement.
        active_ = prepared_active_ = false;
        if (out->status != LIE_ROW_OK)
            selected_ = false;
        return LIE_ROW_OK;
    }
    lie_row_completion completion{};
    const auto rc = lie_row_reader_collect(reader_, ticket_, &completion);
    if (rc != LIE_ROW_OK)
        return rc; // Pending/stale preserve both the borrow and *out.
    active_ = false;
    *out = completion; // I/O failure is a completed outcome, never a retry.
    return LIE_ROW_OK;
}
} // namespace gufo::models::qwen38_flash_next
#endif
