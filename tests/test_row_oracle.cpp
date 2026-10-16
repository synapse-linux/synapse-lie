/* SPDX-License-Identifier: MIT */
/* Independent pristine Gufo comparison and production binding checks on
 * synthetic byte rows/physical IDs only. No model payload or forward. */
#include "lie/qwen_ngram.h"
#include "lie/qwen_preparation.h"
#include "lie/row_reader.h"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <random>
#include <unistd.h>
#include <vector>
namespace qwen = gufo::models::qwen38_flash_next;
#if LIE_C17_ROW_READER
static std::atomic<int> join_failure{0},create_countdown{0};
extern "C" int __real_pthread_join(pthread_t,void **);
extern "C" int __wrap_pthread_join(pthread_t thread,void **out) {
    return join_failure.exchange(0)?EBUSY:__real_pthread_join(thread,out);
}
extern "C" int __real_pthread_create(pthread_t*,const pthread_attr_t*,void*(*)(void*),void*);
extern "C" int __wrap_pthread_create(pthread_t *thread,const pthread_attr_t *attr,
                                    void*(*fn)(void*),void *context) {
    if(create_countdown.load()>0&&create_countdown.fetch_sub(1)==1)return EAGAIN;
    return __real_pthread_create(thread,attr,fn,context);
}
static void partial_binding_retirement() {
    char name[]="/tmp/lie-ngram-partial-XXXXXX";int fd=mkstemp(name);
    assert(fd>=0&&!unlink(name)&&!ftruncate(fd,128));
    std::unique_ptr<qwen::NgramTable> table;std::string error;
    create_countdown=2;join_failure=1;
    assert(!qwen::NgramTable::LieOpen(fd,0,2,32,gufo::core::GgmlType::kBF16,&table,&error)&&table);
    create_countdown=0;
    assert(table->LieClose(&error));table.reset();assert(!close(fd));
}
#endif

static void planner() {
    std::mt19937_64 rng(0xDABBAD00);
    size_t compared = 0;
    for (unsigned order = 2; order <= 3; ++order)
        for (unsigned heads = 1; heads <= 8; ++heads) {
            qwen::Config config;
            config.ple_ngram_size = order;
            config.ple_heads_per_ngram = heads;
            config.ple_heads = (order - 1) * heads;
            config.ple_eos_token = 77;
            lie_qwen_ngram_options o;
            lie_qwen_ngram_options_init(&o);
            o.order = order;
            o.heads_per_order = heads;
            o.eos_token = 77;
            for (unsigned j = 0; j < 3; ++j)
                o.multipliers[j] = config.ple_multipliers[j] = rng();
            for (unsigned j = 0; j < config.ple_heads; ++j) {
                o.vocab[j] = config.ple_head_vocab[j] = 1009 + j * 2;
                o.offsets[j] = config.ple_head_offsets[j] = 100000 * j;
            }
            for (unsigned trial = 0; trial < 24; ++trial) {
                qwen::NgramHistory expected_history;
                expected_history.prev = {int(trial % 3 == 0   ? -1
                                             : trial % 3 == 1 ? 77
                                                              : 91),
                                         int(trial % 2 ? 77 : -1)};
                auto history = expected_history.prev;
                std::vector<int32_t> tokens(257);
                for (auto &token : tokens)
                    token = int32_t(rng() % 200000);
                tokens[0] = 77;
                tokens[1] = 42;
                tokens[2] = 0;
                tokens[128] = 77;
                std::vector<uint32_t> expected(tokens.size() * config.ple_heads),
                    actual(expected.size()), chunks(expected.size());
                qwen::HashNgramRows(config, expected_history, tokens, expected);
                std::array<int32_t, 2> tail{};
                assert(lie_qwen_ngram_plan(&o, history.data(), history.size(), tokens.data(),
                                           tokens.size(), actual.data(), actual.size(), tail.data(),
                                           tail.size()));
                assert(actual == expected && tail == expected_history.prev);
                auto chunk_history = history;
                for (size_t start = 0; start < tokens.size();) {
                    size_t n = std::min<size_t>(1 + rng() % 23, tokens.size() - start);
                    assert(lie_qwen_ngram_plan(&o, chunk_history.data(), chunk_history.size(),
                                               tokens.data() + start, n,
                                               chunks.data() + start * config.ple_heads,
                                               chunks.size() - start * config.ple_heads,
                                               chunk_history.data(), chunk_history.size()));
                    start += n;
                }
                assert(chunks == expected && chunk_history == tail);
                auto saved = actual;
                auto saved_tail = tail;
                tokens[129] = -1;
                assert(!lie_qwen_ngram_plan(&o, history.data(), history.size(), tokens.data(),
                                            tokens.size(), actual.data(), actual.size(),
                                            tail.data(), tail.size()));
                assert(saved == actual && tail == saved_tail);
                compared += expected.size();
            }
            auto invalid = o;
            invalid.vocab[0] = 0;
            int32_t history[]{-1, -1}, token = 7, tail[]{91, 92};
            uint32_t out[16];
            std::fill_n(out, 16, 0x55u);
            assert(!lie_qwen_ngram_plan(&invalid, history, 2, &token, 1, out, 16, tail, 2));
            assert(out[0] == 0x55u && tail[0] == 91);
            invalid = o;
            invalid.offsets[0] = UINT32_MAX;
            assert(!lie_qwen_ngram_plan(&invalid, history, 2, &token, 1, out, 16, tail, 2));
            assert(!lie_qwen_ngram_plan(&o, history, 2, &token, 1, out, 0, tail, 2));
        }
    std::printf("physical row IDs compared: %zu; chunk tails, EOS, wrap and refusal preserved\n",
                compared);
}
static void codec() {
    std::array<unsigned char, 18> block{};
    std::array<float, 32> actual{}, expected{};
    for (unsigned scale = 0; scale < 65536; ++scale) {
        block[0] = scale & 255;
        block[1] = scale >> 8;
        for (unsigned j = 0; j < 16; ++j)
            block[2 + j] = static_cast<unsigned char>(j | ((15 - j) << 4));
        gufo::quant::DequantizeIQ4_NL(block.data(), expected.data(), 32);
        assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, block.data(), block.size(), 32,
                                     actual.data(), 32) == LIE_WEIGHT_OK);
        assert(!std::memcmp(actual.data(), expected.data(), sizeof(actual)));
        unsigned char bf[]{static_cast<unsigned char>(scale),
                           static_cast<unsigned char>(scale >> 8)};
        assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16, bf, 2, 1, actual.data(), 32) ==
               LIE_WEIGHT_OK);
        assert(std::bit_cast<uint32_t>(actual[0]) == scale << 16);
    }
    std::fill(actual.begin(), actual.end(), 91.0f);
    expected = actual;
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, block.data(), 17, 32, actual.data(), 32) ==
           LIE_WEIGHT_INVALID);
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_IQ4_NL, block.data(), 18, 32, actual.data(), 31) ==
           LIE_WEIGHT_BUFFER_SMALL);
    assert(lie_weight_decode_f32(LIE_WEIGHT_ENCODING_BF16, actual.data(), 2, 1, actual.data(), 32) ==
           LIE_WEIGHT_INVALID);
    assert(actual == expected);
    std::puts("BF16 all65536 bit patterns and IQ4_NL all65536 F16 scales/all16 codes: byte-exact");
}

#if LIE_C17_ROW_READER
static void staged_ready(qwen::NgramTable &table, lie_row_ticket ticket) {
    int fd = table.RowReadyFd();
    for (unsigned i = 0; i < 20; ++i) {
        uint64_t event;
        while (read(fd, &event, sizeof(event)) > 0) {
        }
        assert(errno == EAGAIN);
        auto rc = lie_row_stage_poll(table.RowStage(), ticket, nullptr);
        if (rc == LIE_ROW_OK)
            return;
        assert(rc == LIE_ROW_PENDING);
        pollfd p{fd, POLLIN, 0};
        assert(poll(&p, 1, 5000) > 0);
    }
    assert(!"prepared binding deadline");
}
static void prepared_binding(qwen::NgramTable &table, size_t dim) {
    std::array<uint32_t, 3> ids{19, 41, 73};
    std::vector<float> expected(ids.size() * dim), actual(expected.size());
    assert(table.Read(ids, expected));
    auto pool = table.RowStage();
    assert(pool);
    lie_row_stage_key a{91, 3, 9, 1, 0, 3}, b{91, 4, 9, 1, 0, 3};
    lie_row_ticket first, second;
    assert(lie_row_stage_submit(pool, &a, ids.data(), ids.size(), &first) == LIE_ROW_OK);
    assert(lie_row_stage_submit(pool, &b, ids.data(), ids.size(), &second) == LIE_ROW_OK);
    staged_ready(table, first);
    staged_ready(table, second);
    assert(table.Read(ids, actual)); // Ordinary read remains available.
    assert(!memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)));
    assert(table.BindPrepared(first, a) == LIE_ROW_OK);
    assert(table.BindPrepared(second, b) == LIE_ROW_INVALID);
    std::fill(actual.begin(),actual.end(),91.0f);
    assert(table.StartRead(ids, actual));
    assert(!table.StartRead(ids, actual));
    lie_row_stage_info info;
    lie_row_stage_describe(pool, &info);
    // Start borrows the destination; owner-side WaitRead performs the copy.
    assert(!info.claimed && info.ready == 2 && info.active == 2 && !info.consumed);
    assert(std::all_of(actual.begin(),actual.end(),[](float x){return x==91.0f;}));
    assert(table.WaitRead());
    lie_row_stage_describe(pool,&info);
    assert(!info.claimed && info.ready == 1 && info.active == 1 && info.consumed == 1);
    assert(!memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)));
    assert(lie_row_stage_poll(pool, first, nullptr) == LIE_ROW_STALE);
    auto wrong = b;
    ++wrong.generation;
    assert(table.BindPrepared(second, wrong) == LIE_ROW_OK);
    std::fill(actual.begin(), actual.end(), 91.0f);
    assert(!table.StartRead(ids, actual)); // Refuses mismatched retained identity.
    assert(std::all_of(actual.begin(), actual.end(), [](float x) { return x == 91.0f; }));
    assert(!table.WaitRead());
    assert(table.BindPrepared(second, b) == LIE_ROW_OK);
    auto changed = ids;
    ++changed[1];
    assert(!table.StartRead(changed, actual)); // Refuses mismatched actual hashed rows.
    assert(std::all_of(actual.begin(), actual.end(), [](float x) { return x == 91.0f; }));
    assert(table.BindPrepared(second, b) == LIE_ROW_OK);
    table.UnbindPrepared(); // Failure/early exit before the numerical call.
    assert(lie_row_stage_release(pool, second) == LIE_ROW_OK);
    lie_row_stage_describe(pool, &info);
    assert(!info.active && info.consumed == 1 && info.discarded == 1);
    puts("production staging binding: exact consume, independent demand, no fallback on "
         "identity/row mismatch, retirement pass");
    lie_qwen_preparation_options o;
    lie_qwen_preparation_options_init(&o);
    o.model = 92; o.context = 16384; o.vocabulary = 1000; o.max_chunk = 2048;
    o.reader = table.RowReader(); o.stage = table.RowStage();
    qwen::Config config;
    config.ple_ngram_size = o.ngram.order = 3;
    config.ple_heads_per_ngram = o.ngram.heads_per_order = 1;
    config.ple_heads = 2;
    config.ple_eos_token = o.ngram.eos_token = 77;
    for (unsigned i = 0; i < 3; ++i)
        config.ple_multipliers[i] = o.ngram.multipliers[i] = 1 + i * 37;
    for (unsigned i = 0; i < 2; ++i) {
        config.ple_head_vocab[i] = o.ngram.vocab[i] = 997;
        config.ple_head_offsets[i] = o.ngram.offsets[i] = i * 997;
    }
    lie_qwen_preparation *p = nullptr;
    assert(lie_qwen_preparation_create(&o, &p, nullptr) == LIE_OK);
    lie_qwen_preparation_sequence seq{};
    assert(lie_qwen_preparation_sequence_open(p, &seq, nullptr) == LIE_OK);
    std::array<int32_t, 6> physical{19, 77, 73, 23, 47, 79};
    qwen::NgramHistory expected_history;
    expected_history.prev = {-1, -1};
    std::array<int32_t, 2> history{-1, -1};
    std::array<uint32_t, 6> physical_rows;
    expected.resize(6 * dim); actual.resize(expected.size());
    for (unsigned chunk = 0; chunk < 2; ++chunk) {
        uint64_t ticket = 0;
        assert(lie_qwen_preparation_submit(p, &seq, chunk * 3, history.data(), history.size(),
            physical.data() + chunk * 3, 3, &ticket, nullptr) == LIE_OK);
        bool ready = false;
        for (unsigned i = 0; i < 30 && !ready; ++i) {
            uint32_t outstanding;
            assert(lie_qwen_preparation_progress(p, &outstanding, nullptr) == LIE_OK && outstanding == 1);
            assert(lie_qwen_preparation_ready(p, ticket, &ready, nullptr) == LIE_OK);
            if (!ready) { pollfd fd{table.RowReadyFd(), POLLIN, 0}; assert(poll(&fd, 1, 1000) > 0); }
        }
        assert(ready);
        if (!chunk) assert(lie_qwen_preparation_lookahead(p, &seq, ticket, physical.data(),
            physical.size(), nullptr) == LIE_OK);
        qwen::HashNgramRows(config, expected_history, {physical.data() + chunk * 3, 3}, physical_rows);
        assert(table.Read(physical_rows, expected)); // Independent direct gather remains usable.
        lie_row_stage_key key{}; lie_row_ticket row{};
        assert(lie_qwen_preparation_select(p, &seq, chunk * 3, history.data(), history.size(),
            ticket, &key, &row, nullptr) == LIE_OK);
        assert(table.BindPrepared(row, key) == LIE_ROW_OK);
        assert(lie_qwen_preparation_match(p, &seq, chunk * 3, history.data(), history.size(),
            physical.data() + chunk * 3, 3, nullptr) == LIE_OK);
        assert(table.Read(physical_rows, actual));
        assert(!memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)));
        history = expected_history.prev;
        assert(lie_qwen_preparation_confirm(p, &seq, (chunk + 1) * 3, history.data(),
            history.size(), nullptr) == LIE_OK);
        assert(lie_qwen_preparation_release(p, ticket, nullptr) == LIE_OK);
    }
    lie_qwen_preparation_info preparation;
    assert(lie_qwen_preparation_describe(p, &preparation) == LIE_OK &&
           preparation.submitted == 2 && preparation.consumed == 2 && !preparation.discarded);
    uint32_t outstanding = 91;
    assert(lie_qwen_preparation_progress(p, &outstanding, nullptr) == LIE_OK && !outstanding);
    assert(lie_qwen_preparation_sequence_close(p, &seq, nullptr) == LIE_OK);
    lie_qwen_preparation_destroy(p);
    puts("production consumer with C17 lookahead: two chunks, exact bytes and order3/EOS history pass");
}
#endif
static void tables(lie_weight_encoding encoding, gufo::core::GgmlType type) {
    constexpr size_t dim = 160, nrows = 2048, base = 29;
    size_t width;
    assert(lie_weight_row_bytes(encoding, dim, &width) == LIE_WEIGHT_OK);
    std::vector<unsigned char> bytes(base + nrows * width);
    std::mt19937 rng(1042);
    for (size_t i = base; i < bytes.size(); ++i)
        bytes[i] = static_cast<unsigned char>(rng());
    char name[] = "/tmp/lie-row-oracle-XXXXXX";
    int fd = mkstemp(name);
    assert(fd >= 0);
    assert(!unlink(name));
    assert(write(fd, bytes.data(), bytes.size()) == ssize_t(bytes.size()));
    std::string error;
    auto table = qwen::NgramTable::Open(fd, base, nrows, dim, type, &error);
    assert(table);
    assert(table->RowDim() == dim && table->Rows() == nrows && table->RowBytes() == width);
    lie_row_reader_options o;
    lie_row_reader_options_init(&o);
    o.descriptor = fd;
    o.offset = base;
    o.rows = nrows;
    o.elements = dim;
    o.encoding = encoding;
    o.readers = 4;
    lie_row_reader *reader = nullptr;
    assert(lie_row_reader_create(&o, &reader) == LIE_ROW_OK);
    close(fd); // Both readers must own their reopened handles.
    for (size_t count : {size_t(0), size_t(16), size_t(3000), size_t(16)}) {
        std::vector<uint32_t> ids(count);
        for (size_t i = 0; i < count; ++i)
            ids[i] = (i * 919) % nrows;
        std::vector<float> actual(count * dim), expected(actual.size()), decoded(dim);
        assert(table->StartRead(ids, expected));
        assert(!table->StartRead(ids, expected)); // One outstanding gather in the binding.
        lie_row_ticket ticket;
        assert(lie_row_reader_submit(reader, ids.data(), count, actual.data(), actual.size(),
                                     LIE_ROW_DEMAND, 91, &ticket) == LIE_ROW_OK);
        lie_row_completion c;
        assert(lie_row_reader_wait(reader, ticket, &c) == LIE_ROW_OK && c.status == LIE_ROW_OK);
        assert(table->WaitRead());
        assert(!table->WaitRead());
        if (count)
            assert(!std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
        for (size_t i = 0; i < count; ++i) {
            auto src = bytes.data() + base + ids[i] * width;
            if (encoding == LIE_WEIGHT_ENCODING_IQ4_NL)
                gufo::quant::DequantizeIQ4_NL(src, decoded.data(), dim);
            else
                for (size_t j = 0; j < dim; ++j) {
                    uint32_t bits = (uint32_t(src[j * 2]) | uint32_t(src[j * 2 + 1]) << 8) << 16;
                    std::memcpy(decoded.data() + j, &bits, 4);
                }
            assert(!std::memcmp(actual.data() + i * dim, decoded.data(), dim * sizeof(float)));
        }
    }
#if LIE_C17_ROW_READER
    prepared_binding(*table, dim);
#endif
    uint32_t invalid = nrows;
    std::array<float, dim> out{};
    assert(!table->StartRead(std::span(&invalid, 1), out));
    assert(!table->WaitRead());
    lie_row_reader_destroy(reader);
#if LIE_C17_ROW_READER
    auto *saved_reader=table->RowReader();join_failure=1;
    assert(!table->LieClose(&error)&&table->RowReader()==saved_reader);
    assert(!table->StartRead(std::span(&invalid,1),out));
    assert(table->LieClose(&error)&&!table->RowReader()&&!table->RowStage());
#endif
    std::printf("%s: bound reopen, empty/cached/deduplicated large gathers, direct tail and "
                "rejection pass\n",
                encoding == LIE_WEIGHT_ENCODING_BF16 ? "BF16" : "IQ4_NL");
}
int main() {
#if LIE_C17_ROW_READER
    partial_binding_retirement();
#endif
    planner();
    codec();
    tables(LIE_WEIGHT_ENCODING_BF16, gufo::core::GgmlType::kBF16);
    tables(LIE_WEIGHT_ENCODING_IQ4_NL, gufo::core::GgmlType::kIQ4_NL);
    std::printf("row oracle mode LIE_C17_ROW_READER=%d; CPU synthetic preparation only\n",
                LIE_C17_ROW_READER);
}
