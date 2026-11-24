// SPDX-License-Identifier: MIT
// Host replay. Reads GGUF header metadata and physical IDs, never model tensors.
#include "lie/qwen_chat.h"
#include "lie/qwen_tokenizer.h"
#include "src/core/json_constraint.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
using namespace gufo::sampling;
static void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

int main(int argc, char **argv) try {
    check(argc == 3, "usage: endpoint header logical-bytes");
    std::ifstream file(argv[1], std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    check(length > 0 && length <= LIE_GGUF_HEADER_LIMIT, "header length");
    std::vector<char> header(static_cast<size_t>(length));
    file.seekg(0);
    check(static_cast<bool>(file.read(header.data(), length)), "header read");
    lie_error error{};
    lie_gguf_catalog *catalog = nullptr;
    lie_qwen_tokenizer *tokenizer = nullptr;
    check(lie_gguf_catalog_parse(header.data(), header.size(), std::stoull(argv[2]), &catalog, &error) == LIE_OK, error.message);
    check(lie_qwen_tokenizer_open(catalog, &tokenizer, &error) == LIE_OK, error.message);
    lie_gguf_catalog_close(&catalog);
    const uint32_t size = lie_qwen_tokenizer_vocab_size(tokenizer);
    std::vector<uint32_t> stops;
    std::vector<uint8_t> empty(size);
    auto v = std::make_shared<ConstraintVocabulary>(size, [&](uint32_t id) {
        size_t n = 0;
        lie_status rc = lie_qwen_token_text(tokenizer, id, nullptr, 0, &n, &error);
        check(rc == LIE_OK || rc == LIE_BUFFER_SMALL, "piece sizing");
        std::string piece(n, '\0');
        check(lie_qwen_token_text(tokenizer, id, piece.data(), n, &n, &error) == LIE_OK, error.message);
        const bool stop = lie_qwen_token_is_stop(tokenizer, id);
        if (stop) stops.push_back(id);
        empty[id] = piece.empty() && !stop;
        return ConstraintVocabulary::Piece{std::move(piece), stop};
    });
    lie_qwen_tokenizer_close(&tokenizer);
    check(!stops.empty(), "empty stop set");
    auto close = lie_qwen_reasoning_format()->close_marker;
    TokenConstraint constraint;
    constraint.vocabulary = v;
    constraint.grammar = JsonConstraint::ReasoningText(close, std::strlen(close));
    const auto &grammar = *constraint.grammar;
    using Mask = std::shared_ptr<const std::vector<uint8_t>>;
    std::map<Mask, bool> validated;
    auto allowed = [&](const JsonConstraint::State &state) {
        Mask mask = constraint.Allowed(state);
        const bool complete = grammar.Complete(state);
        if (!validated.contains(mask)) {
            for (uint32_t id = 0; id < size; ++id) {
                const bool stop = std::find(stops.begin(), stops.end(), id) != stops.end();
                check(bool(mask->at(id)) == (stop ? complete : !empty[id]), "unexpected masked ID");
            }
            validated.emplace(mask, complete);
        } else {
            check(validated.at(mask) == complete, "inconsistent cached stop state");
        }
        return mask;
    };
    size_t count, replies = 0, total = 0;
    while (std::cin >> count) {
        check(count <= 262144, "physical reply length");
        auto state = grammar.Start();
        size_t first = 0;
        for (size_t i = 0; i < count; ++i) {
            uint32_t id;
            check(bool(std::cin >> id) && id < size, "invalid physical ID");
            check(allowed(state)->at(id), "archived content token refused");
            state = v->Accept(grammar, state, id);
            if (!first && grammar.Complete(state)) first = i + 1;
        }
        std::cout << replies++ << ' ' << count << ' ' << bool(allowed(state)->at(stops.front())) << ' ' << first << '\n';
        total += count;
    }
    check(std::cin.eof() && replies, "expected complete reply stream");
    std::cerr << "vocab " << size << " stop_ids";
    for (auto id : stops) std::cerr << ' ' << id;
    std::cerr << " empty_nonstop " << std::count(empty.begin(), empty.end(), true)
              << " checked_masks " << validated.size() << " tokens " << total << '\n';
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
