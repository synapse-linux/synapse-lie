// SPDX-License-Identifier: MIT
// Run the selected AR and MTP target sampler on one saved vocabulary row.
#include "gufo_selected_request_sampler.hpp"
#include "gufo_tool_constraints.hpp"
#include "lie/qwen_chat.h"
#include "lie/qwen_tokenizer.h"
#include <bit>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using Sampler = lie_gufo::SelectedRequestSampler;
using Id = Sampler::TokenId;

static void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static std::vector<Id> input_ids(uint32_t vocab) {
    size_t n;
    check(bool(std::cin >> n) && n <= 262144, "token count");
    std::vector<Id> ids(n);
    for (auto &id : ids) check(bool(std::cin >> id) && id < vocab, "physical ID");
    return ids;
}

int main(int argc, char **argv) try {
    const bool object = argc == 5 && std::string_view(argv[4]) == "--object-dry8";
    check((argc == 4 || object) && std::endian::native == std::endian::little,
          "usage: probe header logical-size target.f32 [--object-dry8]");
    std::ifstream header(argv[1], std::ios::binary | std::ios::ate);
    const auto length = header.tellg();
    check(length > 0 && length <= LIE_GGUF_HEADER_LIMIT, "metadata length");
    std::vector<char> bytes(static_cast<size_t>(length));
    header.seekg(0);
    check(bool(header.read(bytes.data(), length)), "metadata read");
    lie_error error{};
    lie_gguf_catalog *catalog = nullptr;
    check(lie_gguf_catalog_parse(bytes.data(), bytes.size(), std::stoull(argv[2]), &catalog, &error) == LIE_OK, error.message);
    lie_qwen_tokenizer *tokenizer = nullptr;
    check(lie_qwen_tokenizer_open(catalog, &tokenizer, &error) == LIE_OK, error.message);
    lie_gguf_catalog_close(&catalog);
    const uint32_t vocab = lie_qwen_tokenizer_vocab_size(tokenizer);
    auto constraint = std::make_shared<gufo::sampling::TokenConstraint>();
    std::vector<Id> stops;
    constraint->vocabulary = std::make_shared<gufo::sampling::ConstraintVocabulary>(vocab, [&](uint32_t id) {
        size_t n = 0;
        auto rc = lie_qwen_token_text(tokenizer, id, nullptr, 0, &n, &error);
        check(rc == LIE_OK || rc == LIE_BUFFER_SMALL, "piece length");
        std::string piece(n, '\0');
        check(lie_qwen_token_text(tokenizer, id, piece.data(), n, &n, &error) == LIE_OK, error.message);
        const bool stop = lie_qwen_token_is_stop(tokenizer, id);
        if (stop) stops.push_back(id);
        return gufo::sampling::ConstraintVocabulary::Piece{std::move(piece), stop};
    });
    lie_qwen_tokenizer_close(&tokenizer);
    check(stops == std::vector<Id>{248044, 248046}, "Qwen stop IDs");
    const Id eos = stops.back();
    lie_generation_constraints opts{};
    opts.thinking = true;
    opts.format = object ? LIE_FORMAT_JSON_OBJECT : LIE_FORMAT_TEXT;
    opts.required_answer_close = lie_qwen_reasoning_format()->close_marker;
    constraint->grammar = lie_gufo::generation_grammar(opts, lie_qwen_tool_syntax());
    std::vector<float> logits(vocab);
    std::ifstream file(argv[3], std::ios::binary);
    check(bool(file.read(reinterpret_cast<char*>(logits.data()), vocab * sizeof(float))) &&
          file.peek() == std::char_traits<char>::eof(), "vocabulary row");

    auto breakers = std::make_shared<std::vector<lie_dry_breaker>>();
    for (auto head : input_ids(vocab)) breakers->push_back({head, 0, {}});
    auto dry = std::make_shared<lie_gufo::DryConfig>();
    dry->options = {LIE_DRY_ABI, sizeof(lie_dry_options), 5.359375f, 1.75f, 11, 64};
    if (object) {
        dry->options.multiplier = 1;
        dry->options.allowed_length = 8;
    }
    dry->vocabulary = vocab;
    dry->breakers = breakers;
    const auto prompt = input_ids(vocab), prefix = input_ids(vocab);
    Sampler::SamplingConfig config;
    config.temperature = 1; config.top_k = 20; config.top_p = 0.95f;
    config.seed = 42; config.dry = dry;
    Sampler off(config, prompt);
    config.constraint = constraint;
    Sampler on(config, prompt);
    off.Accept(prefix);
    on.Accept(prefix);
    const auto p = off.Distribution(logits), q = on.Distribution(logits);
    const auto mask = on.SamplingObservationAllowed();
    check(mask && mask->size() == vocab, "missing target mask");
    for (auto stop : stops) check(!mask->at(stop) && q.probability(stop) == 0, "premature stop");
    // Apply the grammar mask to a copy of the row, then independently run
    // the ordinary sampler. An unfinished JSON string can exclude ordinary
    // tokens as well as the two model stop IDs.
    auto oracle_logits = logits;
    for (Id id = 0; id < vocab; ++id) {
        if (!mask->at(id)) {
            check(object || id == stops.front() || id == eos, "unexpected text mask");
            oracle_logits[id] = -std::numeric_limits<float>::infinity();
        }
    }
    const auto oracle = off.Distribution(oracle_logits);
    check(q.entries().size() == oracle.entries().size(), "target support");
    for (size_t i = 0; i < q.entries().size(); ++i) {
        const auto a = q.entries()[i], b = oracle.entries()[i];
        check(a.token == b.token && a.value == b.value && mask->at(a.token), "target probability");
    }
    const auto first_off = off.Sample(logits), first_on = on.Sample(logits);
    uint64_t seed = 0;
    for (; seed < 4096; ++seed) {
        uint64_t draw = seed;
        if (p.Sample(&draw) == eos) break;
    }
    check(seed < 4096, "could not reproduce stop with a fixed seed");
    off.SetRngState(seed); on.SetRngState(seed);
    check(off.Sample(logits) == eos, "baseline draw");
    uint64_t expected_rng = seed;
    const auto expected = oracle.Sample(&expected_rng);
    check(on.Sample(logits) == expected && on.rng_state() == expected_rng, "guarded AR draw");

    // Deliberately propose each forbidden stop with probability one. This
    // exercises verification/residual sampling, not an observed draft event.
    float one = 1.0f;
    for (Id stop : stops) {
        lie_sampling_proposal_view proposal;
        lie_sampling_proposal_view_init(&proposal);
        proposal.ids = &stop; proposal.probabilities = &one; proposal.count = 1;
        proposal.token = stop; proposal.probability = one;
        on.SetRngState(seed); const auto [token, accepted] = on.VerifyProposal(logits, &proposal);
        check(!accepted && q.probability(token) > 0 && mask->at(token), "forbidden draft accepted");
        on.DeferSample(token);
        const auto saved = on.rng_state();
        check(on.Sample(logits) == token && on.rng_state() == saved, "deferred residual draw");
    }
    const auto draft = on.WithoutConstraint().Distribution(logits);
    check(draft.entries().size() == p.entries().size(), "unconstrained draft support");
    for (size_t i = 0; i < p.entries().size(); ++i) {
        const auto a = draft.entries()[i], b = p.entries()[i];
        check(a.token == b.token && a.value == b.value, "unconstrained draft probability");
    }
    std::cout << std::setprecision(17) << p.probability(eos) << ' ' << q.entries().size()
              << ' ' << first_off << ' ' << first_on << ' ' << seed << ' ' << expected;
    if (object) std::cout << ' ' << q.probability(first_on);
    std::cout << '\n';
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
