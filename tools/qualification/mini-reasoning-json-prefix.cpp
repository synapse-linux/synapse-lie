// SPDX-License-Identifier: MIT
// Read framed physical output bytes. Report the first byte refused by the
// production Qwen JSON-object grammar without emitting any model content.
#include "gufo_tool_constraints.hpp"
#include "lie/qwen_chat.h"
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) try {
    lie_generation_constraints request{};
    request.thinking = true;
    request.format = LIE_FORMAT_JSON_OBJECT;
    if (argc == 2 && std::string(argv[1]) == "--require-reasoning-object")
        request.required_answer_close = lie_qwen_reasoning_format()->close_marker;
    else if (argc != 1)
        throw std::invalid_argument("usage: probe [--require-reasoning-object]");
    const auto grammar = lie_gufo::generation_grammar(request, lie_qwen_tool_syntax());
    if (!grammar) throw std::runtime_error("missing JSON-object grammar");
    size_t length;
    while (std::cin >> length) {
        if (length > 16 * 1024 * 1024 || std::cin.get() != '\n')
            throw std::runtime_error("invalid frame header");
        std::string bytes(length, '\0');
        if (!std::cin.read(bytes.data(), static_cast<std::streamsize>(length)) || std::cin.get() != '\n')
            throw std::runtime_error("short frame");
        auto state = grammar->Start();
        std::optional<size_t> rejected;
        for (size_t i = 0; i < bytes.size(); ++i) {
            state = grammar->Advance(state, static_cast<unsigned char>(bytes[i]));
            if (state.empty()) {
                rejected = i;
                break;
            }
        }
        if (rejected) std::cout << "byte " << *rejected << '\n';
        else std::cout << (grammar->Complete(state) ? "complete" : "incomplete") << '\n';
    }
    if (!std::cin.eof()) throw std::runtime_error("invalid frame");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
