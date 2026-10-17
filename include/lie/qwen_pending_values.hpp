// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_PENDING_VALUES_HPP
#define LIE_QWEN_PENDING_VALUES_HPP
#include "lie/qwen_pending_values.h"
#include "lie/session_storage.hpp"
#include <cstddef>
#include <type_traits>
#include <utility>
namespace lie::qwen {
template<class T> class PendingValues {
    static_assert(std::is_trivially_copyable_v<T>);
    static_assert(alignof(T) <= alignof(std::max_align_t));
    lie_qwen_pending_values values_{};
public:
    PendingValues() = default;
    ~PendingValues() { lie_qwen_pending_values_release(&values_); }
    PendingValues(const PendingValues&) = delete;
    PendingValues& operator=(const PendingValues&) = delete;
    PendingValues(PendingValues&& other) noexcept : values_(other.values_) {
        other.values_ = {};
    }
    PendingValues& operator=(PendingValues&& other) noexcept {
        if (this != &other) {
            lie_qwen_pending_values_release(&values_);
            values_ = other.values_;
            other.values_ = {};
        }
        return *this;
    }
    void push_back(const T& value) {
        session_storage::Check(lie_qwen_pending_values_append(
            &values_, &value, sizeof(T)));
    }
    const T& operator[](std::size_t index) const noexcept {
        return *static_cast<const T*>(lie_qwen_pending_values_at(&values_, index));
    }
    const T& back() const noexcept { return (*this)[values_.count - 1]; }
    std::size_t size() const noexcept { return values_.count; }
};
}
#endif
