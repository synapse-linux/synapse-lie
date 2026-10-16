// SPDX-License-Identifier: MIT
#ifndef LIE_SESSION_STORAGE_HPP
#define LIE_SESSION_STORAGE_HPP
#include "lie/session_storage.h"
#include <cstdint>
#include <iterator>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <utility>
namespace lie::session_storage {
inline void Check(lie_status status) {
    if(status==LIE_OK)return;
    if(status==LIE_RESOURCE_LIMIT)throw std::bad_alloc();
    throw std::length_error("Invalid session host storage range");
}
template<class T> inline constexpr lie_session_storage_type Type = [] {
    static_assert(std::is_same_v<T,std::int32_t>||std::is_same_v<T,float>);
    if constexpr(std::is_same_v<T,std::int32_t>)return LIE_SESSION_STORAGE_I32;
    else return LIE_SESSION_STORAGE_F32;
}();
template<class T> class Buffer;
// Borrowed compatibility projection only; all allocation/growth/move/retirement
// belongs to the C17 owner. No payload arithmetic or session control here.
template<class T> class View {
protected:
    lie_session_buffer *body_;
public:
    explicit View(lie_session_buffer *body):body_(body){}
    using value_type=T;
    using iterator=T*;
    using const_iterator=const T*;
    T *data() noexcept {return static_cast<T*>(body_->data);}
    const T *data() const noexcept {return static_cast<const T*>(body_->data);}
    std::size_t size() const noexcept {return body_->count;}
    std::size_t capacity() const noexcept {return body_->capacity;}
    bool empty() const noexcept {return !size();}
    iterator begin() noexcept {return data();}
    const_iterator begin() const noexcept {return data();}
    iterator end() noexcept {return data()?data()+size():nullptr;}
    const_iterator end() const noexcept {return data()?data()+size():nullptr;}
    T& operator[](std::size_t i) noexcept {return data()[i];}
    const T& operator[](std::size_t i) const noexcept {return data()[i];}
    void resize(std::size_t n){Check(lie_session_buffer_resize(body_,n));}
    void reserve(std::size_t n){Check(lie_session_buffer_reserve(body_,n));}
    void clear() noexcept {lie_session_buffer_clear(body_);}
    void push_back(const T& value){Check(lie_session_buffer_append(body_,&value,1));}
    template<std::contiguous_iterator Iterator>
    iterator insert(iterator position,Iterator first,Iterator last) {
        if(position!=end())throw std::length_error("Session storage only appends");
        const auto before=size();
        const auto count=first==last?0:static_cast<std::size_t>(last-first);
        Check(lie_session_buffer_append(body_,count?std::to_address(first):nullptr,count));
        return data()?data()+before:nullptr;
    }
    template<std::contiguous_iterator Iterator>
    void assign(Iterator first,Iterator last) {
        const auto count=first==last?0:static_cast<std::size_t>(last-first);
        Check(lie_session_buffer_assign(body_,count?std::to_address(first):nullptr,count));
    }
    View& operator=(Buffer<T>&& from) {
        Check(lie_session_buffer_move(body_,from.native()));return *this;
    }
};
// Used only for prevalidated restore temporaries; transfer remains O(1), before
// the same publication point as the original vector move assignment.
template<class T> class Buffer:public View<T> {
    lie_session_buffer owned_{nullptr,0,0,Type<T>};
public:
    Buffer():View<T>(&owned_){}
    explicit Buffer(std::size_t count):Buffer(){this->resize(count);}
    ~Buffer(){lie_session_buffer_release(&owned_);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    Buffer(Buffer&& other):Buffer(){Check(lie_session_buffer_move(&owned_,&other.owned_));}
    Buffer& operator=(Buffer&& other) {
        Check(lie_session_buffer_move(&owned_,&other.owned_));return *this;
    }
    lie_session_buffer *native() noexcept {return &owned_;}
};
// Nonmovable lifetime guard around the actual C17 session host root.
struct QwenHost:lie_qwen_session_host {
    QwenHost(){lie_qwen_session_host_init(this);}
    ~QwenHost(){lie_qwen_session_host_release(this);}
    QwenHost(const QwenHost&)=delete;
    QwenHost& operator=(const QwenHost&)=delete;
};
}
#endif
