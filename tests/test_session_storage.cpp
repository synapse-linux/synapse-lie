// SPDX-License-Identifier: MIT
// Original host-container oracle only; no model, payload arithmetic or GPU.
#include "lie/session_storage.hpp"
#include <array>
#include <cassert>
#include <bit>
#include <cstring>
#include <iostream>
#include <span>
#include <vector>
static bool fail_allocation;
static unsigned allocation_calls;
static void *tracked[3];
static unsigned released[3],release_count;
extern "C" void *__real_malloc(std::size_t);
extern "C" void __real_free(void*);
extern "C" void *__wrap_malloc(std::size_t bytes) {
    ++allocation_calls;
    return fail_allocation?nullptr:__real_malloc(bytes);
}
extern "C" void __wrap_free(void *p) {
    if(p)for(unsigned i=0;i<3;++i)if(p==tracked[i])released[release_count++]=i;
    __real_free(p);
}
template<class T> static void equal(const lie::session_storage::View<T>& actual,
    const std::vector<T>& expected) {
    assert(actual.size()==expected.size()&&actual.capacity()==expected.capacity());
    if(actual.size())assert(!std::memcmp(actual.data(),expected.data(),actual.size()*sizeof(T)));
    std::span<const T> span=actual;
    assert(span.size()==expected.size());
}
static std::uint32_t random_value=0x327f001;
static std::uint32_t random_word() {
    random_value^=random_value<<13;random_value^=random_value>>17;random_value^=random_value<<5;
    return random_value;
}
template<class T> static T value(std::uint32_t bits) {
    if constexpr(std::is_same_v<T,float>)return std::bit_cast<float>(bits);
    else return std::bit_cast<std::int32_t>(bits);
}
template<class T> static void oracle() {
    lie::session_storage::Buffer<T> actual;
    std::vector<T> expected;
    assert(lie_session_buffer_max_count(actual.native())==expected.max_size());
    for(unsigned step=0;step<10000;++step) {
        auto operation=random_word()%7;
        if(operation==0) {
            T v=value<T>(random_word());actual.push_back(v);expected.push_back(v);
        } else if(operation==1) {
            auto n=random_word()%256;actual.resize(n);expected.resize(n);
        } else if(operation==2) {
            std::array<T,17> values;
            for(auto& v:values)v=value<T>(random_word());
            auto n=random_word()%values.size();
            actual.insert(actual.end(),values.begin(),values.begin()+n);
            expected.insert(expected.end(),values.begin(),values.begin()+n);
        } else if(operation==3) {
            actual.clear();expected.clear();
        } else if(operation==4) {
            auto n=random_word()%300;actual.reserve(n);expected.reserve(n);
        } else if(operation==5) {
            std::array<T,29> values;
            for(auto& v:values)v=value<T>(random_word());
            auto n=random_word()%values.size();
            actual.assign(values.begin(),values.begin()+n);
            expected.assign(values.begin(),values.begin()+n);
        } else if(!expected.empty()) {
            actual.push_back(actual[actual.size()-1]);expected.push_back(expected.back());
        }
        equal(actual,expected);
    }
    auto before=*actual.native();
    std::vector<unsigned char> saved(actual.size()*sizeof(T));
    if(actual.size())std::memcpy(saved.data(),actual.data(),saved.size());
    fail_allocation=true;
    try {actual.reserve(actual.capacity()+1);assert(false);}catch(const std::bad_alloc&){}
    fail_allocation=false;
    assert(actual.native()->data==before.data&&actual.size()==before.count&&actual.capacity()==before.capacity);
    if(!saved.empty())assert(!std::memcmp(actual.data(),saved.data(),saved.size()));
    try {actual.resize(actual.native()->capacity+actual.native()->capacity+
        lie_session_buffer_max_count(actual.native()));assert(false);}catch(const std::length_error&){}
    equal(actual,expected);
    lie::session_storage::Buffer<T> restored(3);
    T *address=restored.data();
    auto calls=allocation_calls;fail_allocation=true;
    actual=std::move(restored);
    fail_allocation=false;
    assert(allocation_calls==calls&&actual.data()==address&&actual.size()==3&&restored.empty());
    assert(lie_session_buffer_move(actual.native(),actual.native())==LIE_OK);
    assert(actual.data()==address&&actual.size()==3);
}
int main() {
    static_assert(std::is_trivially_copyable_v<lie_qwen_session_stats>);
    lie_qwen_session_stats default_stats;
    assert(!default_stats.cycles&&!default_stats.drafted&&!default_stats.accepted);
    oracle<std::int32_t>();oracle<float>();
    {
        lie::session_storage::QwenHost host;
        lie::session_storage::View<std::int32_t> tokens(&host.tokens);
        lie::session_storage::View<float> logits(&host.logits),verify(&host.verify_logits);
        assert(host.valid&&!host.hidden_base&&!host.draft_token&&!host.statistics.cycles);
        tokens.resize(7);logits.resize(19);verify.resize(38);
        assert(lie_qwen_session_host_owned_bytes(&host)==(7+19+38)*4);
        for(unsigned i=0;i<7;++i)assert(tokens[i]==0);
        for(unsigned i=0;i<19;++i)assert(std::bit_cast<std::uint32_t>(logits[i])==0);
        lie::session_storage::Buffer<std::int32_t> restored(11);
        auto *address=restored.data();tokens=std::move(restored);
        assert(tokens.data()==address&&restored.empty());
        tracked[0]=tokens.data();tracked[1]=logits.data();tracked[2]=verify.data();
        release_count=0;
        lie_qwen_session_host_release(&host);
        assert(!host.valid&&tokens.empty()&&logits.empty()&&verify.empty());
        assert(!lie_qwen_session_host_owned_bytes(&host));
        assert(release_count==3&&released[0]==2&&released[1]==1&&released[2]==0);
        for(auto& p:tracked)p=nullptr;
    }
    lie_session_buffer a{nullptr,0,0,LIE_SESSION_STORAGE_I32};
    assert(lie_session_buffer_resize(&a,3)==LIE_OK);
    auto *data=static_cast<std::int32_t*>(a.data);data[0]=1;data[1]=2;data[2]=3;
    assert(lie_session_buffer_append(&a,data,3)==LIE_OK);
    data=static_cast<std::int32_t*>(a.data);
    assert(data[3]==1&&data[4]==2&&data[5]==3);
    assert(lie_session_buffer_assign(&a,data+2,3)==LIE_OK);
    data=static_cast<std::int32_t*>(a.data);assert(data[0]==3&&data[1]==1&&data[2]==2);
    auto before=a;
    std::array<std::int32_t,12> external{};
    fail_allocation=true;
    assert(lie_session_buffer_append(&a,external.data(),12)==LIE_RESOURCE_LIMIT);
    assert(a.data==before.data&&a.count==before.count&&a.capacity==before.capacity);
    assert(lie_session_buffer_assign(&a,external.data(),12)==LIE_RESOURCE_LIMIT);
    assert(a.data==before.data&&a.count==before.count&&a.capacity==before.capacity);
    assert(lie_session_buffer_resize(&a,12)==LIE_RESOURCE_LIMIT);
    assert(a.data==before.data&&a.count==before.count&&a.capacity==before.capacity);
    fail_allocation=false;
    assert(data[0]==3&&data[1]==1&&data[2]==2);
    assert(lie_session_buffer_append(&a,static_cast<char*>(a.data)+a.capacity*4,1)==LIE_INVALID);
    assert(a.data==before.data&&a.count==before.count&&a.capacity==before.capacity);
    lie_session_buffer wrong{nullptr,0,0,LIE_SESSION_STORAGE_F32};
    assert(lie_session_buffer_move(&wrong,&a)==LIE_INVALID&&a.data==before.data);
    lie_session_buffer_release(&a);lie_session_buffer_release(&wrong);
    std::cout<<"CPU C17 session host oracle: 20000 vector operations, allocation rollback, exact move, alias/zero/stats/retirement; no GPU/model forward\n";
}
