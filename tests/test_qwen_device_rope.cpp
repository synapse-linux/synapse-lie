// SPDX-License-Identifier: MIT
#include "lie/qwen_device_rope.h"
#include <type_traits>
#include <cstdio>
#include <initializer_list>
extern "C" int lie_test_f16_projection_policy(void);
extern "C" lie_qwen_device_rope lie_test_device_rope_from_c(void);
extern "C" void lie_test_device_rope_offsets(size_t[6]);
static_assert(std::is_standard_layout_v<lie_qwen_device_rope>);
static_assert(std::is_trivially_copyable_v<lie_qwen_device_rope>);
static_assert(std::is_aggregate_v<lie_qwen_device_rope>);
int main() {
    const lie_qwen_device_rope cpp{};
    const auto c=lie_test_device_rope_from_c();
    for(auto r:{cpp,c})if(r.positions||r.prefix_length||r.delta||r.lie_frequencies||
        r.lie_attention!=1.0F||r.lie_rotary_dim)return 1;
    size_t actual[6];lie_test_device_rope_offsets(actual);
    const size_t expected[]={offsetof(lie_qwen_device_rope,positions),
        offsetof(lie_qwen_device_rope,prefix_length),offsetof(lie_qwen_device_rope,delta),
        offsetof(lie_qwen_device_rope,lie_frequencies),offsetof(lie_qwen_device_rope,lie_attention),sizeof(cpp)};
    for(unsigned i=0;i<6;++i)if(actual[i]!=expected[i])return 1;
    return lie_test_f16_projection_policy();
}
