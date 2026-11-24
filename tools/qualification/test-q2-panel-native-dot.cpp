// SPDX-License-Identifier: MIT
// Actual generated loader bodies; arithmetic helper records inputs only.
#include "q2-panel-native-load.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define __device__
#define __forceinline__ inline
namespace fixture {
struct half2 { std::uint32_t bits; };
struct block_q2_K { std::uint8_t scales[16],qs[64];half2 dm; };
struct block_q8_1 { float ds;std::int8_t qs[32]; };
static_assert(sizeof(block_q2_K)==84 && offsetof(block_q2_K,dm)==80);
static_assert(sizeof(block_q8_1)==36);
constexpr int QR2_K=4,QI8_1=8;
struct Capture {
    int v{};std::array<int,4> u{};std::array<std::uint8_t,4> scales{};
    std::uint32_t dm{};std::array<std::uint32_t,4> d8{};
    bool operator==(const Capture&)const=default;
};
static Capture captured;
static std::uint64_t calls;
static int get_int_b4(const void* p,int at) {
    int value;std::memcpy(&value,static_cast<const unsigned char*>(p)+4*at,4);return value;
}
static float __low2float(float value) {return value;}
static float vec_dot_q2_K_q8_1_impl_mmvq(const int& v,const int* u,
        const std::uint8_t* scales,const half2& dm,const float* d8) {
    ++calls;captured.v=v;captured.dm=dm.bits;
    for(unsigned i=0;i<4;++i) {
        captured.u[i]=u[i];captured.scales[i]=scales[2*i];
        std::memcpy(&captured.d8[i],&d8[i],4);
    }
    return 123.75f; // A transport marker, never a dot product.
}
#include "q2-panel-rowmajor-dot-body.inc"
#include "q2-panel-native-dot-body.inc"
}
#undef __device__
#undef __forceinline__
int main() {
    std::size_t address_checks=0;
    for(std::uint32_t block=0;block<512u*2560u*3u;++block) {
        const auto first=lie_q2_panel_load_make(block,0);
        assert(first.scales==lie_q2_panel_native_scales(block));
        assert(first.dm==lie_q2_panel_native_dm(block));
        address_checks+=2;
        for(std::uint32_t word=0;word<16;++word) {
            const auto at=lie_q2_panel_load_make(block,word);
            assert(at.code==lie_q2_panel_native_code(block,word));
            assert(at.code<=330301440u-4u);++address_checks;
        }
    }
    assert(address_checks==70778880);
    constexpr std::size_t bytes=2*LIE_Q2_PANEL_EXPERT_BYTES;
    std::vector<std::uint32_t> source(bytes/4),panel(bytes/4);
    std::array<fixture::block_q8_1,24> input{};
    for(unsigned b=0;b<input.size();++b) {
        input[b].ds=float(b*13+1);
        for(unsigned i=0;i<32;++i)input[b].qs[i]=static_cast<std::int8_t>((b*37+i*19)%251-125);
    }
    std::size_t comparisons=0;
    for(unsigned bank=0;bank<3;++bank) {
        for(std::size_t i=0;i<source.size();++i)
            source[i]=std::uint32_t(i)*UINT32_C(0x9e3779b9)^(bank*UINT32_C(0xdeadbeef));
        for(std::size_t i=0;i<source.size();++i)panel[lie_q2_weight_panel_word(i)]=source[i];
        for(int block=0;block<2*2560*3;++block)for(int iqs=0;iqs<16;++iqs) {
            const auto* x=input.data()+(block%3)*8;
            assert(fixture::lie_q2_panel_rowmajor_dot(source.data(),x,block,iqs)==123.75f);
            const auto expected=fixture::captured;
            assert(fixture::lie_q2_panel_native_dot(panel.data(),x,block,iqs)==123.75f);
            assert(expected==fixture::captured);++comparisons;
        }
    }
    assert(fixture::calls==2*comparisons && comparisons==737280);
    unsigned mutants=0;
    for(const std::size_t at:{lie_q2_panel_native_code(0,0),lie_q2_panel_native_scales(0),lie_q2_panel_native_dm(0)}) {
        fixture::lie_q2_panel_rowmajor_dot(source.data(),input.data(),0,0);
        const auto expected=fixture::captured;
        panel[at/4]^=1;
        fixture::lie_q2_panel_native_dot(panel.data(),input.data(),0,0);
        assert(!(expected==fixture::captured));panel[at/4]^=1;++mutants;
    }
    std::printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"model_inference\":false,"
        "\"actual_native_loader_input_pairs\":%zu,\"wrong_field_mutants\":%u,"
        "\"original_Q8_input_bits_and_raw_Q2_fields_exact\":true,\"arithmetic_replaced_by_recorder\":true,"
        "\"numeric_reduction_tested\":false,\"full_tensor_address_checks\":%zu}\n",comparisons,mutants,address_checks);
}
