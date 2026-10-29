// SPDX-License-Identifier: MIT
// Actual three loader bodies; the original arithmetic helper records inputs.
#include "q2-panel-row-coordinates.h"
#include "actual-dot-recorder.inc"
#define __device__
#define __forceinline__ inline
namespace fixture {
#include "q2-panel-row-dot-body.inc"
}
#undef __device__
#undef __forceinline__
int main() {
    std::size_t addresses=0;
    for(unsigned expert=0;expert<512;++expert)for(unsigned row=0;row<2560;++row)
    for(unsigned sb=0;sb<3;++sb) {
        const auto coordinate=lie_q2_panel_row_encode(expert,row)+sb;
        const auto block=(expert*2560+row)*3+sb;
        assert((coordinate&3u)==sb&&(coordinate>>2)==expert*2560+row);
        for(unsigned word=0;word<16;++word) {
            const auto a=lie_q2_panel_load_make(block,word);
            const auto b=lie_q2_panel_row_load_make(coordinate,word);
            assert(a.code==b.code&&a.scales==b.scales&&a.dm==b.dm);addresses+=3;
        }
    }
    assert(addresses==188743680);
    const std::size_t bytes=2*LIE_Q2_PANEL_EXPERT_BYTES;
    // Construct the original typed blocks; only transport their object bytes.
    // An array of uint32_t reinterpreted as block_q2_K would not establish the
    // original objects' C++ lifetime for the actual row-major reader.
    assert(bytes%sizeof(fixture::block_q2_K)==0);
    std::vector<fixture::block_q2_K> source(bytes/sizeof(fixture::block_q2_K));
    std::vector<std::uint32_t> panel(bytes/4);
    auto* source_bytes=reinterpret_cast<unsigned char*>(source.data());
    std::array<fixture::block_q8_1,24> input{};
    for(unsigned b=0;b<input.size();++b) {
        input[b].ds=float(b*13+1);
        for(unsigned i=0;i<32;++i)input[b].qs[i]=static_cast<std::int8_t>((b*37+i*19)%251-125);
    }
    std::size_t comparisons=0;
    for(unsigned bank=0;bank<3;++bank) {
        for(std::size_t i=0;i<bytes/4;++i) {
            const auto word=std::uint32_t(i)*UINT32_C(0x9e3779b9)^(bank*UINT32_C(0xdeadbeef));
            std::memcpy(source_bytes+4*i,&word,sizeof(word));
        }
        for(std::size_t i=0;i<bytes/4;++i) {
            std::uint32_t word;
            std::memcpy(&word,source_bytes+4*i,sizeof(word));
            panel[lie_q2_weight_panel_word(i)]=word;
        }
        for(unsigned block=0;block<2*2560*3;++block)for(unsigned word=0;word<16;++word) {
            const auto* x=input.data()+(block%3)*8;
            fixture::lie_q2_panel_rowmajor_dot(source.data(),x,int(block),int(word));
            const auto expected=fixture::captured;
            fixture::lie_q2_panel_native_dot(panel.data(),x,int(block),int(word));
            assert(expected==fixture::captured);
            const auto coordinate=((block/3)<<2)+(block%3);
            assert(fixture::lie_q2_panel_row_dot(panel.data(),x,int(coordinate),int(word))==123.75f);
            assert(expected==fixture::captured);++comparisons;
        }
    }
    unsigned mutants=0;
    for(const std::size_t at:{lie_q2_panel_native_code(0,0),lie_q2_panel_native_scales(0),lie_q2_panel_native_dm(0)}) {
        fixture::lie_q2_panel_rowmajor_dot(source.data(),input.data(),0,0);
        const auto expected=fixture::captured;panel[at/4]^=1;
        fixture::lie_q2_panel_row_dot(panel.data(),input.data(),0,0);
        assert(!(expected==fixture::captured));panel[at/4]^=1;++mutants;
    }
    assert(comparisons==737280&&mutants==3&&fixture::calls==3*comparisons+6);
    std::printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,"
        "\"address_fields\":%zu,\"three_loader_argument_sets\":%zu,\"wrong_field_mutants\":%u,"
        "\"arithmetic_is_argument_recorder\":true,\"GPU_numerics_qualified\":false}\n",addresses,comparisons,mutants);
}
