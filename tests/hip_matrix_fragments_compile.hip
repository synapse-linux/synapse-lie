// SPDX-License-Identifier: MIT
// Compiler-only ABI/instantiation witness. No launch or inference occurs.
#include "qfn_mmq_prelude.h"
namespace original_fragments {
#include "common.hpp"
#include "mma.hpp"
}
#include "matrix_fragments.hpp"
namespace old_matrix=original_fragments::ggml_hip_mma;
namespace owned_matrix=lie::hip_matrix::ggml_hip_mma;
template<int i,int j,typename T,int layout>struct fragment_abi {
    using old_type=old_matrix::tile<i,j,T,static_cast<old_matrix::data_layout>(layout)>;
    using owned_type=owned_matrix::tile<i,j,T,static_cast<owned_matrix::data_layout>(layout)>;
    static_assert(sizeof(old_type)==sizeof(owned_type));
    static_assert(alignof(old_type)==alignof(owned_type));
};
template<int layout>struct layouts {
    fragment_abi<16,8,int,layout> a;
    fragment_abi<16,16,int,layout> b;
    fragment_abi<8,8,int,layout> c;
    fragment_abi<16,8,float,layout> d;
    fragment_abi<16,16,float,layout> e;
    fragment_abi<16,8,half2,layout> f;
    fragment_abi<8,8,half2,layout> g;
    fragment_abi<32,4,half2,layout> h;
    fragment_abi<16,8,__hip_bfloat162,layout> k;
};
static_assert(sizeof(layouts<0>)>0 && sizeof(layouts<10>)>0 && sizeof(layouts<20>)>0 &&
              sizeof(layouts<30>)>0 && sizeof(layouts<40>)>0);
__global__ void lie_matrix_fragments_compile(int *old_out,int *owned_out) {
    constexpr auto old_layout=old_matrix::get_input_data_layout();
    constexpr auto owned_layout=owned_matrix::get_input_data_layout();
    static_assert(static_cast<int>(old_layout)==static_cast<int>(owned_layout));
    old_matrix::tile<16,8,int,old_layout> old_a{},old_b{};
    old_matrix::tile<16,16,int,old_matrix::DATA_LAYOUT_J_MAJOR> old_c{};
    owned_matrix::tile<16,8,int,owned_layout> owned_a{},owned_b{};
    owned_matrix::tile<16,16,int,owned_matrix::DATA_LAYOUT_J_MAJOR> owned_c{};
    old_matrix::mma(old_c,old_a,old_b);
    owned_matrix::mma(owned_c,owned_a,owned_b);
    old_out[threadIdx.x]=old_c.x[0];owned_out[threadIdx.x]=owned_c.x[0];
}
