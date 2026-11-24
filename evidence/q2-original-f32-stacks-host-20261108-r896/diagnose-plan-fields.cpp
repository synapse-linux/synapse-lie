// SPDX-License-Identifier: MIT
// CPU ABI diagnostic only: actual retained C17 planners, no GPU arithmetic.
#include "lie/qwen_moe_vector.h"
#include <cstddef>
#include <cstdio>
#include <cstring>

static bool fields_equal(const lie_qwen_moe_vector_plan& a,
                         const lie_qwen_moe_vector_plan& b) {
  if (a.count != b.count || a.row_group != b.row_group ||
      a.row_stride != b.row_stride || a.output_stride != b.output_stride ||
      a.expert_stride != b.expert_stride || a.group_bytes != b.group_bytes ||
      a.wave64 != b.wave64) return false;
  for (unsigned i=0;i<3;++i) {
    const auto& x=a.steps[i]; const auto& y=b.steps[i];
    if (x.operation!=y.operation || x.block_x!=y.block_x || x.block_y!=y.block_y ||
        x.grid.x!=y.grid.x || x.grid.y!=y.grid.y || x.grid.z!=y.grid.z ||
        x.grid.threads!=y.grid.threads) return false;
  }
  return true;
}
int main() {
  std::size_t compared=0,byte_different=0,padding_differences=0;
  for (unsigned iteration=0;iteration<256;++iteration)
    for (unsigned rows=2;rows<=8;++rows) {
      lie_qwen_moe_vector_shape shape{16,2560,640,rows,10,80,true,false};
      lie_qwen_moe_vector_plan parent{},candidate{};
      // Different destination padding has no contractual numerical meaning.
      std::memset(&parent,0xa5,sizeof(parent));
      std::memset(&candidate,0x5a,sizeof(candidate));
      if (!lie_qwen_moe_vector_plan_make(&shape,&parent) ||
          !lie_qwen_moe_iq2_fragment_plan_make(&shape,&candidate)) return 2;
      if (candidate.steps[1].operation!=LIE_QWEN_MOE_IQ2_FRAGMENT) return 3;
      candidate.steps[1].operation=parent.steps[1].operation;
      if (!fields_equal(parent,candidate)) return 4;
      ++compared;
      if (std::memcmp(&parent,&candidate,sizeof(parent))) {
        ++byte_different;
        const auto* a=reinterpret_cast<const unsigned char*>(&parent);
        const auto* b=reinterpret_cast<const unsigned char*>(&candidate);
        for (std::size_t i=0;i<sizeof(parent);++i) if(a[i]!=b[i]) {
          if(i<offsetof(lie_qwen_moe_vector_plan,wave64)+sizeof(parent.wave64)) return 5;
          ++padding_differences;
        }
      }
    }
  std::printf("{\"actual_plan_pairs\":%zu,\"all_named_fields_equal\":true,"
              "\"byte_different_pairs\":%zu,\"only_trailing_padding_differed\":true,"
              "\"padding_difference_bytes\":%zu,\"struct_bytes\":%zu,"
              "\"last_named_field_end\":%zu,\"GPU_used\":false}\n",
              compared,byte_different,padding_differences,sizeof(lie_qwen_moe_vector_plan),
              offsetof(lie_qwen_moe_vector_plan,wave64)+sizeof(bool));
  return 0;
}
