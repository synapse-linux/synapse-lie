// SPDX-License-Identifier: MIT
// Read installed LLVM ABI constants only; no GPU or model execution.
#include <llvm/Config/llvm-config.h>
#include <llvm/Support/AMDHSAKernelDescriptor.h>
#include <cstddef>
#include <cstdint>
#include <iostream>
int main() {
  using namespace llvm::amdhsa;
  std::cout << "{\"LLVM\":\"" << LLVM_VERSION_STRING << "\",\"descriptor_bytes\":"
    << sizeof(kernel_descriptor_t)
    << ",\"rsrc1_offset\":" << offsetof(kernel_descriptor_t, compute_pgm_rsrc1)
    << ",\"rsrc2_offset\":" << offsetof(kernel_descriptor_t, compute_pgm_rsrc2)
    << ",\"rsrc3_offset\":" << offsetof(kernel_descriptor_t, compute_pgm_rsrc3)
    << ",\"group_offset\":" << offsetof(kernel_descriptor_t, group_segment_fixed_size)
    << ",\"private_offset\":" << offsetof(kernel_descriptor_t, private_segment_fixed_size)
    << ",\"kernarg_offset\":" << offsetof(kernel_descriptor_t, kernarg_size)
    << ",\"entry_offset\":" << offsetof(kernel_descriptor_t, kernel_code_entry_byte_offset)
    << ",\"properties_offset\":" << offsetof(kernel_descriptor_t, kernel_code_properties)
    << ",\"wave32_mask\":" << KERNEL_CODE_PROPERTY_ENABLE_WAVEFRONT_SIZE32
    << ",\"vgpr_mask\":" << COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT
    << ",\"vgpr_shift\":" << COMPUTE_PGM_RSRC1_GRANULATED_WORKITEM_VGPR_COUNT_SHIFT
    << ",\"sgpr_mask\":" << COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT
    << ",\"sgpr_shift\":" << COMPUTE_PGM_RSRC1_GRANULATED_WAVEFRONT_SGPR_COUNT_SHIFT
    << "}\n";
}
