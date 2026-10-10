/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c index_select SmallIndex kernel/offset arithmetic.
 * BSD3 notices: third_party/pytorch-9186a08b2c-{candidates,logprobs}/LICENSE.
 * Uniform execution guard only; no ATen runtime or HOST numerical forwarding.
 * Included after original private BF16 dtype and assertion facades. */
#ifndef LIE_CUDA_LOGPROB_ROWS_PINNED_CUH
#define LIE_CUDA_LOGPROB_ROWS_PINNED_CUH
#ifndef CUDA_KERNEL_ASSERT
#define LIE_LOGPROB_ROWS_LOCAL_ASSERT
#define CUDA_KERNEL_ASSERT(cond) \
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \
  }
#endif
namespace lie_logprob_rows_pinned {
namespace cuda {namespace detail {
template<class T,class I>struct TensorInfo {T *data;I sizes[25],strides[25];int dims;};
template <typename T, typename IndexType, int Dims>
struct IndexToOffset {
  static __host__ __device__ IndexType get(
    IndexType linearId,
    const TensorInfo<T, IndexType>& info) {

    IndexType offset = 0;

    // Uses static dims
    for (int i = Dims - 1; i > 0; --i) {
      IndexType curDimIndex = linearId % info.sizes[i];
      IndexType curDimOffset = curDimIndex * info.strides[i];
      offset += curDimOffset;
      linearId /= info.sizes[i];
    }

    return offset + linearId * info.strides[0];
  }
};
}}
template <typename T, typename IndicesType, typename IndexType, int DstDim, int SrcDim, int IdxDim>
__global__ void indexSelectSmallIndex(const uint32_t *lie_guard, cuda::detail::TensorInfo<T, IndexType> dst,
                                      cuda::detail::TensorInfo<const T, IndexType> src,
                                      cuda::detail::TensorInfo<const IndicesType, IndexType> indices,
                                      int dstSelectDim,
                                      int srcSelectDim,
                                      IndexType innerSize,
                                      int64_t srcSelectDimSize) {
  if (*lie_guard) return;

  // In order to avoid reloading the index that we are copying, load
  // it once to handle all of the points that are being selected, so
  // it can be reused as much as possible. This kernel is chosen when
  // this is a good choice (small number of chosen indices), since
  // re-accessing indices in addition to src elements can be slow.
  for (IndexType dstIndex = 0; dstIndex < indices.sizes[0]; ++dstIndex) {
    IndexType srcIndex =
      indices.data[cuda::detail::IndexToOffset<const IndicesType, IndexType, IdxDim>::get(dstIndex, indices)];
    CUDA_KERNEL_ASSERT(srcIndex < srcSelectDimSize);

    // We stride over the output ignoring the indexed dimension
    // (innerSize), whose offset calculation is handled differently
    for (IndexType linearIndex = blockIdx.x * blockDim.x + threadIdx.x;
         linearIndex < innerSize;
         linearIndex += gridDim.x * blockDim.x) {
      IndexType dstOffset =
        cuda::detail::IndexToOffset<T, IndexType, DstDim>::get(linearIndex, dst);
      dstOffset += dstIndex * dst.strides[dstSelectDim];

      IndexType srcOffset =
        cuda::detail::IndexToOffset<const T, IndexType, SrcDim>::get(linearIndex, src);
      srcOffset += srcIndex * src.strides[srcSelectDim];

      dst.data[dstOffset] = src.data[srcOffset];
    }
  }
}
}
#ifdef LIE_LOGPROB_ROWS_LOCAL_ASSERT
#undef CUDA_KERNEL_ASSERT
#undef LIE_LOGPROB_ROWS_LOCAL_ASSERT
#endif
#endif
