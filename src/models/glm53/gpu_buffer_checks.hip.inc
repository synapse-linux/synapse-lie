/* SPDX-License-Identifier: MIT */
/* Host-side byte-range checks shared by the numerical shim and its no-device
 * guard fixture. No weight decoding, model forward or device operation. */
static size_t row_bytes(uint32_t type,uint32_t n) {
    switch (type) {
    case 0:return static_cast<size_t>(n)*4;
    case 30:return static_cast<size_t>(n)*2;
    case 8:return n%32 ? 0 : static_cast<size_t>(n/32)*34;
    case 10:return n%256 ? 0 : static_cast<size_t>(n/256)*84;
    case 12:return n%256 ? 0 : static_cast<size_t>(n/256)*144;
    case 16:return n%256 ? 0 : static_cast<size_t>(n/256)*66;
    default:return 0;
    }
}
static bool has(lie_glm53_gpu *g,const lie_glm53_gpu_buffer *b,size_t bytes,bool output=false) {
    return b && b->owner==g && bytes && b->bytes>=bytes && (!output || (!b->readonly && !(reinterpret_cast<uintptr_t>(b->data)&3)));
}
static bool overlaps(const lie_glm53_gpu_buffer *a,const lie_glm53_gpu_buffer *b) {
    return a && b && reinterpret_cast<uintptr_t>(a->data)<reinterpret_cast<uintptr_t>(b->data)+b->bytes &&
                     reinterpret_cast<uintptr_t>(b->data)<reinterpret_cast<uintptr_t>(a->data)+a->bytes;
}
