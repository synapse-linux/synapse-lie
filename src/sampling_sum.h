/* SPDX-License-Identifier: BSD-3-Clause */
/* Derived from NumPy v2.4.3 numpy/_core/src/umath/loops_utils.h.src,
 * DOUBLE_pairwise_sum. Copyright (c) 2005-2025, NumPy Developers.
 * Full notice: third_party/NumPy-LICENSE. No NumPy runtime dependency. */
static double sampling_sum(const double *a,size_t n) {
    if(n<8) { double sum=-0.0;for(size_t i=0;i<n;++i)sum+=a[i];return sum; }
    if(n>128) { size_t mid=(n/2)&~(size_t)7;return sampling_sum(a,mid)+sampling_sum(a+mid,n-mid); }
    double lane[8];for(unsigned j=0;j<8;++j)lane[j]=a[j];
    size_t i=8;for(;i<n-(n%8);i+=8)for(unsigned j=0;j<8;++j)lane[j]+=a[i+j];
    double sum=((lane[0]+lane[1])+(lane[2]+lane[3]))+((lane[4]+lane[5])+(lane[6]+lane[7]));
    for(;i<n;++i)sum+=a[i];
    return sum;
}
