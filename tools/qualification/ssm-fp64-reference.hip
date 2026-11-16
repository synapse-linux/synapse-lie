/* SPDX-License-Identifier: MIT */
/* Independent, deliberately simple numerical oracle. No WMMA, source-format
 * decoder, split, LDS tile, or production reduction is reused. Compiled device
 * only for gfx1151, with FP contraction disabled and no fast math. Host code
 * never evaluates original-weight matrix/convolution/activation operations. */
extern "C" __attribute__((global)) void lie_qual_ssm_dot_fp64(
    const double *w, const double *x, double *out, unsigned m, unsigned k) {
    unsigned i=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
    if (i>=4*m) return;
    unsigned row=i%m, token=i/m;
    double total=0;
    for (unsigned j=0; j<k; ++j) total+=w[(unsigned long)row*k+j]*x[token*k+j];
    out[i]=total;
}
extern "C" __attribute__((global)) void lie_qual_ssm_conv_fp64(
    const double *raw, const double *coeff, double *out, unsigned m, unsigned c) {
    unsigned i=__builtin_amdgcn_workgroup_id_x()*256+__builtin_amdgcn_workitem_id_x();
    if (i>=c) return;
    double total=0;
    for (unsigned j=0; j<4; ++j) total+=raw[j*m+i]*coeff[j*c+i];
    out[i]=total;
}
