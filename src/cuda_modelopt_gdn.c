/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::gdn_block stage order,
 * single-rank ModelOpt. Arithmetic stays in the same pinned GPU primitives. */
#include "lie/cuda_modelopt_gdn.h"
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_modelopt_gdn_validate(const lie_cuda_modelopt_gdn_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_GDN_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->weights ||
       a->weights->kind!=LIE_QWEN_LINEAR ||
       a->gdn.mode==LIE_GDN_REPLAY)
        return invalid(e,"Invalid ModelOpt GDN branch request");
    lie_cuda_modelopt_face_sizes in,out;
    lie_cuda_gdn_sizes gz;
    lie_status s=lie_cuda_modelopt_face_validate(&a->input,&in,e);if(s!=LIE_OK)return s;
    s=a->gdn.mode==LIE_GDN_DECODE?
        lie_cuda_gdn_serial_validate(&a->gdn,&gz,e):
        lie_cuda_gdn_serial_prefill_validate(&a->gdn,&gz,e);
    if(s!=LIE_OK)return s;
    if(a->cut.row) {
        if(a->gdn.mode!=LIE_GDN_PREFILL ||
           a->cut.shift.device!=a->shift.launch.device ||
           a->cut.shift.grid_x!=a->shift.launch.grid_x ||
           a->cut.shift.grid_y!=a->shift.launch.grid_y ||
           a->cut.shift.grid_z!=a->shift.launch.grid_z ||
           a->cut.shift.threads!=a->shift.launch.threads)
            return invalid(e,"ModelOpt prompt Cut does not match its State shift launch");
        s=lie_cuda_gdn_serial_prefill_cut_validate(&a->gdn,&a->cut,e);
        if(s!=LIE_OK)return s;
    } else if(a->cut.abi_version || a->cut.struct_bytes ||
              a->cut.recurrent.data || a->cut.convolution.data)
        return invalid(e,"ModelOpt prompt Cut fields must be absent without a row");
    if(a->gdn.mode==LIE_GDN_PREFILL) {
        lie_cuda_window_shift_sizes wz;
        if(!a->cur || !a->cur_count || a->cur_index>=a->cur_count ||
           a->cur_expected>1 || a->cur[a->cur_index]!=a->cur_expected ||
           a->shift.layers!=1 || a->shift.rows!=a->gdn.rows ||
           a->shift.keep!=a->gdn.rows || a->shift.taps!=3 ||
           a->shift.channels!=gz.channels ||
           a->shift.row_stride!=gz.projection_width ||
           a->shift.stream!=a->gdn.stream ||
           a->shift.old.data!=a->gdn.buffers[LIE_GDN_CONV_IN].data ||
           a->shift.new_rows.data!=a->gdn.buffers[LIE_GDN_PROJECTION].data)
            return invalid(e,"ModelOpt prompt State shift differs from GDN projection");
        s=lie_cuda_window_shift_serial_validate(&a->shift,&wz,e);
        if(s!=LIE_OK)return s;
    } else if(a->cur || a->cur_index || a->cur_count ||
              a->cur_expected || a->shift.abi_version)
        return invalid(e,"ModelOpt decode must defer State commit");
    s=lie_cuda_modelopt_face_validate(&a->output,&out,e);if(s!=LIE_OK)return s;
    if(a->input.face!=&a->weights->input ||
       a->output.face!=&a->weights->output ||
       a->input.m!=a->gdn.rows || a->output.m!=a->gdn.rows ||
       a->input.face->rows!=gz.projection_width ||
       a->output.face->columns!=(uint64_t)a->gdn.nv*128 ||
       a->input.output.data!=a->gdn.buffers[LIE_GDN_PROJECTION].data ||
       a->output.x.data!=a->gdn.buffers[LIE_GDN_OUTPUT].data ||
       a->input.stream!=a->gdn.stream || a->output.stream!=a->gdn.stream ||
       a->input.prefill!=(a->gdn.mode==LIE_GDN_PREFILL) ||
       a->output.prefill!=(a->gdn.mode==LIE_GDN_PREFILL) ||
       a->gdn.buffers[LIE_GDN_CONV_WEIGHT].data!=a->weights->parameter[0].data ||
       a->gdn.buffers[LIE_GDN_A_LOG].data!=a->weights->parameter[1].data ||
       a->gdn.buffers[LIE_GDN_DT_BIAS].data!=a->weights->parameter[2].data ||
       a->gdn.buffers[LIE_GDN_NORM].data!=a->weights->parameter[3].data ||
       a->weights->parameter_count[0]!=(uint64_t)gz.channels*4 ||
       a->weights->parameter_count[1]!=a->gdn.nv ||
       a->weights->parameter_count[2]!=a->gdn.nv ||
       a->weights->parameter_count[3]!=128)
        return invalid(e,"ModelOpt GDN faces, parameters or stream differ from bound weights");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_gdn_enqueue(const lie_cuda_modelopt_gdn_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_gdn_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_face_enqueue(&a->input,e);if(s!=LIE_OK)return s;
    s=a->gdn.mode==LIE_GDN_DECODE?
        lie_cuda_gdn_serial_enqueue(&a->gdn,e):
        a->cut.row?lie_cuda_gdn_serial_prefill_cut_enqueue(&a->gdn,&a->cut,e):
        lie_cuda_gdn_serial_prefill_enqueue(&a->gdn,e);
    if(s!=LIE_OK)return s;
    if(a->gdn.mode==LIE_GDN_PREFILL) {
        s=lie_cuda_window_shift_serial_enqueue(&a->shift,e);
        if(s!=LIE_OK)return s;
        if(!a->cut.row)a->cur[a->cur_index]^=1u;
    }
    return lie_cuda_modelopt_face_enqueue(&a->output,e);
}
