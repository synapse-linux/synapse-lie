// SPDX-License-Identifier: MIT
// Borrowed host scope only. No model or GPU.
#include "gufo_matrix_observer.hpp"
#include <cassert>
#include <stdexcept>
#include <thread>
struct TensorView {
    void *data;
    uint32_t rows,cols;
    uint16_t lie_matrix_plan[2];
    struct {void *mirror;} lie_planar_vocabulary;
};
static void row_view_identity() {
    lie_qwen_matrix_observer observer{};
    lie_qwen_matrix_observer_init(&observer,4096);
    uint16_t indices[2];lie_error error{};
    assert(lie_qwen_matrix_observer_bind(&observer,"attn.qkv.stack",8,8,
        2560,13312,indices,&error)==LIE_OK);
    TensorView parent{reinterpret_cast<void *>(0x100000000),13312,2560,
        {indices[0],indices[1]},{reinterpret_cast<void *>(0x200000000)}};
    const auto initial=observer;
    lie_gufo::MatrixObservationScope scope(&observer);
    lie_gufo::MatrixPrefillScope prefill;
    // Reproduce the copied-descriptor failure without a GPU or model payload.
    auto stale=parent;stale.rows=1024;
    lie_gufo::observe_dense(stale.lie_matrix_plan,8,stale.cols,stale.rows,9,
        true,4096,LIE_QWEN_DENSE_Q8_I8);
    assert(observer.failed);
    lie_kernel_plan_info snapshot{};lie_kernel_plan_info_init(&snapshot);
    assert(lie_qwen_matrix_observer_snapshot(&observer,&snapshot,&error)==LIE_BACKEND_FAILED);
    observer=initial;
    auto view=lie_gufo::unbound_matrix_view(parent);
    assert(view.data==parent.data&&view.rows==parent.rows&&view.cols==parent.cols);
    assert(view.lie_matrix_plan[0]==UINT16_MAX&&view.lie_matrix_plan[1]==UINT16_MAX);
    assert(!view.lie_planar_vocabulary.mirror&&parent.lie_planar_vocabulary.mirror);
    assert(parent.lie_matrix_plan[0]==indices[0]&&parent.lie_matrix_plan[1]==indices[1]);
    view.rows=1024;
    lie_gufo::observe_dense(view.lie_matrix_plan,8,view.cols,view.rows,9,
        true,4096,LIE_QWEN_DENSE_Q8_I8);
    assert(!observer.failed&&observer.plan.entries[indices[0]].dispatch_count==0);
    assert(lie_qwen_matrix_observer_snapshot(&observer,&snapshot,&error)==LIE_OK);
    // The full parent still has strict identity checking and real accounting.
    lie_gufo::observe_dense(parent.lie_matrix_plan,8,parent.cols,parent.rows,9,
        true,4096,LIE_QWEN_DENSE_Q8_F16);
    assert(!observer.failed&&observer.plan.entries[indices[0]].dispatch_count==1);
    lie_gufo::observe_dense(parent.lie_matrix_plan,8,parent.cols,1024,9,
        true,4096,LIE_QWEN_DENSE_Q8_I8);
    assert(observer.failed);
}
int main(){
    row_view_identity();
    lie_qwen_matrix_observer first{},second{};
    assert(!lie_gufo::matrix_observer&&lie_gufo::matrix_phase==1);
    {
        lie_gufo::MatrixObservationScope outer(&first);
        lie_gufo::MatrixPrefillScope prefill;
        assert(lie_gufo::matrix_observer==&first&&lie_gufo::matrix_phase==0);
        try {
            lie_gufo::MatrixObservationScope nested(&second);
            assert(lie_gufo::matrix_observer==&second&&lie_gufo::matrix_phase==1);
            throw std::runtime_error("synthetic unwind");
        } catch(const std::runtime_error&){}
        assert(lie_gufo::matrix_observer==&first&&lie_gufo::matrix_phase==0);
        std::thread peer([&]{
            assert(!lie_gufo::matrix_observer&&lie_gufo::matrix_phase==1);
            lie_gufo::MatrixObservationScope scope(&second);
            assert(lie_gufo::matrix_observer==&second&&lie_gufo::matrix_phase==1);
        });peer.join();
        assert(lie_gufo::matrix_observer==&first&&lie_gufo::matrix_phase==0);
    }
    assert(!lie_gufo::matrix_observer&&lie_gufo::matrix_phase==1);
}
