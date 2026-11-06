// SPDX-License-Identifier: MIT
// Transitional borrowed observation scope. C17 owns binding, policy and counters.
#ifndef LIE_GUFO_MATRIX_OBSERVER_HPP
#define LIE_GUFO_MATRIX_OBSERVER_HPP
#include "lie/qwen_matrix.h"
namespace lie_gufo {
inline thread_local lie_qwen_matrix_observer *matrix_observer=nullptr;
inline thread_local unsigned matrix_phase=1;
/* A row slice is not its parent's admitted immutable matrix. Preserve the
 * borrowed numerical view, but do not copy parent catalog or mirror identity.
 * Such transient views use the existing explicit out-of-catalog sentinel. */
template<class Tensor>
[[nodiscard]] inline Tensor unbound_matrix_view(Tensor view) noexcept {
    view.lie_matrix_plan[0]=view.lie_matrix_plan[1]=UINT16_MAX;
    view.lie_planar_vocabulary={};
    return view;
}
class MatrixObservationScope {
    lie_qwen_matrix_observer *previous_;
    unsigned phase_;
public:
    explicit MatrixObservationScope(lie_qwen_matrix_observer *o) noexcept:
        previous_(matrix_observer),phase_(matrix_phase){matrix_observer=o;matrix_phase=1;}
    ~MatrixObservationScope(){matrix_observer=previous_;matrix_phase=phase_;}
    MatrixObservationScope(const MatrixObservationScope&)=delete;
    MatrixObservationScope& operator=(const MatrixObservationScope&)=delete;
};
class MatrixPrefillScope {
    unsigned previous_;
public:
    MatrixPrefillScope() noexcept:previous_(matrix_phase){matrix_phase=0;}
    ~MatrixPrefillScope(){matrix_phase=previous_;}
    MatrixPrefillScope(const MatrixPrefillScope&)=delete;
    MatrixPrefillScope& operator=(const MatrixPrefillScope&)=delete;
};
inline void observe_dense(const uint16_t indices[2],uint32_t type,uint32_t k,
    uint32_t m,uint32_t rows,bool numerical_prefill,uint64_t half,
    lie_qwen_dense_route route) noexcept {
    if(!matrix_observer)return;
    const uint16_t index=indices[matrix_phase];
    if(index==UINT16_MAX)return; // Explicitly outside the bound Dense catalog.
    const lie_qwen_dense_request request{type,k,m,rows,numerical_prefill,half};
    lie_qwen_matrix_observer_record(matrix_observer,index,&request,route);
}
}
#endif
