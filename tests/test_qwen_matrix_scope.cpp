// SPDX-License-Identifier: MIT
// Borrowed host scope only. No model or GPU.
#include "gufo_matrix_observer.hpp"
#include <cassert>
#include <stdexcept>
#include <thread>
int main(){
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
