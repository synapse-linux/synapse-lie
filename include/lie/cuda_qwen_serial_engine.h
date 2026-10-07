/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_ENGINE_H
#define LIE_CUDA_QWEN_SERIAL_ENGINE_H
#include "lie/cuda_qwen_serial_request.h"
#include "lie/cuda_qwen_serial_prompt_warm.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_serial_engine lie_cuda_qwen_serial_engine;
typedef enum {LIE_QENGINE_GRAPHS,LIE_QENGINE_WARM_BEGIN,LIE_QENGINE_WARM,LIE_QENGINE_WARM_CLOSE,LIE_QENGINE_REQUEST,LIE_QENGINE_READY,LIE_QENGINE_FAILED} lie_cuda_qwen_serial_engine_phase;
typedef struct {
    uint32_t abi_version,struct_bytes,graphs;
    lie_cuda_qwen_serial_options serial;
    lie_cuda_qwen_serial_request_options request;
} lie_cuda_qwen_serial_engine_options;
typedef struct {
    lie_cuda_qwen_serial_engine_phase phase;
    uint32_t model,warm,request,closing,poll_required,io_pending,completion_pending;
    uint64_t own_metadata_bytes,family_device_bytes,family_pinned_bytes,total_metadata_bytes;
    lie_cuda_qwen_serial_request_status reply;
} lie_cuda_qwen_serial_engine_status;
/* Shared C17 startup + request facade for the original world1 MLX text engine.
 * Borrowed original resident weights/memory/I/O/pipeline/completion outlive
 * checked close; the model retains their exact pins. Creates complete serial
 * State, optional original graphs, synthetic warm/reset, four-prefix cache
 * and actual request controller in order. It owns no HTTP/client policy.
 * Wrapper/marker metadata is admitted OUTSIDE the model family, subtracting
 * its exact size from the family's metadata ceiling before State construction.
 * Partial startup keeps a closable facade and every concrete owner. No new
 * queue/thread/event or CPU model forward. Source WIP, uncompiled/unrun. */
lie_status lie_cuda_qwen_serial_engine_create(lie_cuda_qwen_weights *,lie_cuda_memory *,lie_io *,lie_qwen_ple_pipeline *,lie_cuda_completion *,const lie_cuda_qwen_serial_engine_options *,const lie_cuda_qwen_serial_cache_markers *,lie_cuda_qwen_serial_engine **,lie_error *);
/* Bounded startup/actual request transition; original device-sync boundaries
 * remain explicit blocking original boundaries, not extra inference workers. */
lie_status lie_cuda_qwen_serial_engine_step(lie_cuda_qwen_serial_engine *,lie_error *);
lie_status lie_cuda_qwen_serial_engine_begin(lie_cuda_qwen_serial_engine *,const lie_cuda_qwen_serial_request_input *,lie_error *);
lie_status lie_cuda_qwen_serial_engine_result_get(lie_cuda_qwen_serial_engine *,lie_cuda_qwen_serial_request_result *,lie_error *);
lie_status lie_cuda_qwen_serial_engine_release(lie_cuda_qwen_serial_engine *,lie_error *);
lie_status lie_cuda_qwen_serial_engine_snapshot(lie_cuda_qwen_serial_engine *,lie_cuda_qwen_serial_engine_status *,lie_error *);
int lie_cuda_qwen_serial_engine_fd(const lie_cuda_qwen_serial_engine *,uint32_t io,uint32_t kind);
lie_status lie_cuda_qwen_serial_engine_abort(lie_cuda_qwen_serial_engine *,lie_error *);
lie_status lie_cuda_qwen_serial_engine_close(lie_cuda_qwen_serial_engine **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
