/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_REGISTER_EPILOGUE_H
#define LIE_QUALIFICATION_HC_REGISTER_EPILOGUE_H
#include "hc-deferred-surface-probe.h"
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_register_epilogue(const lie_qwen_hmp_binding *, bool candidate,
                                    void *stream);
void *lie_qualify_hc_register_epilogue_function(bool candidate);
#ifdef __cplusplus
}
#endif
#endif
