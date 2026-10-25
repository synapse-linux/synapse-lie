/* SPDX-License-Identifier: MIT */
#ifndef LIE_AGENT_NATIVE_BACKEND_H
#define LIE_AGENT_NATIVE_BACKEND_H
#include "agent.h"
#include "lie/agent/backend.h"
#include "lie/core.h"

/* Borrow the existing LIE owner. No model creation, provider call, scheduler or
 * thread is added here. The host must keep core alive through adapter close,
 * then stop/retire/destroy core separately. Job retirement never claims model
 * retirement. This constructor is also usable with explicitly labelled tests. */
int la_native_backend(lie_agent_backend_ops *, lie_core *, const char *model_id,
                       la_error *);
#endif
