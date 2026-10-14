/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_QWEN_MODEL_FIXTURE_H
#define LIE_TEST_QWEN_MODEL_FIXTURE_H
#include "lie/qwen_model_weights.h"
typedef struct { char directory[64];int fd,shard;size_t payload_bytes;lie_qwen_mlx_config config; } qwen_model_fixture;
void qwen_model_fixture_create(qwen_model_fixture *);
void qwen_model_fixture_create_bf16_ple(qwen_model_fixture *);
void qwen_model_fixture_create_ple_at(qwen_model_fixture *,unsigned);
void qwen_model_fixture_create_mtp(qwen_model_fixture *);
void qwen_model_fixture_close(qwen_model_fixture *);
#endif
