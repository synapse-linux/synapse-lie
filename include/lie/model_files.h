/* SPDX-License-Identifier: MIT */
#ifndef LIE_MODEL_FILES_H
#define LIE_MODEL_FILES_H
#include "lie/status.h"
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct lie_model_files lie_model_files;
/* Witnesses are recorded before model load. Pins are duplicated from the
 * admitted readers after load, in target/predictor/projector shard order. */
lie_status lie_model_files_open(lie_model_files **out, lie_error *error);
lie_status lie_model_files_witness(lie_model_files *files, int descriptor,
                                   lie_error *error);
lie_status lie_model_files_pin(lie_model_files *files, int descriptor,
                               lie_error *error);
lie_status lie_model_files_seal(lie_model_files *files, lie_error *error);
lie_status lie_model_files_validate(const lie_model_files *files,
                                    lie_error *error);
size_t lie_model_files_count(const lie_model_files *files);
int lie_model_files_descriptor(const lie_model_files *files, size_t index);
lie_status lie_model_files_close(lie_model_files **files, lie_error *error);

#ifdef __cplusplus
}
#endif
#endif
