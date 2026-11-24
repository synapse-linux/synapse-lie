/* SPDX-License-Identifier: MIT */
#include "lie/executor.h"
#include "lie/sampling_observer.h"
#include "lie/activation_observer.h"
#include <string.h>
#include <stddef.h>
_Static_assert(LIE_EXECUTOR_ABI == 7, "ABI marker");
_Static_assert(sizeof(lie_model_options) == 20, "versioned profile options layout");
_Static_assert(offsetof(lie_model_options, rope_profile) == 16, "profile alignment");
_Static_assert(sizeof(lie_decode_result) == 16, "fixed result layout");
_Static_assert(offsetof(lie_model_info, weights_bytes) == 24, "info alignment");
_Static_assert(sizeof(lie_error) == 256, "caller-owned error");
/* Layout and unavailable-backend linkage only, never model execution. */
int main(void) {
    uint32_t stop = 0x12345678;
    lie_error error = {{0}};
    if (lie_model_token_is_stop(NULL, 0, &stop, &error) != LIE_UNSUPPORTED)
        return 1;
    if (stop != 0x12345678 || !error.message[0])
        return 2;
    if (lie_model_token_is_stop(NULL, -1, NULL, NULL) != LIE_UNSUPPORTED)
        return 3;
    lie_mtp_outcome observed, before;
    memset(&observed, 0x5a, sizeof(observed)); before = observed;
    if (lie_sequence_decode_mtp_observed(NULL, 1, NULL, &observed, &error) != LIE_UNSUPPORTED ||
        memcmp(&observed, &before, sizeof(observed)))
        return 4;
    lie_activation_geometry geometry, original;
    memset(&geometry, 0xa5, sizeof(geometry));
    geometry.abi_version=LIE_ACTIVATION_OBSERVER_ABI;
    geometry.struct_bytes=sizeof(geometry); original=geometry;
    if (lie_model_activation_geometry(NULL, &geometry, &error) != LIE_UNSUPPORTED ||
        memcmp(&geometry, &original, sizeof(geometry)) || !error.message[0])
        return 5;
    if (lie_sequence_prefill_observed(NULL, NULL, 1, NULL, &error) != LIE_UNSUPPORTED ||
        !error.message[0])
        return 6;
    lie_reasoning_format format, saved;
    memset(&format, 0xa5, sizeof(format));
    format.abi_version = LIE_REASONING_FORMAT_ABI;
    format.struct_bytes = sizeof(format); saved = format;
    if (lie_model_get_reasoning_format(NULL, &format, &error) != LIE_UNSUPPORTED ||
        memcmp(&format, &saved, sizeof(format)) || !error.message[0])
        return 7;
    size_t needed=314;int32_t token=271;
    if(lie_model_token_is_control(NULL,0,&stop,&error)!=LIE_UNSUPPORTED||stop!=0x12345678)
        return 8;
    if(lie_model_tokenize_literal(NULL,"<control>",9,&token,1,&needed,&error)!=LIE_UNSUPPORTED||
       needed!=314||token!=271)return 9;
    return 0;
}
