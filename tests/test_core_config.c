/* SPDX-License-Identifier: MIT */
#include "lie/core.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    lie_core_options core;
    lie_core_options_init(&core);
    assert(core.live_session_cache);
    assert(core.prefix_cache_bytes == LIE_CACHE_RAM_AUTO);
    lie_prefill_options prefill;
    lie_prefill_options_init(&prefill);
    assert(lie_core_options_check(&core, &prefill, true) ==
           LIE_CORE_OPTIONS_OK);
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_MODEL);
    core.ssd.directory = "/tmp/lie-test-unused";
    core.ssd.quota_bytes = 4096;
    core.ssd.staging_bytes = 32768;
    assert(lie_core_options_check(&core, &prefill, true) ==
           LIE_CORE_OPTIONS_STORAGE);
    core.model_path = ":fixture:";
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_OK);
    core.ssd.staging_bytes = 32767;
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_STORAGE);
    core.ssd.directory = NULL;
    core.ssd.quota_bytes = core.ssd.staging_bytes = 0;
    core.model_path = NULL;
    core.vision_model_path = ":fixture:";
    assert(lie_core_options_check(&core, &prefill, true) ==
           LIE_CORE_OPTIONS_VISION);
    core.vision_model_path = NULL;
    core.mtp_model_path = ":fixture:";
    assert(lie_core_options_check(&core, &prefill, true) ==
           LIE_CORE_OPTIONS_MTP);
    core.mtp_model_path = NULL;
    core.model_path = ":fixture:";
    core.mtp_draft_tokens = 1;
#if LIE_MTP
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_OK);
#else
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_MTP);
#endif
    core.mtp_draft_tokens = LIE_MTP_MAX_DRAFT + 1;
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_MTP);
    core.mtp_draft_tokens = 0;
    core.vision_model_path = "";
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_VISION);
    core.vision_model_path = NULL;
    prefill.capacity_tokens = core.chunk - 1;
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_LIMITS);
    lie_prefill_options_init(&prefill);
    ++prefill.abi_version;
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_LIMITS);
    lie_prefill_options_init(&prefill);
    core.max_active = LIE_DECODE_MAX_ROWS + 1;
    assert(lie_core_options_check(&core, &prefill, false) ==
           LIE_CORE_OPTIONS_LIMITS);
    puts("PASS: shared core startup options gate (host only)");
}
