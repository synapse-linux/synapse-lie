/* SPDX-License-Identifier: MIT */
#include "lie/qwen_row_backing.h"

lie_row_status lie_qwen_row_storage_create(const lie_row_reader_options *options,
    const char *architecture, lie_row_reader **reader, lie_qwen_row_storage_info *info) {
    if (!options || !reader || *reader || !info ||
        options->abi_version != LIE_ROW_READER_ABI || options->struct_bytes != sizeof(*options))
        return LIE_ROW_INVALID;
    lie_backing_result backing = {.descriptor = -1};
    lie_qwen_row_storage_info state = {.close_status = LIE_BACKING_OK,
        .reader_status = LIE_ROW_INVALID};
    state.backing_status = lie_qwen_row_backing_open(options, architecture, &backing);
    lie_row_reader_options bound = *options;
    switch (state.backing_status) {
    case LIE_BACKING_OK:
        state.selected = true;
        state.reused = backing.reused;
        state.bytes = backing.bytes;
        state.copy_ns = backing.copy_ns;
        state.verify_ns = backing.verify_ns;
        state.scratch_bytes = backing.scratch_bytes;
        bound.descriptor = backing.descriptor;
        bound.offset = 0;
        break;
    case LIE_BACKING_UNAVAILABLE:
    case LIE_BACKING_BUSY:
    case LIE_BACKING_LIMIT:
    case LIE_BACKING_DEADLINE:
        break; /* Explicitly reported original storage fallback. */
    case LIE_BACKING_STALE:
        state.reader_status = LIE_ROW_STALE;
        *info = state;
        return state.reader_status;
    case LIE_BACKING_INVALID:
    case LIE_BACKING_IO:
    default:
        state.reader_status = state.backing_status == LIE_BACKING_INVALID ? LIE_ROW_INVALID : LIE_ROW_IO;
        *info = state;
        return state.reader_status;
    }
    state.reader_status = lie_row_reader_create(&bound, reader);
    state.close_status = lie_backing_close(&backing);
    *info = state;
    return state.close_status == LIE_BACKING_OK ? state.reader_status : LIE_ROW_IO;
}
