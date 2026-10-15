// SPDX-License-Identifier: MIT
// Transitional borrowed-type binding. C17 owns row plans, tickets and storage.
#ifndef LIE_GUFO_PREPARATION_HPP
#define LIE_GUFO_PREPARATION_HPP
#if defined(LIE_GUFO_STATE_ACCESS) && LIE_C17_ROW_READER

static lie_status preparation_sequence(lie_sequence *s, lie_error *e) noexcept {
    if (!s->runtime->preparation || s->preparation.sequence) return LIE_OK;
    return lie_qwen_preparation_sequence_open(s->runtime->preparation, &s->preparation, e);
}

static void unbind_preparation(Runtime &r, uint64_t ticket) noexcept {
    if (ticket && lie_qwen_preparation_bound_ticket(r.preparation, 0) == ticket) {
        qfn::LieStateAccess::RowTable(*r.model)->UnbindPrepared();
        (void)lie_qwen_preparation_clear_bound(r.preparation, ticket);
    }
}

static lie_status invalidate_preparation(lie_sequence *s, bool restore, lie_error *e) noexcept {
    Runtime &r = *s->runtime;
    if (!r.preparation || !s->preparation.sequence) return LIE_OK;
    unbind_preparation(r, lie_qwen_preparation_bound_ticket(r.preparation, s->preparation.sequence));
    return lie_qwen_preparation_invalidate(r.preparation, &s->preparation, restore, e);
}

static lie_status close_preparation(lie_sequence *s, lie_error *e) noexcept {
    Runtime &r = *s->runtime;
    if (!r.preparation || !s->preparation.sequence) return LIE_OK;
    unbind_preparation(r, lie_qwen_preparation_bound_ticket(r.preparation, s->preparation.sequence));
    return lie_qwen_preparation_sequence_close(r.preparation, &s->preparation, e);
}

static lie_status match_preparation(lie_sequence *s, const int32_t *prefix,
                                    size_t count, lie_error *e) noexcept {
    if (!s->runtime->preparation || !s->preparation.sequence) return LIE_OK;
    const auto history = qfn::LieStateAccess::RowHistory(*s->session);
    const size_t begin = s->session->Position();
    if (count < begin) return error(e, LIE_INVALID, "prepared prefix precedes frontier");
    return lie_qwen_preparation_match(s->runtime->preparation, &s->preparation,
        static_cast<uint32_t>(begin), history.data(), history.size(),
        prefix + begin, count - begin, e);
}

static lie_status confirm_preparation(lie_sequence *s, lie_error *e) noexcept {
    if (!s->runtime->preparation || !s->preparation.sequence) return LIE_OK;
    const auto history = qfn::LieStateAccess::RowHistory(*s->session);
    return lie_qwen_preparation_confirm(s->runtime->preparation, &s->preparation,
        static_cast<uint32_t>(s->session->Position()), history.data(), history.size(), e);
}

static lie_status submit_preparation(lie_sequence *s, const int32_t *prefix,
                                     size_t count, uint64_t *ticket, lie_error *e) noexcept {
    if (!s || !prefix || !ticket || !s->runtime->preparation)
        return error(e, LIE_INVALID, "invalid prepared prefill");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    const auto prior = s->session->Tokens();
    const auto view = frontier(s);
    rc = lie_sequence_check_prefill(&view, prior.data(), prior.size(), prefix, count,
        s->prefill_chunk ? s->prefill_chunk : s->runtime->chunk, e);
    if (rc != LIE_OK) return rc;
    if (count == prior.size()) return error(e, LIE_INVALID, "empty prepared prefill chunk");
    rc = preparation_sequence(s, e); if (rc != LIE_OK) return rc;
    const auto history = qfn::LieStateAccess::RowHistory(*s->session);
    return lie_qwen_preparation_submit(s->runtime->preparation, &s->preparation,
        static_cast<uint32_t>(prior.size()), history.data(), history.size(),
        prefix + prior.size(), count - prior.size(), ticket, e);
}

static lie_status ready_preparation(lie_model *m, uint64_t ticket, bool *ready,
                                    lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation model");
    auto rc = owner(m->runtime, e); if (rc != LIE_OK) return rc;
    return lie_qwen_preparation_ready(m->runtime->preparation, ticket, ready, e);
}

static lie_status lookahead_preparation(lie_sequence *s, uint64_t parent,
                                        const int32_t *prefix, size_t count,
                                        lie_error *e) noexcept {
    if (!s || !prefix || !s->runtime->preparation || !s->preparation.sequence)
        return error(e, LIE_INVALID, "invalid preparation lookahead");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled before lookahead");
    return lie_qwen_preparation_lookahead(s->runtime->preparation, &s->preparation,
                                          parent, prefix, count, e);
}

static lie_status bind_preparation(lie_sequence *s, uint64_t ticket, lie_error *e) noexcept {
    if (!s || !s->runtime->preparation || !s->preparation.sequence)
        return error(e, LIE_INVALID, "invalid preparation sequence");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled before preparation binding");
    const auto history = qfn::LieStateAccess::RowHistory(*s->session);
    lie_row_stage_key key{}; lie_row_ticket row{};
    rc = lie_qwen_preparation_select(s->runtime->preparation, &s->preparation,
        static_cast<uint32_t>(s->session->Position()), history.data(), history.size(),
        ticket, &key, &row, e);
    if (rc != LIE_OK) return rc;
    auto *table = qfn::LieStateAccess::RowTable(*s->runtime->model);
    if (!table || table->BindPrepared(row, key) != LIE_ROW_OK)
        return error(e, LIE_BACKEND_FAILED, "prepared row binding refused");
    rc = lie_qwen_preparation_mark_bound(s->runtime->preparation, &s->preparation, ticket, e);
    if (rc != LIE_OK) {
        table->UnbindPrepared();
        return error(e, LIE_BACKEND_FAILED, "prepared binding identity lost");
    }
    return LIE_OK;
}

static lie_status release_preparation(lie_model *m, uint64_t ticket, lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation release model");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    unbind_preparation(*m->runtime, ticket);
    return lie_qwen_preparation_release(m->runtime->preparation, ticket, e);
}

static lie_status progress_preparation(lie_model *m, uint32_t *out, lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation progress model");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    return lie_qwen_preparation_progress(m->runtime->preparation, out, e);
}

static lie_status snapshot_preparation(lie_model *m, lie_preparation_info *out,
                                       lie_error *e) noexcept {
    if (!m || !out || out->abi_version != LIE_PREPARATION_INFO_ABI ||
        out->struct_bytes != sizeof(*out) || !m->runtime->preparation)
        return error(e, LIE_INVALID, "invalid preparation snapshot");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    lie_qwen_preparation_info state{};
    rc = lie_qwen_preparation_describe(m->runtime->preparation, &state);
    if (rc != LIE_OK) return error(e, rc, "preparation counters unavailable");
    lie_preparation_info info; lie_preparation_info_init(&info);
    info.available = true;
#define COPY(name) info.name = state.name
    COPY(timing_valid); COPY(tickets); COPY(io_outstanding); COPY(owned_bytes);
    COPY(peak_owned_bytes); COPY(staged_bytes); COPY(peak_staged_bytes);
    COPY(reader_owned_bytes); COPY(reader_output_bytes); COPY(submitted);
    COPY(bound); COPY(consumed); COPY(discarded); COPY(io_failures);
    COPY(prepared_bytes); COPY(consumed_bytes); COPY(discarded_bytes);
    COPY(observed_wait_ns); COPY(reader_active_ns); COPY(owner_resume_ns);
    COPY(timed_reads); COPY(read_calls); COPY(read_bytes); COPY(cache_hits);
#undef COPY
    *out = info;
    return LIE_OK;
}

#else
static lie_status invalidate_preparation(lie_sequence *, bool, lie_error *) noexcept { return LIE_OK; }
static lie_status close_preparation(lie_sequence *, lie_error *) noexcept { return LIE_OK; }
static lie_status match_preparation(lie_sequence *, const int32_t *, size_t, lie_error *) noexcept { return LIE_OK; }
static lie_status confirm_preparation(lie_sequence *, lie_error *) noexcept { return LIE_OK; }
#endif
#endif
