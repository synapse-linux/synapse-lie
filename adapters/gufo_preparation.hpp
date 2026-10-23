// SPDX-License-Identifier: MIT
// Private borrowed-type binding only. Identity, plans, budgets and retirement
// are owned by the C17 preparation component. Included once by gufo.cpp.
#ifndef LIE_GUFO_PREPARATION_HPP
#define LIE_GUFO_PREPARATION_HPP
#if defined(LIE_GUFO_STATE_ACCESS) && defined(LIE_DS4_RUNTIME_CACHE) && LIE_C17_ROW_READER
static lie_status preparation_status(Runtime &r, lie_status rc) noexcept {
    if (rc == LIE_BACKEND_FAILED) set_root_failed(&r, true);
    return rc;
}
static lie_status preparation_sequence(lie_sequence *s, lie_error *e) noexcept {
    if (!s->runtime->preparation || s->preparation.sequence) return LIE_OK;
    return preparation_status(*s->runtime,
        lie_qwen_preparation_sequence_open(s->runtime->preparation, &s->preparation, e));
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
    return preparation_status(r, lie_qwen_preparation_invalidate(r.preparation, &s->preparation, restore, e));
}
static lie_status close_preparation(lie_sequence *s, lie_error *e) noexcept {
    Runtime &r = *s->runtime;
    if (!r.preparation || !s->preparation.sequence) return LIE_OK;
    unbind_preparation(r, lie_qwen_preparation_bound_ticket(r.preparation, s->preparation.sequence));
    return preparation_status(r, lie_qwen_preparation_sequence_close(r.preparation, &s->preparation, e));
}
static lie_status match_preparation(lie_sequence *s, const int32_t *prefix, size_t n, lie_error *e) noexcept {
    if (!s->runtime->preparation || !s->preparation.sequence) return LIE_OK;
    auto h = qfn::LieStateAccess::RowHistory(*s->session);
    size_t begin = s->session->Position();
    if (n < begin) return error(e, LIE_INVALID, "prepared prefix precedes frontier");
    return preparation_status(*s->runtime, lie_qwen_preparation_match(s->runtime->preparation,
        &s->preparation, static_cast<uint32_t>(begin), h.data(), h.size(), prefix + begin, n - begin, e));
}
static lie_status confirm_preparation(lie_sequence *s, lie_error *e) noexcept {
    if (!s->runtime->preparation || !s->preparation.sequence) return LIE_OK;
    auto h = qfn::LieStateAccess::RowHistory(*s->session);
    return preparation_status(*s->runtime, lie_qwen_preparation_confirm(s->runtime->preparation,
        &s->preparation, s->session->Position(), h.data(), h.size(), e));
}
static lie_status submit_preparation(lie_sequence *s, const int32_t *prefix, size_t n,
                                     uint64_t *out, lie_error *e) noexcept {
    if (!s || !prefix || !out || !s->runtime->preparation) return error(e, LIE_INVALID, "invalid prepared prefill");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    auto prior = s->session->Tokens();
    auto view = frontier(s);
    rc = lie_sequence_check_prefill(&view, prior.data(), prior.size(), prefix, n,
        lie_sequence_control_chunk(&s->control, s->runtime->chunk), e);
    if (rc != LIE_OK) return rc;
    if (n == prior.size()) return error(e, LIE_INVALID, "empty prepared prefill chunk");
    rc = preparation_sequence(s, e); if (rc != LIE_OK) return rc;
    auto h = qfn::LieStateAccess::RowHistory(*s->session);
#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    const lie_qwen_row_retention_scope scope{LIE_QWEN_ROW_PHASE_PREFILL,
        s->runtime->width, s->runtime->model->HasMtp(), s->runtime->vision_admitted};
    return preparation_status(*s->runtime, lie_qwen_preparation_submit_scoped(s->runtime->preparation,
        &s->preparation, static_cast<uint32_t>(prior.size()), h.data(), h.size(), prefix + prior.size(),
        n - prior.size(), &scope, out, e));
#else
    return preparation_status(*s->runtime, lie_qwen_preparation_submit(s->runtime->preparation,
        &s->preparation, static_cast<uint32_t>(prior.size()), h.data(), h.size(), prefix + prior.size(),
        n - prior.size(), out, e));
#endif
}
static lie_status ready_preparation(lie_model *m, uint64_t t, bool *ready, lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation model");
    auto rc = owner(m->runtime, e); if (rc != LIE_OK) return rc;
    return preparation_status(*m->runtime, lie_qwen_preparation_ready(m->runtime->preparation, t, ready, e));
}
static lie_status lookahead_preparation(lie_sequence *s, uint64_t parent,
                                        const int32_t *prefix, size_t n, lie_error *e) noexcept {
    if (!s || !s->runtime->preparation || !s->preparation.sequence || !prefix)
        return error(e, LIE_INVALID, "invalid preparation lookahead");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled before lookahead");
    /* Parent submission already validated the historical prefix. The core
     * keeps it immutable until bind/forward; C checks its exact current chunk
     * and derives the next history. Do not walk the entire context again. */
    return preparation_status(*s->runtime, lie_qwen_preparation_lookahead(
        s->runtime->preparation, &s->preparation, parent, prefix, n, e));
}
static lie_status bind_preparation_impl(lie_sequence *s, uint64_t t,
                                         bool pending, lie_error *e) noexcept {
    if (!s || !s->runtime->preparation || !s->preparation.sequence)
        return error(e, LIE_INVALID, "invalid preparation sequence");
    auto rc = owner(s->runtime, e); if (rc != LIE_OK) return rc;
    if (s->cancelled.load()) return error(e, LIE_CANCELLED, "cancelled before preparation binding");
    auto h = qfn::LieStateAccess::RowHistory(*s->session);
    lie_row_stage_key key{}; lie_row_ticket row{};
    rc = pending ? lie_qwen_preparation_select_async(s->runtime->preparation,
        &s->preparation, s->session->Position(), h.data(), h.size(), t, &key,
        &row, e) : lie_qwen_preparation_select(s->runtime->preparation,
        &s->preparation, s->session->Position(), h.data(), h.size(), t, &key,
        &row, e);
    if (rc != LIE_OK) return preparation_status(*s->runtime, rc);
    auto *table = qfn::LieStateAccess::RowTable(*s->runtime->model);
    if (!table || table->BindPrepared(row, key) != LIE_ROW_OK)
        return error(e, preparation_status(*s->runtime, LIE_BACKEND_FAILED), "prepared row binding refused");
    rc = lie_qwen_preparation_mark_bound(s->runtime->preparation, &s->preparation, t, e);
    if (rc != LIE_OK) {
        table->UnbindPrepared();
        return error(e, preparation_status(*s->runtime, LIE_BACKEND_FAILED), "prepared binding identity lost");
    }
    return LIE_OK;
}
static lie_status bind_preparation(lie_sequence *s, uint64_t t, lie_error *e) noexcept {
    return bind_preparation_impl(s, t, false, e);
}
static lie_status bind_pending_preparation(lie_sequence *s, uint64_t t, lie_error *e) noexcept {
    return bind_preparation_impl(s, t, true, e);
}
static lie_status release_preparation(lie_model *m, uint64_t t, lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation release model");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    unbind_preparation(*m->runtime, t);
    return preparation_status(*m->runtime, lie_qwen_preparation_release(m->runtime->preparation, t, e));
}
static lie_status progress_preparation(lie_model *m, uint32_t *out, lie_error *e) noexcept {
    if (!m || !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation progress model");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    return preparation_status(*m->runtime, lie_qwen_preparation_progress(m->runtime->preparation, out, e));
}
static lie_status snapshot_preparation(lie_model *m, lie_preparation_info *out, lie_error *e) noexcept {
    if (!m || !out || out->abi_version != LIE_PREPARATION_INFO_ABI || out->struct_bytes != sizeof(*out) ||
        !m->runtime->preparation) return error(e, LIE_INVALID, "invalid preparation snapshot");
    auto rc = owner(m->runtime, e, true); if (rc != LIE_OK) return rc;
    lie_qwen_preparation_info state;
    rc = lie_qwen_preparation_describe(m->runtime->preparation, &state);
    if (rc != LIE_OK) return error(e, rc, "preparation counters unavailable");
    lie_preparation_info info; lie_preparation_info_init(&info);
    info.available = true;
#define COPY(name) info.name = state.name
    COPY(timing_valid); COPY(tickets); COPY(io_outstanding); COPY(owned_bytes); COPY(peak_owned_bytes);
    COPY(staged_bytes); COPY(peak_staged_bytes); COPY(reader_owned_bytes); COPY(reader_output_bytes);
    COPY(submitted); COPY(bound); COPY(consumed); COPY(discarded); COPY(io_failures);
    COPY(prepared_bytes); COPY(consumed_bytes); COPY(discarded_bytes); COPY(observed_wait_ns);
    COPY(reader_active_ns); COPY(owner_resume_ns); COPY(timed_reads);
    COPY(read_calls); COPY(read_bytes); COPY(cache_hits);
#undef COPY
    *out = info; return LIE_OK;
}
#else
static lie_status invalidate_preparation(lie_sequence *, bool, lie_error *) noexcept { return LIE_OK; }
static lie_status close_preparation(lie_sequence *, lie_error *) noexcept { return LIE_OK; }
static lie_status match_preparation(lie_sequence *, const int32_t *, size_t, lie_error *) noexcept { return LIE_OK; }
static lie_status confirm_preparation(lie_sequence *, lie_error *) noexcept { return LIE_OK; }
#endif
extern "C" lie_status lie_model_preparation(lie_model *m, lie_preparation_api *out, lie_error *e) {
    if (!m || !out || out->abi_version != LIE_PREPARATION_ABI || out->struct_bytes != sizeof(*out))
        return error(e, LIE_INVALID, "invalid preparation capability destination");
    auto rc = owner(m->runtime, e); if (rc != LIE_OK) return rc;
#if defined(LIE_GUFO_STATE_ACCESS) && defined(LIE_DS4_RUNTIME_CACHE) && LIE_C17_ROW_READER
    Runtime &r = *m->runtime;
    auto table = qfn::LieStateAccess::RowTable(*r.model);
    if (!table) return LIE_UNSUPPORTED;
    if (!r.preparation) {
        const auto &c = r.model->config();
        lie_qwen_preparation_options o; lie_qwen_preparation_options_init(&o);
        o.model = r.state_domain; o.context = r.model->MaxContext();
        o.vocabulary = r.model->VocabSize(); o.max_chunk = std::min(r.chunk, o.context);
        o.reader = table->RowReader(); o.stage = table->RowStage();
        o.ngram.order = c.ple_ngram_size; o.ngram.heads_per_order = c.ple_heads_per_ngram;
        o.ngram.eos_token = c.ple_eos_token;
        std::copy(c.ple_multipliers.begin(), c.ple_multipliers.end(), o.ngram.multipliers);
        std::copy(c.ple_head_vocab.begin(), c.ple_head_vocab.end(), o.ngram.vocab);
        std::copy(c.ple_head_offsets.begin(), c.ple_head_offsets.end(), o.ngram.offsets);
#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        lie_qwen_preparation *created = nullptr;
        rc = lie_qwen_preparation_create(&o, &created, e);
        if (rc != LIE_OK) return rc;
#ifdef LIE_HIP_ARCHITECTURE
        const char *architecture = LIE_HIP_ARCHITECTURE;
#else
        const char *architecture = nullptr;
#endif
        rc = lie_qwen_preparation_retention_configure(created, architecture,
            std::getenv(LIE_QWEN_ROW_RETENTION_ENV), e);
        if (rc != LIE_OK) {
            lie_qwen_preparation_destroy(created);
            return rc;
        }
        r.preparation = created;
#else
        rc = lie_qwen_preparation_create(&o, &r.preparation, e);
        if (rc != LIE_OK) return rc;
#endif
    }
    *out = {LIE_PREPARATION_ABI, sizeof(*out), table->RowReadyFd(), submit_preparation,
        ready_preparation, bind_preparation, release_preparation, progress_preparation,
        snapshot_preparation, lookahead_preparation, bind_pending_preparation};
    return LIE_OK;
#else
    return LIE_UNSUPPORTED;
#endif
}
#endif
