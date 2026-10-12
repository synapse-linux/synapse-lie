# SPDX-License-Identifier: MIT
# Preserve the SHA-pinned benchmark snapshot. Build a private copy with an
# explicit chunk-size control and failure-only partial-progress diagnostics;
# successful request timing and output remain unchanged.
function(lie_glm53_patch_frozen_bench_chunk source_path output_path)
  file(READ "${source_path}" source)
  macro(replace_exact old new)
    string(FIND "${source}" "${old}" found_at)
    if(found_at LESS 0)
      message(FATAL_ERROR "Frozen benchmark chunk patch no longer matches: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" source "${source}")
  endmacro()
  replace_exact(
    "unsigned pp,tg,repetitions,warmups,depths[MAX_POINTS]"
    "unsigned pp,tg,chunk,repetitions,warmups,depths[MAX_POINTS]")
  replace_exact("num(j,\"prefill_chunk\",2048);"
    "num(j,\"prefill_chunk\",c->chunk);")
  replace_exact("lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),context,2048};"
    "lie_model_options o={LIE_EXECUTOR_ABI,sizeof(o),context,c->chunk};")
  replace_exact(
    "static bool prefill(lie_sequence *s,const struct prompt *p,size_t from,size_t end,lie_error *e) {\n    while(from<end){from=end-from>2048?from+2048:end;if(interrupted||lie_sequence_prefill(s,p->ids,from,e)!=LIE_OK)return false;}return true;\n}"
    "static bool prefill(lie_sequence *s,const struct prompt *p,size_t from,size_t end,unsigned chunk,lie_error *e) {\n    while(from<end){from=end-from>chunk?from+chunk:end;if(interrupted||lie_sequence_prefill(s,p->ids,from,e)!=LIE_OK)return false;}return true;\n}")
  replace_exact(".pp=2048,.tg=128,.repetitions=1"
    ".pp=2048,.tg=128,.chunk=LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u,.repetitions=1")
  replace_exact("[--pp 2048] [--tg 128]"
    "[--pp 2048] [--chunk 2048|4096] [--tg 128]")
  replace_exact("else if(!strcmp(key,\"--pp\")){if(!integer(value,8192,&c.pp)||!c.pp)goto usage;}"
    "else if(!strcmp(key,\"--pp\")){if(!integer(value,8192,&c.pp)||!c.pp)goto usage;}\n        else if(!strcmp(key,\"--chunk\")){if(!integer(value,LIE_GLM53_PREFILL_CHUNK4096?4096:2048,&c.chunk)||!c.chunk)goto usage;}")
  replace_exact("prefill(seq[i],p,0,depth,e)"
    "prefill(seq[i],p,0,depth,c->chunk,e)")
  replace_exact("prefill(seq[i],p,depth,p->n,e)"
    "prefill(seq[i],p,depth,p->n,c->chunk,e)")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(WRITE "${output_path}" "${source}")
endfunction()

function(lie_glm53_patch_frozen_core_chunk source_path output_path)
  file(READ "${source_path}" source)
  macro(replace_core_exact old new)
    string(FIND "${source}" "${old}" found_at)
    if(found_at LESS 0)
      message(FATAL_ERROR "Frozen core benchmark chunk patch no longer matches: ${old}")
    endif()
    string(REPLACE "${old}" "${new}" source "${source}")
  endmacro()
  replace_core_exact("unsigned context=4096,chunk=2048,users=1"
    "unsigned context=4096,chunk=LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u,users=1")
  replace_core_exact("[--chunk 2048]"
    "[--chunk N (up to 4096 in the Kyojin chunk build)]")
  replace_core_exact("integer(value,1,2048,&chunk)"
    "integer(value,1,LIE_GLM53_PREFILL_CHUNK4096?4096:2048,&chunk)")
  replace_core_exact(
    "if(!started||!core||!wait_core(core,LIE_READY,started+(uint64_t)timeout*1000000u)){snprintf(error,256,\"core readiness failed\");goto done;}"
    "if(!started||!core||!wait_core(core,LIE_READY,started+(uint64_t)timeout*1000000u)){if(core){lie_core_info startup_info={0};lie_core_snapshot(core,&startup_info);if(startup_info.error[0])snprintf(error,256,\"core readiness failed (state=%u): %.190s\",(unsigned)startup_info.state,startup_info.error);else snprintf(error,256,\"core readiness failed (state=%u)\",(unsigned)startup_info.state);}else snprintf(error,256,\"core readiness failed (core creation failed)\");goto done;}")
  replace_core_exact(
    "typedef struct { int32_t *prompt;size_t count;bool initialized;int32_t output[LIE_CORE_MAX_OUTPUT];size_t output_count; } witness;"
    "typedef struct { int32_t *prompt;size_t count;bool initialized;int32_t output[LIE_CORE_MAX_OUTPUT];size_t output_count; } witness;\nstatic void emit_partial(FILE *f,uint64_t begin,uint64_t observed,const consumer *rows,unsigned users,unsigned rep,bool warmup) {\n    json_object *o=event(\"partial\"),*jobs=json_object_new_array();number(o,\"elapsed_ns\",observed-begin);number(o,\"rep\",rep);json_object_object_add(o,\"warmup\",json_object_new_boolean(warmup));\n    if(jobs){for(unsigned i=0;i<users;++i){json_object *job=json_object_new_object();number(job,\"user\",i);number(job,\"generated_tokens\",rows[i].tokens);number(job,\"first_token_ns\",rows[i].first?rows[i].first-rows[i].start:0);number(job,\"last_event_ns\",observed-rows[i].start);json_object_object_add(job,\"terminal\",json_object_new_boolean(rows[i].terminal));json_object_array_add(jobs,job);}json_object_object_add(o,\"jobs\",jobs);}\n    (void)emit(f,o);\n}")
  replace_core_exact(
    "if(interrupted||!now()||now()>=deadline){snprintf(error,256,\"interrupted or core deadline exceeded\");goto done;}"
    "uint64_t observed=now();if(interrupted||!observed||observed>=deadline){snprintf(error,256,\"interrupted or core deadline exceeded\");if(observed>=begin)emit_partial(f,begin,observed,rows,users,rep,warmup);goto done;}")
  replace_core_exact(
    "if(interrupted||now()>=deadline){snprintf(error,256,\"core retirement deadline\");goto done;}"
    "uint64_t observed=now();if(interrupted||observed>=deadline){snprintf(error,256,\"core retirement deadline\");if(observed>=begin)emit_partial(f,begin,observed,rows,users,rep,warmup);goto done;}")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(WRITE "${output_path}" "${source}")
endfunction()

function(lie_glm53_patch_frozen_worker_chunk source_path output_path)
  file(READ "${source_path}" source)
  set(old "!o->chunk || o->chunk>2048 ||")
  set(new "!o->chunk || o->chunk>(LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u) ||")
  string(FIND "${source}" "${old}" found_at)
  if(found_at LESS 0)
    message(FATAL_ERROR "Frozen worker chunk admission patch no longer matches")
  endif()
  string(REPLACE "${old}" "${new}" source "${source}")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
  file(WRITE "${output_path}" "${source}")
endfunction()
