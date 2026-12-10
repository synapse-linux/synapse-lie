/* SPDX-License-Identifier: MIT */
#include "server_options.h"
#include "lie/cli_options.h"
#include "lie/state.h"
#include "lie/wire.h"
#include "lie/penalties.h"
#include "lie/reasoning.h"
#include <locale.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define INFERENCE_TIMEOUT_NS UINT64_C(600000000000)

static int number(const char *s, int maximum) {
    unsigned value;
    return lie_cli_uint(s, 1, (unsigned)maximum, &value) ? (int)value : -1;
}
static int port_number(const char *s) { return number(s,65535); }
/* Startup parsing runs in the C locale. Invalid input preserves the policy. */
static bool real_number(const char *text, double maximum, double *out) {
  if (!text || !*text || isspace((unsigned char)*text)) return false;
  errno = 0;
  char *end;
  double value = strtod(text, &end);
  if (errno || *end || !isfinite(value) || value < 0 || value > maximum)
    return false;
  *out = value;
  return true;
}
int lie_http_server_options_parse(int argc, char **argv,
                                  lie_http_server_options *result) {
  setlocale(LC_ALL, "C");
  int port = 19879, management_port = 19880;
  const char *host = "127.0.0.1", *management_host = "127.0.0.1";
  const char *debug_request_dir = NULL;
  const char *service_instance = NULL;
  bool advertise_api = false;
  const char *debug_sampling_dir = NULL;
  lie_sampling_anchor_mode sampling_anchors = LIE_SAMPLING_ANCHORS_OFF;
  lie_sampling_trace_options sampling_trace;
  lie_sampling_trace_options_init(&sampling_trace);
  unsigned sampling_limits_seen=0;
  uint32_t sampling_tokens[LIE_SAMPLING_SELECTION_MAX_TOKENS]={0};
  size_t sampling_token_count=0;
  bool debug_timings=false;
  bool diagnostics=false,debug_pipeline=false,debug_loops=false,debug_completions=false;
  bool config_check=false, embedded_mtp=false;
  lie_loop_options loop_options;lie_loop_options_init(&loop_options);
#if defined(LIE_DEEPSEEK41_PROVIDER)
  const char *model_id = "deepseek-v4.1-flash";
#else
  const char *model_id =
      lie_backend_is_synthetic() ? "cpu-test-fixture" : "qwen3.8-flash-next";
#endif
  lie_worker_options options;
  lie_core_options_init(&options);
  lie_schedule_mode schedule_mode = LIE_SCHEDULE_COLD_EXCLUSIVE;
  lie_generation_policy generation_policy;
  lie_generation_policy_init(&generation_policy);
  lie_prefill_options prefill;
  lie_prefill_options_init(&prefill);
  lie_model_config *model_config = NULL;
  char config_error[256];
  if (lie_model_config_cli_open(argc, argv, &model_config, config_error,
                                sizeof(config_error)) < 0) {
    fprintf(stderr, "Model configuration: %s\n", config_error);
    return 2;
  }
  if (model_config)
    lie_model_config_apply(model_config, &options, &prefill,
                            &generation_policy, &model_id);
  lie_steering_model_options steering;
  lie_steering_model_options_init(&steering);
  unsigned steering_seen=0;
  lie_records_options record_options = {128, 256u * 1024u * 1024u, 3600};
  int timeout_ms = (int)(INFERENCE_TIMEOUT_NS / 1000000);
  for (int i = 1; i < argc; ++i) {
    const char *key = lie_cache_option_name(argv[i]);
    lie_error stream_error = {0};
    int stream_arg = lie_expert_stream_cli(&options.expert_stream, argc, argv, &i, &stream_error);
    if (stream_arg < 0) {
      fprintf(stderr, "%s\n", stream_error.message);
      return 2;
    }
    if (stream_arg)
      continue;
    int penalty_arg = lie_penalty_cli(
        &generation_policy.penalties, &generation_policy.frequency_penalty,
        &generation_policy.presence_penalty, key,
        i + 1 < argc ? argv[i + 1] : NULL);
    if (penalty_arg < 0) {
      fprintf(stderr, "Invalid value for %s\n", key);
      return 2;
    }
    if (penalty_arg) {
      ++i;
      continue;
    }
    if (!strcmp(key, "--build-info")) {
      printf(
          "{\"build_id\":\"%s\",\"engine\":\"%s\",\"source_pin\":\"%s\","
          "\"ownership\":\"%s\",\"dense_sampling\":\"%s\",\"hardware_qualified\":false,\"cache_retention_"
          "policy\":\"%s\",\"checkpoint_compression\":%s,\"checkpoint_codec\":"
          "\"%s\",\"ds4_cache_policy\":%s,\"state_format\":\"%s\"}\n",
          LIE_BUILD_ID, lie_backend_name(), lie_backend_source_pin(),
          lie_backend_ownership(), lie_backend_dense_sampling(),
          LIE_CACHE_UTILITY ? "ds4-time-token-byte-utility-v1" : "lru",
          lie_state_compression_enabled() ? "true" : "false",
          lie_state_compression_codec(),
          LIE_DS4_CACHE_POLICY ? "true" : "false", lie_backend_state_format());
      return 0;
    }
    if (!strcmp(key, "--help")) {
      puts(
          "Usage: synapse-lie-server [--host IPv4|IPv6] [--port N] "
          "[--management-host IPv4|IPv6] [--management-port N] "
          "[--advertise-api [--service-instance NAME]]\n  [--model "
          "FIRST-SHARD.gguf] [--mtp] [--model-vision PROJECTOR.gguf] [--model-id ID] [--context "
          "128..1048576] [--config-dir DIR --profile NAME] [--config-check] [--rope-scaling native|yarn2|yarn4] [--prefill-chunk "
          "1..32768] [--prefill-capacity 1..32768] [--max-active 1..8] "
          "[--scheduler cold-exclusive|fair|sweep] "
          "[--max-output-tokens N] [--temperature 0..2] [--top-k N] [--top-p 0..1] [--thinking on|off] "
          "[--reasoning-effort none|minimal|low|medium|high|xhigh] "
          "[--reasoning-budget N] [--reasoning-answer-reserve N] [--require-reasoning-answer] [--require-reasoning-object] [--close-repeated-reasoning-object] [--recover-reasoning-draft-eos] [--recover-reasoning-eos] [--request-timeout-ms "
          "N] [--debug-timings] [--diagnostics] [--debug-pipeline] [--debug-loops] [--debug-completions] "
          "[--debug-request-dir PRIVATE-DIRECTORY] [--debug-sampling-dir PRIVATE-DIRECTORY] "
          "[--debug-sampling-max-mb 1..65536] [--debug-sampling-max-events 1..4194304] "
          "[--debug-sampling-initial-targets | --debug-sampling-initial-only] "
          "[--loop-detection off|report|stop|close-reasoning] [--loop-max-period 256] "
          "[--loop-min-repeats 4] [--loop-min-tokens 128] [--response-store-ram-mb 256] "
          "[--response-store-records 128] [--response-store-ttl-seconds 3600] "
          "[--kv-live-session-cache on|off] [--kv-cache-ram-mb auto|N] "
          "[--kv-cache-policy ds4|legacy]\n  [--kv-cache-min-tokens 512] "
          "[--kv-cache-cold-max-tokens 30000] "
          "[--kv-cache-continued-interval-tokens 10000]\n  "
          "[--kv-cache-boundary-trim-tokens 32] "
          "[--kv-cache-boundary-align-tokens 2048] [--kv-cache-text-prefix "
          "on|off] [--kv-cache-capture-finish on|off]\n  [--kv-disk-dir "
          "ABSOLUTE-DIRECTORY --kv-disk-space-mb N --kv-disk-staging-mb "
          "N]\n  [--dir-steering-file LAYER-MAJOR.f32 "
          "--dir-steering-ffn -100..100 --dir-steering-attn -100..100]");
      puts(
          "Steering uses fixed initial model-wide scales (defaults FFN 1, "
          "attention 0), "
          "a bounded 16 MiB vector bank and shared RAM/SSD semantic identity. "
          "Live scale changes and numerical GPU qualification remain pending.\n"
          "Without --model: management only. Embedded Gufo requires an "
          "opt-in HIP build.\nAR, explicit MTP and vision (also combined) "
          "with per-sequence sampling and configurable reasoning. OpenAI "
          "function "
          "tools (execution by client). Credit-driven native decode batching. "
          "The default cold-exclusive scheduler pauses decode during cold "
          "prefill. Fair and sweep are diagnostic controls. "
          "Idle live-KV retention is on by default and bounded by max-active; "
          "--kv-live-session-cache off disables it. The RAM snapshot budget "
          "defaults to auto; --kv-cache-ram-mb 0 disables RAM snapshots. "
          "KV disk persistence is opt-in. --mtp requires embedded predictor "
          "weights or a compatible predictor configured in the model profile; KV "
          "reuse requires complete admitted predictor state. Prefix restore "
          "uses fresh request sampling; no exact-session resume.\nCache "
          "budget MB units are binary MiB (1048576 bytes). Legacy --prefix-* "
          "and --cache-* aliases remain accepted.\nModel execution on shared "
          "hardware requires the coordination lease.\n--build-info reports "
          "the compiled provider without opening a model.\n"
          "Sampling limits require --debug-sampling-dir and affect private "
          "diagnostics only (defaults 2048 MiB and 4096 events). They do not "
          "reserve disk space or change generation. Reaching a limit makes "
          "capture incomplete while inference continues.\n"
          "--request-timeout-ms bounds HTTP receipt and then complete-request "
          "execution separately (default 600000). Receipt time does not consume "
          "the execution budget. Receipt expiry returns HTTP 408; timeout logs "
          "contain phase, elapsed/idle time and byte counts, not request content.\n"
          "--debug-timings prints human-readable prefill/decode rates to "
          "stdout "
          "from the same core snapshot and rate function as the management "
          "API. "
          "Chunk and lifetime mean use completed executor time, excluding "
          "waits.\n--diagnostics enables optional shared-core pipeline counters "
          "in API/Prometheus. --debug-pipeline also prints readable summaries, "
          "including prefill input sizes, executor gaps, output-credit waits "
          "and cache work. Both are off by default; compare enabled/disabled "
          "runs to measure observation cost. Gaps and blocking can overlap.\n"
          "Token-loop detection defaults to report: exact consecutive output "
          "IDs, periods 1..256 (maximum 512), at least 4 copies and 128 tokens. "
          "--debug-loops or --debug-pipeline prints the shared core observations. "
          "Explicit stop cancels the affected job after a completed decode burst; "
          "it never fabricates an answer or EOS. Repetitions can be legitimate.");
      puts("Repeatable --debug-sampling-token ID selects only matching decisions "
           "(1..16 unique uint32 IDs; requires --debug-sampling-dir). The private "
           "selection sidecar declares partial coverage; full-inference coverage "
           "is always false. No tokens are masked or forced.");
      puts("--debug-sampling-initial-targets also records private first-target "
           "RNG metadata (requires --debug-sampling-dir; off by default). "
           "It changes no sampling policy. Source coverage and final I/O "
           "must be checked independently; this is not a complete entropy trace.");
      puts("--debug-sampling-initial-only records the first target draw per request "
           "in --debug-sampling-dir. Trace filters and trace limits apply only "
           "when writing a trace.");
      puts(lie_penalty_cli_help());
      puts(lie_expert_stream_help());
      return 0;
    }
    if (!strcmp(key, "--config-dir") || !strcmp(key, "--profile")) {
      if (++i == argc) return 2;
      continue;
    }
    if (!strcmp(key, "--config-check")) {config_check=true;continue;}
    if (!strcmp(key, "--mtp")) {
      if (embedded_mtp) return 2;
      embedded_mtp=true;
      continue;
    }
    if(!strcmp(key,"--debug-timings")){debug_timings=true;continue;}
    if (!strcmp(key, "--recover-reasoning-eos")) {
        generation_policy.recover_reasoning_eos = true;
        continue;
    }
    if (!strcmp(key, "--recover-reasoning-draft-eos")) {
        generation_policy.recover_reasoning_draft_eos = true;
        continue;
    }
    if (!strcmp(key, "--close-repeated-reasoning-object")) {
        generation_policy.close_repeated_reasoning_object = true;
        continue;
    }
    if (!strcmp(key, "--require-reasoning-object")) {
      generation_policy.require_reasoning_object = true;
      continue;
    }
    if (!strcmp(key, "--require-reasoning-answer")) {
      generation_policy.require_reasoning_answer = true;
      continue;
    }
    if(!strcmp(key,"--debug-completions")){debug_completions=true;continue;}
    if(!strcmp(key,"--debug-loops")){debug_loops=true;continue;}
    if(!strcmp(key,"--diagnostics")){diagnostics=true;continue;}
    if(!strcmp(key,"--debug-pipeline")){diagnostics=true;debug_pipeline=true;debug_timings=true;continue;}
    if (!strcmp(key, "--advertise-api")) {
      if (advertise_api) return 2;
      advertise_api = true;
      continue;
    }
    if (!strcmp(key, "--debug-request-dir")) {
      if (i + 1 == argc || argv[i + 1][0] != '/')
        return 2;
      debug_request_dir = argv[++i];
      continue;
    }
    if (!strcmp(key, "--debug-sampling-dir")) {
      if(debug_sampling_dir || i+1==argc || argv[i+1][0]!='/')return 2;
      debug_sampling_dir=argv[++i];continue;
    }
    if (!strcmp(key, "--debug-sampling-initial-targets") ||
        !strcmp(key, "--debug-sampling-initial-only")) {
      lie_sampling_anchor_mode mode = !strcmp(key, "--debug-sampling-initial-only")
          ? LIE_SAMPLING_ANCHORS_ONLY : LIE_SAMPLING_ANCHORS_WITH_TRACE;
      if (sampling_anchors != LIE_SAMPLING_ANCHORS_OFF && sampling_anchors != mode)
        return 2;
      sampling_anchors = mode;
      continue;
    }
    if (!strcmp(key, "--debug-sampling-token")) {
      unsigned value;
      if(sampling_token_count==LIE_SAMPLING_SELECTION_MAX_TOKENS||i+1==argc||
         !lie_cli_uint(argv[++i],0,UINT32_MAX,&value))return 2;
      for(size_t j=0;j<sampling_token_count;++j)
        if(sampling_tokens[j]==value)return 2;
      sampling_tokens[sampling_token_count++]=value;continue;
    }
    if (!strcmp(key, "--debug-sampling-max-mb")) {
      unsigned value;
      if((sampling_limits_seen&1u) || i+1==argc ||
         !lie_cli_uint(argv[++i],1,
             (unsigned)(LIE_SAMPLING_TRACE_MAX_BYTES/(1024u*1024u)),&value))
        return 2;
      sampling_trace.max_bytes=(uint64_t)value*1024u*1024u;
      sampling_limits_seen|=1u;continue;
    }
    if (!strcmp(key, "--debug-sampling-max-events")) {
      unsigned value;
      if((sampling_limits_seen&2u) || i+1==argc ||
         !lie_cli_uint(argv[++i],1,LIE_SAMPLING_TRACE_MAX_EVENTS,&value))
        return 2;
      sampling_trace.max_events=value;
      sampling_limits_seen|=2u;continue;
    }
    if (i + 1 == argc) {
      fputs("Missing option value\n", stderr);
      return 2;
    }
    if(!strncmp(key,"--loop-",7)){
      if(lie_loop_option_set(&loop_options,key,argv[++i])!=1)return 2;
    }else if (!strcmp(key, "--port"))
      port = port_number(argv[++i]);
    else if (!strcmp(key, "--management-port"))
      management_port = port_number(argv[++i]);
    else if (!strcmp(key, "--host"))
      host = argv[++i];
    else if (!strcmp(key, "--service-instance")) {
      if (service_instance) return 2;
      service_instance = argv[++i];
    }
    else if (!strcmp(key, "--management-host"))
      management_host = argv[++i];
    else if (!strcmp(key, "--max-output-tokens")) {
      int value = number(argv[++i], LIE_CORE_MAX_OUTPUT);
      if (value < 1)
        return 2;
      generation_policy.max_output_tokens = (uint32_t)value;
    } else if (!strcmp(key, "--temperature")) {
      if (!real_number(argv[++i], 2, &generation_policy.temperature)) return 2;
    } else if (!strcmp(key, "--top-p")) {
      if (!real_number(argv[++i], 1, &generation_policy.top_p)) return 2;
    } else if (!strcmp(key, "--top-k")) {
      unsigned value;
      if (!lie_cli_uint(argv[++i], 0, INT32_MAX, &value)) return 2;
      generation_policy.top_k = (int32_t)value;
    } else if (!strcmp(key, "--reasoning-effort")) {
      if (lie_reasoning_set_effort(&generation_policy.reasoning, argv[++i]) != LIE_OK)
        return 2;
    } else if (!strcmp(key, "--reasoning-budget")) {
      if (!lie_cli_set_reasoning_budget(&generation_policy.reasoning, argv[++i])) return 2;
    } else if (!strcmp(key, "--reasoning-answer-reserve")) {
      if (!lie_cli_uint(argv[++i], 0, LIE_CORE_MAX_OUTPUT, &generation_policy.reasoning_answer_reserve))
        return 2;
    } else if (!strcmp(key, "--thinking")) {
      if (!lie_cli_set_thinking(&generation_policy.reasoning, argv[++i])) return 2;
    } else if (!strcmp(key, "--model"))
      options.model_path = argv[++i];
    else if (!strcmp(key, "--model-vision"))
      options.vision_model_path = argv[++i];
    else if (!strcmp(key, "--model-id"))
      model_id = argv[++i];
    else if (!strcmp(key, "--context"))
      options.context = (uint32_t)number(argv[++i], LIE_WORKER_MAX_CONTEXT);
    else if (!strcmp(key, "--rope-scaling")) {
      if(!lie_rope_profile_parse(argv[++i], &options.rope_profile)) return 2;
    }
    else if (!strcmp(key, "--prefill-chunk"))
      options.chunk = (uint32_t)number(argv[++i], LIE_PREFILL_MAX_CHUNK);
    else if (!strcmp(key, "--prefill-capacity")) {
      int value=number(argv[++i], LIE_PREFILL_MAX_CHUNK);
      if(value<1)return 2;
      prefill.capacity_tokens=(uint32_t)value;
    }
    else if (!strcmp(key, "--response-store-ram-mb")) {
      int value = number(argv[++i], 4096);
      if (value < 1)
        return 2;
      record_options.max_bytes = (size_t)value * 1048576u;
    } else if (!strcmp(key, "--response-store-records")) {
      int value = number(argv[++i], 4096);
      if (value < 1)
        return 2;
      record_options.max_records = (size_t)value;
    } else if (!strcmp(key, "--response-store-ttl-seconds")) {
      int value = number(argv[++i], 2592000);
      if (value < 1)
        return 2;
      record_options.ttl_seconds = (uint64_t)value;
    } else if (!strcmp(key, "--max-active"))
      options.max_active = (uint32_t)port_number(argv[++i]);
    else if (!strcmp(key, "--scheduler")) {
      const char *mode = argv[++i];
      if (!strcmp(mode, "cold-exclusive"))
        schedule_mode = LIE_SCHEDULE_COLD_EXCLUSIVE;
      else if (!strcmp(mode, "fair"))
        schedule_mode = LIE_SCHEDULE_FAIR;
      else if (!strcmp(mode, "sweep"))
        schedule_mode = LIE_SCHEDULE_SWEEP;
      else {
        fputs("Invalid scheduler policy\n", stderr);
        return 2;
      }
    }
    else if (!strcmp(key, "--kv-cache-ram-mb")) {
      const char *v = argv[++i];
      if (!lie_cache_ram_parse_mb(v, &options.prefix_cache_bytes)) {
        fputs("Invalid KV RAM cache budget\n", stderr);
        return 2;
      }
    } else if (!strcmp(key, "--kv-live-session-cache")) {
      const char *value = argv[++i];
      if (!strcmp(value, "on"))
        options.live_session_cache = true;
      else if (!strcmp(value, "off"))
        options.live_session_cache = false;
      else {
        fputs("Invalid live session cache switch\n", stderr);
        return 2;
      }
    } else if (!strcmp(key, "--kv-disk-dir"))
      options.ssd.directory = argv[++i];
    else if (!strcmp(key, "--kv-disk-space-mb") ||
             !strcmp(key, "--kv-disk-staging-mb")) {
      bool quota = !strcmp(key, "--kv-disk-space-mb");
      int mib = number(argv[++i], 1048576);
      if (mib < 0) {
        fputs("Invalid KV disk budget\n", stderr);
        return 2;
      }
      if (quota)
        options.ssd.quota_bytes = (uint64_t)mib * 1024u * 1024u;
      else
        options.ssd.staging_bytes = (uint64_t)mib * 1024u * 1024u;
    } else if (!strcmp(key, "--request-timeout-ms"))
      timeout_ms = number(argv[++i], 86400000);
    else if (!strncmp(key,"--dir-steering-",15)) {
      unsigned bit=!strcmp(key,"--dir-steering-file")?1u:!strcmp(key,"--dir-steering-ffn")?2u:4u;
      if((steering_seen&bit)||lie_steering_model_option(&steering,key,argv[++i])!=1){
        fputs("Invalid, duplicate or unavailable directional steering option\n",stderr);return 2;}
      steering_seen|=bit;
    }
    else {
      int rc = lie_cache_policy_option(&options.cache_policy, key, argv[i + 1]);
      if (rc != 1) {
        fputs(rc ? "Invalid KV cache policy value\n" : "Unknown option\n",
              stderr);
        return 2;
      }
      ++i;
    }
  }
  if (model_config && lie_model_config_resolve(model_config,
                                               &options, config_error,
                                               sizeof(config_error))) {
    fprintf(stderr, "Model configuration: %s\n", config_error);
    return 2;
  }
  if (embedded_mtp && !options.mtp_model_path) options.mtp_model_path=options.model_path;
  if(steering_seen&&(!steering.file||!options.model_path)){
    fputs("Directional steering requires --model and --dir-steering-file\n",stderr);return 2;
  }
  lie_core_options_problem core_problem =
      lie_core_options_check(&options, &prefill, true);
  if (core_problem == LIE_CORE_OPTIONS_EXPERT_STREAM) {
    fputs("Expert streaming requires --model and valid streaming options\n", stderr);
    return 2;
  }
  if (core_problem == LIE_CORE_OPTIONS_STORAGE) {
    fputs("KV disk persistence requires --model, an absolute --kv-disk-dir, "
          "--kv-disk-space-mb and --kv-disk-staging-mb\n",
          stderr);
    return 2;
  }
  if (core_problem == LIE_CORE_OPTIONS_VISION) {
    fputs("Vision admission is unavailable or empty\n", stderr);
    return 2;
  }
  if (core_problem == LIE_CORE_OPTIONS_MTP) {
    fputs("MTP requires LIE_MTP=ON, a model path and a valid draft length; "
          "an explicit sidecar path must be nonempty\n", stderr);
    return 2;
  }
  if (port < 0 || management_port < 0 ||
      (port == management_port &&
       (!strcmp(host, management_host) || !strcmp(host, "::") ||
        !strcmp(management_host, "::")))) {
    fputs("Invalid listener configuration\n", stderr);
    return 2;
  }
  if (advertise_api && strcmp(host, "::")) {
    fputs("API mDNS publication requires --host :: for a dual-stack listener\n", stderr);
    return 2;
  }
  if (!advertise_api && service_instance) {
    fputs("--service-instance requires --advertise-api\n", stderr);
    return 2;
  }
  if (service_instance) {
    bool valid = *service_instance && strlen(service_instance) <= 63 &&
                 lie_utf8_valid(service_instance, strlen(service_instance), false);
    for (const unsigned char *p = (const unsigned char *)service_instance; *p; ++p)
      if (*p < 0x20 || *p == 0x7f) valid = false;
    if (!valid) {
      fputs("Invalid mDNS service instance; expected a UTF-8 label of 1..63 bytes without control characters\n", stderr);
      return 2;
    }
  }
  if (core_problem != LIE_CORE_OPTIONS_OK ||
      !lie_loop_options_valid(&loop_options) || timeout_ms < 100 ||
      !*model_id || strlen(model_id) > 128 ||
      !lie_utf8_valid(model_id, strlen(model_id), false)) {
    fputs("Invalid model configuration\n", stderr);
    return 2;
  }
  if(debug_sampling_dir && !options.model_path) {
    fputs("Sampling diagnostics require --model\n",stderr);return 2;
  }
  if (sampling_anchors == LIE_SAMPLING_ANCHORS_ONLY && (sampling_limits_seen || sampling_token_count)) {
    fputs("Trace limits and token filters require a sampling trace\n", stderr);
    return 2;
  }
  if((sampling_limits_seen||sampling_token_count||sampling_anchors != LIE_SAMPLING_ANCHORS_OFF) && !debug_sampling_dir) {
    fputs("Sampling controls require --debug-sampling-dir\n",stderr);return 2;
  }
  if (config_check) {
    if (!model_config) {
      fputs("--config-check requires --config-dir\n", stderr);
      return 2;
    }
    return lie_model_config_print_resolved(stdout, model_config, &options,
                                            &prefill, &generation_policy) ? 1 : 0;
  }
  *result = (lie_http_server_options){
      .port = port,
      .management_port = management_port,
      .timeout_ms = timeout_ms,
      .host = host,
      .management_host = management_host,
      .model_id = model_id,
      .debug_request_dir = debug_request_dir,
      .service_instance = service_instance,
      .advertise_api = advertise_api,
      .debug_sampling_dir = debug_sampling_dir,
      .sampling_anchors = sampling_anchors,
      .sampling_trace = sampling_trace,
      .sampling_token_count = sampling_token_count,
      .debug_timings = debug_timings,
      .diagnostics = diagnostics,
      .debug_pipeline = debug_pipeline,
      .debug_loops = debug_loops,
      .debug_completions = debug_completions,
      .loop_options = loop_options,
      .options = options,
      .schedule_mode = schedule_mode,
      .generation_policy = generation_policy,
      .prefill = prefill,
      .model_config = model_config,
      .steering = steering,
      .record_options = record_options,
  };
  memcpy(result->sampling_tokens,sampling_tokens,sizeof(sampling_tokens));
  return -1;
}
