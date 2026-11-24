/* SPDX-License-Identifier: MIT */
/* Real libuv writes and core event loans, synthetic executor only. */
#include "../src/http/server_internal.h"
#include "../src/http/connection_transport.h"
#include "../src/http/http_transport.h"
#include "../src/http/request_lifecycle.h"
#include "../src/http/stored_lifecycle.h"
#include "fake_executor.h"
#include <assert.h>
#include <arpa/inet.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static bool fail_write;
static unsigned write_calls, callbacks, retired, pumps;
static uv_write_cb saved_callback;

int __real_uv_write(uv_write_t *, uv_stream_t *, const uv_buf_t[], unsigned,
                    uv_write_cb);
static void observed_write(uv_write_t *w, int status) {
  connection *c = w->data;
  assert(c->writing && lie_http_event_has_loan(c));
  ++callbacks;
  saved_callback(w, status);
  assert(!c->writing && !lie_http_event_has_loan(c));
}
int __wrap_uv_write(uv_write_t *w, uv_stream_t *stream, const uv_buf_t b[],
                    unsigned count, uv_write_cb cb) {
  ++write_calls;
  if (fail_write)
    return UV_EPIPE;
  saved_callback = cb;
  return __real_uv_write(w, stream, b, count, observed_write);
}

/* Protocol/telemetry adapters are outside this transport-lifetime fixture.
 * The write, close, event-loan and request-retirement implementations are real. */
void lie_http_route_openai(connection *c, char *q) {(void)c;(void)q;abort();}
void lie_http_route_actuator(connection *c, char *q) {(void)c;(void)q;abort();}
bool lie_http_backend_ready(server *s) {(void)s;abort();}
char *lie_http_decorate_wire(connection *c, char *s, bool stream) {
  (void)c;(void)stream;return s;
}
void lie_http_telemetry_response(server *s, size_t m, int code, uint64_t t) {
  (void)s;(void)m;(void)code;(void)t;
}
void lie_http_telemetry_connections(server *s, size_t n) {(void)s;(void)n;}
void lie_http_pump_job(connection *c) {(void)c;++pumps;}
void lie_http_debug_request_end(connection *c) {
  assert(c->closing && !c->writing && !lie_http_event_has_loan(c));
  ++retired;
}
void lie_http_stored_detach(stored_request *r, bool stopping) {
  (void)r;(void)stopping;abort();
}

static void pause_short(void) {
  struct timespec t = {0, 1000000};
  nanosleep(&t, NULL);
}
static void wait_state(lie_worker *w, lie_worker_state wanted) {
  for (unsigned i=0; i<5000; ++i) {
    lie_worker_info info;
    lie_worker_snapshot(w, &info);
    if (info.state == wanted) return;
    pause_short();
  }
  assert(!"worker deadline");
}
static void connected_fds(int *server_fd, int *client_fd) {
  int listener_fd=socket(AF_INET, SOCK_STREAM, 0);
  assert(listener_fd>=0);
  struct sockaddr_in address={.sin_family=AF_INET,
                             .sin_addr.s_addr=htonl(INADDR_LOOPBACK)};
  assert(!bind(listener_fd,(struct sockaddr *)&address,sizeof(address)));
  assert(!listen(listener_fd,1));
  socklen_t size=sizeof(address);
  assert(!getsockname(listener_fd,(struct sockaddr *)&address,&size));
  *client_fd=socket(AF_INET,SOCK_STREAM,0);
  assert(*client_fd>=0);
  assert(!connect(*client_fd,(struct sockaddr *)&address,size));
  *server_fd=accept(listener_fd,NULL,NULL);
  assert(*server_fd>=0);
  close(listener_fd);
}
static void write_case(lie_worker *worker, unsigned mode) {
  server s={0};
  assert(!uv_loop_init(&s.loop));
  connection *c=calloc(1,sizeof(*c));
  assert(c && !uv_tcp_init(&s.loop,&c->tcp));
  int fd, peer;
  connected_fds(&fd,&peer);
  assert(!uv_tcp_open(&c->tcp,fd));
  c->owner=&s;c->tcp.data=c;c->handles=1;
  s.connections=c;s.active=1;
  lie_chat_request input={.count=1,.max_tokens=32};
  input.messages[0]=(lie_chat_message){LIE_CHAT_USER,strdup("normal"),6};
  assert(input.messages[0].content);
  assert(!lie_worker_submit(worker,&input,&c->request.job));
  lie_job *observer=c->request.job;
  lie_job_retain(observer);
  for (unsigned i=0; i<5000; ++i) {
    lie_flow_status rc=lie_http_request_event_next(&c->request,false);
    if (rc==LIE_FLOW_WOULD_BLOCK) {pause_short();continue;}
    assert(rc==LIE_FLOW_OK);
    if (c->request.delivery.event.kind==LIE_EVENT_PROGRESS) {
      lie_http_request_event_release(&c->request,false);continue;
    }
    assert(c->request.delivery.event.kind==LIE_EVENT_TEXT);break;
  }
  assert(lie_http_event_has_loan(c));
  callbacks=retired=pumps=write_calls=0;fail_write=mode==2;
  char *wire=strdup("HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx");
  assert(wire);
  lie_http_queue_write(c,wire,strlen(wire),WRITE_STREAM_END);
  assert(write_calls==1 && !callbacks && !retired);
  if (fail_write) {
    assert(c->closing && !c->writing && !lie_http_event_has_loan(c));
  } else {
    assert(c->writing && lie_http_event_has_loan(c));
    if (mode==1) {
      lie_http_close_connection(c);
      lie_http_close_connection(c);
    } else if (mode==3) {
      char *second=strdup("HTTP/1.1 200 OK\r\n\r\n");assert(second);
      lie_http_queue_write(c,second,strlen(second),WRITE_FINAL);
      assert(write_calls==1); /* The original pending write retains its loan. */
    } else if (mode==4) {
      s.inference_timeout_ns=1000;
      c->started=1;c->last_read_ns=1000;c->input_completed_ns=1000;
      c->input_done=true;c->responded=true;
      lie_http_transport_expire(&s,1999);
      assert(!c->closing && !c->timeout_reported);
      lie_http_transport_expire(&s,2000);
      assert(c->closing && c->timeout_reported);
      lie_http_transport_expire(&s,2001); /* Close remains idempotent. */
    }
    assert(c->writing && lie_http_event_has_loan(c));
  }
  assert(!uv_run(&s.loop,UV_RUN_DEFAULT));
  assert(callbacks==(fail_write?0u:1u) && retired==1 && pumps==0);
  assert(!s.connections && !s.active && !uv_loop_close(&s.loop));
  close(peer);
  lie_job_info info={0};
  for (unsigned i=0;i<5000;++i) {
    lie_job_snapshot(observer,&info);if(info.retired)break;pause_short();
  }
  assert(info.retired && info.finish==LIE_FINISH_CANCEL);
  lie_job_release(observer);
}
static void replay_options(void) {
  lie_records_options limits={.max_records=2,.max_bytes=1<<20,.ttl_seconds=60};
  lie_records *records=lie_records_create(&limits);assert(records);
  lie_core_request input;lie_core_request_init(&input);input.max_tokens=4;
  lie_chat_message message={LIE_CHAT_USER,"normal",6};
  input.chat.messages=&message;input.chat.count=1;
  lie_record *record=lie_records_insert(records,"replay",(int64_t)time(NULL),
                                       &input,0,true);assert(record);
  json_object *options=json_tokener_parse("{\"metadata\":{\"key\":\"original\"}}");
  assert(options);
  lie_http_stored_route_view view={.record=record,.options=options,.store=true,
                                   .background=true};
  lie_http_request_state a={0},b={0},failed={0};
  assert(lie_http_request_begin_replay(&a,records,"replay",&view,-1));
  assert(lie_http_request_begin_replay(&b,records,"replay",&view,0));
  assert(a.wire_options!=options && b.wire_options!=a.wire_options);
  json_object *value=NULL;
  assert(!json_object_object_get_ex(options,"store",&value));
  json_object *metadata=NULL;
  assert(json_object_object_get_ex(a.wire_options,"metadata",&metadata));
  json_object_object_add(metadata,"key",json_object_new_string("observer"));
  assert(json_object_object_get_ex(b.wire_options,"metadata",&metadata));
  assert(json_object_object_get_ex(metadata,"key",&value));
  assert(!strcmp(json_object_get_string(value),"original"));
  view.options=NULL;
  assert(!lie_http_request_begin_replay(&failed,records,"replay",&view,0));
  assert(!failed.record && !failed.replay && !failed.wire_options);
  lie_http_retire_request(&a,false);lie_http_retire_request(&b,false);
  json_object_put(options);lie_record_release(record);lie_records_destroy(records);
}
int main(void) {
  fake_calls_reset();
  lie_worker_options options={.model_path=":fixture:",.context=1024,
                              .chunk=2,.max_active=1};
  lie_worker *worker=lie_worker_create(&options);assert(worker);
  wait_state(worker,LIE_READY);
  for (unsigned mode=0;mode<5;++mode)write_case(worker,mode);
  lie_worker_stop(worker);wait_state(worker,LIE_STOPPED);lie_worker_destroy(worker);
  replay_options();
  puts("HTTP pending write / replay ownership: PASS; synthetic CPU only");
  return 0;
}
