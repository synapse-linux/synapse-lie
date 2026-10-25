/* SPDX-License-Identifier: MIT */
/* Private CPU journals; owned writer crashes, no model or foreign processes. */
#include "lifecycle.h"
#include "store.h"
#include "artifact.h"
#include <assert.h>
#include <fcntl.h>
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

static json_object *field(json_object *o, const char *key) { json_object *v = NULL; json_object_object_get_ex(o,key,&v); return v; }
static void sql(sqlite3 *db, const char *text) { assert(sqlite3_exec(db,text,NULL,NULL,NULL)==SQLITE_OK); }
static json_object *parse(const char *text) { la_error e={{0}}; json_object *o=la_json(text,strlen(text),&e); assert(o); return o; }
static void session_path(char out[LA_PATH_LIMIT], const char *root, const char *id) {
  int n=snprintf(out,LA_PATH_LIMIT,"%s/sessions/%s",root,id); assert(n>0 && n<LA_PATH_LIMIT);
}
static void seed(const char *root, sqlite3 *index, const char *wid, char id[LA_ID_BYTES], bool registered) {
  la_error e={{0}}; assert(!la_session_create(root,index,wid,"Lifecycle fixture",root,id,&e));
  la_store s; assert(!la_store_open(&s,root,id,&e));
  json_object *message=parse("{\"role\":\"user\",\"content\":\"Private lifecycle source.\"}");
  assert(!la_store_event(&s,"message",NULL,message,&e)); json_object_put(message);
  json_object *large=json_object_new_object(); char bytes[12001]; memset(bytes,'x',12000); bytes[12000]=0;
  json_object_object_add(large,"content",json_object_new_string(bytes)); json_object *ref=NULL;
  json_object *saved=la_artifact_externalize(&s,large,&ref,&e); assert(saved && ref);
  if(registered) {
    char op[LA_ID_BYTES]; assert(!la_id(op,&e)); json_object *intent=parse("{\"name\":\"read_file\",\"call_id\":\"fixture\",\"arguments\":{\"path\":\"source.txt\"}}");
    assert(!la_effect_prepare(&s,op,op,intent,&e) && !la_effect_dispatch(&s,op,&e)); json_object_put(intent);
    message=json_object_new_object(); json_object_object_add(message,"role",json_object_new_string("tool"));
    json_object_object_add(message,"tool_call_id",json_object_new_string("fixture"));
    json_object_object_add(message,"content",json_object_new_string(json_object_to_json_string_ext(saved,JSON_C_TO_STRING_PLAIN)));
    assert(!la_effect_result_artifact(&s,op,op,saved,message,ref,&e)); json_object_put(message);
  }
  json_object_put(saved); json_object_put(ref); json_object_put(large); la_store_close(&s);
}
static void age(const char *root, sqlite3 *index, const char *id, int64_t created, int64_t at) {
  la_error e={{0}}; la_store s; assert(!la_store_open(&s,root,id,&e));
  json_object *snapshot=la_store_snapshot(&s,&e); assert(snapshot); json_object_object_add(snapshot,"updated_ms",json_object_new_int64(at));
  assert(!la_store_metadata_set(&s,"snapshot",snapshot,&e)); json_object_put(snapshot);
  sqlite3_stmt *q=NULL; assert(sqlite3_prepare_v2(s.db,"UPDATE events SET at_ms=?",-1,&q,NULL)==SQLITE_OK);
  sqlite3_bind_int64(q,1,at); assert(sqlite3_step(q)==SQLITE_DONE); sqlite3_finalize(q); la_store_close(&s);
  assert(sqlite3_prepare_v2(index,"UPDATE sessions SET created_ms=? WHERE id=?",-1,&q,NULL)==SQLITE_OK);
  sqlite3_bind_int64(q,1,created); sqlite3_bind_text(q,2,id,-1,SQLITE_TRANSIENT); assert(sqlite3_step(q)==SQLITE_DONE); sqlite3_finalize(q);
}
static const char *exit_phase;
static void crash(void *unused, const char *phase) { (void)unused; if(!strcmp(phase,exit_phase)) _exit(77); }
static int cleanup(const char *path,const struct stat *st,int type,struct FTW *where) { (void)st;(void)type;(void)where;return remove(path); }

int main(void) {
  char root[]="/tmp/lie-agent-lifecycle-XXXXXX"; assert(mkdtemp(root)); la_error e={{0}}; sqlite3 *index=NULL;
  char wid[LA_ID_BYTES],peer[LA_ID_BYTES],id[LA_ID_BYTES],path[LA_PATH_LIMIT],other[LA_PATH_LIMIT];
  assert(!la_index_open(root,&index,&e) && !la_workspace(index,root,wid,&e) && !la_workspace(index,"/tmp/lifecycle-peer",peer,&e));
  seed(root,index,wid,id,true); session_path(path,root,id);
  la_store owner; assert(!la_store_open(&owner,root,id,&e));
  assert(!la_session_remove(root,index,wid,id,NULL,&e) && !access(path,F_OK)); la_store_close(&owner);
  assert(!la_session_remove(root,index,peer,id,NULL,&e) && !access(path,F_OK));
  sql(index,"CREATE TEMP TRIGGER fail_mark BEFORE INSERT ON session_removals BEGIN SELECT RAISE(FAIL,'injected removal mark failure'); END;");
  assert(!la_session_remove(root,index,wid,id,NULL,&e) && !access(path,F_OK)); sql(index,"DROP TRIGGER fail_mark");
  json_object *value=la_session_remove(root,index,wid,id,NULL,&e); assert(value && json_object_get_boolean(field(value,"data_removed")));
  assert(access(path,F_OK) && la_store_open(&owner,root,id,&e) && access(path,F_OK));
  json_object *again=la_session_remove(root,index,wid,id,NULL,&e); assert(again && json_object_equal(value,again)); json_object_put(value); json_object_put(again);

  /* Unknown files/links are diagnosed before marking or deleting anything. */
  seed(root,index,wid,id,false); session_path(path,root,id); assert(!la_join(other,path,"unexpected",&e));
  assert(!symlink("/tmp",other)); assert(!la_session_remove(root,index,wid,id,NULL,&e) && !access(path,F_OK));
  assert(!unlink(other)); value=la_session_remove(root,index,wid,id,NULL,&e); assert(value); json_object_put(value);
  /* Pending and uncertain histories remain intact, independent of snapshots. */
  seed(root,index,peer,id,false); assert(!la_store_open(&owner,root,id,&e));
  char op[LA_ID_BYTES]; assert(!la_id(op,&e)); value=parse("{\"name\":\"read_file\",\"call_id\":\"pending\",\"arguments\":{\"path\":\"source\"}}");
  assert(!la_effect_prepare(&owner,op,op,value,&e)); json_object_put(value); la_store_close(&owner);
  assert(!la_session_remove(root,index,peer,id,NULL,&e)); assert(!la_store_open(&owner,root,id,&e));
  assert(!la_effect_dispatch(&owner,op,&e) && !la_effect_recover(&owner,&e)); la_store_close(&owner);
  assert(!la_session_remove(root,index,peer,id,NULL,&e));

  /* Retention is disabled initially, keeps newest sessions by creation and
   * rechecks lease/history before each explicitly applied removal. */
  char ids[6][LA_ID_BYTES]; int64_t now=la_now_ms(),old=now-INT64_C(3)*86400000;
  for(unsigned i=0;i<6;++i) { seed(root,index,wid,ids[i],false); age(root,index,ids[i],old+(int64_t)i*1000,i==3?now:old); }
  value=la_retention(root,index,wid,false,NULL,&e); assert(value && !json_object_get_int(field(field(value,"policy"),"days"))); json_object_put(value);
  assert(!la_store_open(&owner,root,ids[1],&e));
  la_store pending; assert(!la_store_open(&pending,root,ids[2],&e)); assert(!la_id(op,&e));
  value=parse("{\"name\":\"read_file\",\"call_id\":\"waiting\",\"arguments\":{\"path\":\"source\"}}");
  assert(!la_effect_prepare(&pending,op,op,value,&e)); json_object_put(value); la_store_close(&pending);
  value=la_retention_policy(root,index,wid,true,1,2,&e); assert(value); json_object_put(value);
  value=la_retention(root,index,wid,false,NULL,&e); assert(value); unsigned eligible=0;
  json_object *rows=field(value,"sessions");
  for(size_t i=0;i<json_object_array_length(rows);++i) if(json_object_get_boolean(field(json_object_array_get_idx(rows,i),"eligible"))) ++eligible;
  assert(eligible==1); json_object_put(value);
  value=la_retention(root,index,wid,true,NULL,&e); assert(value); rows=field(value,"sessions"); unsigned removed=0;
  for(size_t i=0;i<json_object_array_length(rows);++i) if(field(json_object_array_get_idx(rows,i),"receipt")) ++removed;
  assert(removed==1); json_object_put(value); session_path(path,root,ids[0]); assert(access(path,F_OK)); la_store_close(&owner);
  value=la_retention_policy(root,index,wid,true,0,0,&e); assert(value); json_object_put(value);

  const char *phases[]={"marked","renamed","file_removed","data_removed","quota_released","committed"};
  for(size_t i=0;i<sizeof(phases)/sizeof(phases[0]);++i) {
    seed(root,index,wid,id,false); session_path(path,root,id); sqlite3_close(index); index=NULL;
    exit_phase=phases[i]; pid_t child=fork(); assert(child>=0);
    if(!child) {
      sqlite3 *owned=NULL; assert(!la_index_open(root,&owned,&e));
      la_removal_hooks hooks={.checkpoint=crash}; (void)la_session_remove(root,owned,wid,id,&hooks,&e); _exit(99);
    }
    int status; assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==77);
    assert(!la_index_open(root,&index,&e)); assert(la_store_open(&owner,root,id,&e));
    value=la_session_remove(root,index,wid,id,NULL,&e); assert(value && json_object_get_boolean(field(value,"data_removed"))); json_object_put(value);
    assert(access(path,F_OK) && la_store_open(&owner,root,id,&e) && access(path,F_OK));
  }
  /* Refuse a replacement inode after a durable mark. Restore the original
   * directory explicitly, then the same request can finish. */
  seed(root,index,wid,id,false); session_path(path,root,id); sqlite3_close(index); index=NULL; exit_phase="marked";
  pid_t child=fork(); assert(child>=0);
  if(!child) { sqlite3 *owned=NULL; assert(!la_index_open(root,&owned,&e)); la_removal_hooks hooks={.checkpoint=crash}; (void)la_session_remove(root,owned,wid,id,&hooks,&e); _exit(99); }
  int status; assert(waitpid(child,&status,0)==child && WIFEXITED(status) && WEXITSTATUS(status)==77);
  assert(!la_join(other,root,"original-held",&e) && !rename(path,other) && !mkdir(path,0700));
  assert(!la_index_open(root,&index,&e) && !la_session_remove(root,index,wid,id,NULL,&e));
  assert(!rmdir(path) && !rename(other,path)); value=la_session_remove(root,index,wid,id,NULL,&e); assert(value); json_object_put(value);
  /* Receipt/audit failure after data removal leaves a resumable index job. */
  seed(root,index,wid,id,false); session_path(path,root,id);
  sql(index,"CREATE TEMP TRIGGER fail_receipt BEFORE INSERT ON removal_receipts BEGIN SELECT RAISE(FAIL,'injected receipt failure'); END;");
  assert(!la_session_remove(root,index,wid,id,NULL,&e) && access(path,F_OK)); sql(index,"DROP TRIGGER fail_receipt");
  value=la_removal_jobs(index,wid,&e); assert(value && json_object_array_length(value)==1); json_object_put(value);
  value=la_session_remove(root,index,wid,id,NULL,&e); assert(value); json_object_put(value);
  sqlite3_close(index); assert(!nftw(root,cleanup,32,FTW_DEPTH|FTW_PHYS));
  puts("Lifecycle ownership, retention, no resurrection, safe deletion and five crash-frontier recoveries passed (CPU)."); return 0;
}
