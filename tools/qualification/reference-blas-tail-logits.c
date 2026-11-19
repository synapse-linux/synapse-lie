/* SPDX-License-Identifier: MIT */
/* Private fixed-prefix observer. No graph callback or neural arithmetic here. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include "llama.h"
#include "reference_blas_rows.h"
#if defined(LIE_QUAL_LAYER0_TRACE) || defined(LIE_QUAL_REFERENCE_HC_PRECISION) || defined(LIE_QUAL_ACTIVATION_TRACE)
#error "BLAS row observation must preserve complete reference graph submission"
#endif
static int32_t observed_decode(struct llama_context *, struct llama_batch);
static struct llama_context *observed_context(struct llama_model *, struct llama_context_params);
#define llama_decode observed_decode
#define llama_init_from_model observed_context
#define main original_reference_main
/* glibc's GNU feature profile may predefine the newer POSIX revision. */
#undef _POSIX_C_SOURCE
#include "reference-prefix-logits.c"
#undef main
#undef llama_init_from_model
#undef llama_decode

static lie_qual_blas_rows observer;
static const char *output_path;
static int output_dir=-1;
static json_object *artifacts;
static uint32_t next_position, forwards;
static bool callback_absent, observation_attempted;
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
static json_object *batches;
static bool all_batches_complete=true;
/* All token rows in the first five layers; count the full 95-call graph. */
enum { PREFIX_CALLS=10 };
#endif

typedef int32_t (*sgemm_fn)(void *,int32_t,int32_t,int32_t,int32_t,int32_t,
    const float *,const float *,int32_t,const float *,int32_t,const float *,float *,int32_t);
typedef int32_t (*stream_fn)(void *,void **);
typedef int32_t (*capture_fn)(void *,int32_t *);
typedef int32_t (*copy_fn)(void *,const void *,size_t,int32_t,void *);
typedef int32_t (*drain_fn)(void *);
_Static_assert(sizeof(sgemm_fn)==sizeof(void *) && sizeof(int32_t)==sizeof(int),"HIP LP64 ABI");
static stream_fn get_stream;
static capture_fn stream_capturing;
static copy_fn copy_async;
static drain_fn stream_drain;

static int32_t original_sgemm(void *opaque,const lie_qual_sgemm_call *c) {
    sgemm_fn fn=NULL; memcpy(&fn,&opaque,sizeof(fn));
    return fn?fn(c->handle,c->trans_a,c->trans_b,c->m,c->n,c->k,c->alpha,
        c->a,c->lda,c->b,c->ldb,c->beta,c->c,c->ldc):1;
}
int32_t hipblasSgemm(void *handle,int32_t ta,int32_t tb,int32_t m,int32_t n,int32_t k,
        const float *alpha,const float *a,int32_t lda,const float *b,int32_t ldb,
        const float *beta,float *c,int32_t ldc) {
    lie_qual_sgemm_call call={handle,ta,tb,m,n,k,alpha,a,lda,b,ldb,beta,c,ldc};
    return lie_qual_blas_rows_sgemm(&observer,original_sgemm,
        dlsym(RTLD_NEXT,"hipblasSgemm"),&call);
}
static int32_t stream(void *ctx,void *handle,void **out) {
    (void)ctx; return get_stream?get_stream(handle,out):1;
}
static int32_t capturing(void *ctx,void *s,int32_t *out) {
    (void)ctx; return stream_capturing?stream_capturing(s,out):1;
}
static int32_t copy(void *ctx,void *dst,const void *src,size_t n,void *s) {
    (void)ctx; return copy_async?copy_async(dst,src,n,2,s):1; /* hipMemcpyDeviceToHost */
}
static int32_t drain(void *ctx,void *s) {
    (void)ctx; return stream_drain?stream_drain(s):1;
}
static bool write_blas_row(void *ctx,unsigned ordinal,unsigned role,const void *data,size_t bytes) {
    (void)ctx; char name[64],hash[65];
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
    const size_t width=(role?320u:10240u)*sizeof(float);
    const size_t rows=observer.row_count, size=rows*65;
    if (ordinal>=PREFIX_CALLS || role>1 || !rows || rows>CHUNK || bytes!=rows*width)
        return false;
    /* Hash the original F32 encodings, without changing their values or
     * reconstructing neural arithmetic on the host. One SHA256 per row. */
    char *text=malloc(size+1);
    if (!text) return false;
    bool ok=!interrupted && lie_qual_blas_rows_hash(data,bytes,(uint32_t)rows,
        width,text,size,digest);
    int n=snprintf(name,sizeof name,"hc-%05u-%02u-%s.sha256rows",
        observer.batch_start,ordinal,role?"output":"input");
    ok=ok && n>0 && (size_t)n<sizeof name && digest(text,size,hash);
    int fd=ok?openat(output_dir,name,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600):-1;
    size_t at=0;
    while (fd>=0 && at<size && !interrupted) {
        ssize_t written=write(fd,text+at,size-at);
        if (written<0 && errno==EINTR) continue;
        if (written<=0) break;
        at+=(size_t)written;
    }
    ok=ok && fd>=0 && at==size && !fsync(fd);
    if (fd>=0 && close(fd)) ok=false;
    free(text);
    if (!ok) return false;
#else
    if (ordinal>=95 || role>1 || bytes!=(role?320u:10240u)*sizeof(float)) return false;
    int n=snprintf(name,sizeof name,"hc-down-%02u-%s.f32",ordinal,role?"output":"input");
    if (n<0 || (size_t)n>=sizeof name || !write_values(output_dir,name,data,bytes/sizeof(float),hash))
        return false;
#endif
    json_object_object_add(artifacts,name,json_object_new_string(hash));
    return true;
}
static bool arm(void) {
    void *symbol;
#define LOAD(name, fn) do { symbol=dlsym(RTLD_DEFAULT,name); memcpy(&(fn),&symbol,sizeof(fn)); if (!(fn)) return false; } while (0)
    LOAD("hipblasGetStream",get_stream);
    LOAD("hipStreamIsCapturing",stream_capturing);
    LOAD("hipMemcpyAsync",copy_async);
    LOAD("hipStreamSynchronize",stream_drain);
#undef LOAD
    if (output_dir<0) {
        output_dir=open(output_path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
        struct stat st;
        if (output_dir<0 || fstat(output_dir,&st) || st.st_uid!=geteuid() || (st.st_mode&0777)!=0700)
            return false;
        artifacts=json_object_new_object();
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
        batches=json_object_new_array();
        if (!batches) return false;
#endif
    }
    lie_qual_blas_rows_ops ops={stream,capturing,copy,drain,write_blas_row,NULL};
    /* 47 complete layers plus the final attention HC. The last FFN HC and
     * vocabulary HC follow get_rows and each process one gathered row. */
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
    const uint32_t rows=next_position==30720?464:2048;
    return artifacts && lie_qual_blas_rows_begin_range(&observer,next_position,rows,
        next_position,rows,95,0,PREFIX_CALLS,&ops);
#else
    return artifacts && lie_qual_blas_rows_begin(&observer,30720,464,31183,95,&ops);
#endif
}
static struct llama_context *observed_context(struct llama_model *model,struct llama_context_params params) {
    callback_absent=params.cb_eval==NULL && params.cb_eval_user_data==NULL;
    return callback_absent?llama_init_from_model(model,params):NULL;
}
static int32_t observed_decode(struct llama_context *ctx,struct llama_batch batch) {
    const bool tail=next_position==30720;
    const int32_t rows=tail?464:2048;
    if (!callback_absent || next_position>30720 || batch.n_tokens!=rows || !batch.pos)
        return 1;
    for (int32_t i=0;i<rows;++i) if (batch.pos[i]!=(llama_pos)(next_position+(uint32_t)i)) return 1;
    const bool observe=
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
        true;
#else
        tail;
#endif
    if (observe) {
        observation_attempted=true;
        if (!arm()) return 1;
    }
    ++forwards;
    const int32_t actual=llama_decode(ctx,batch);
    next_position+=(uint32_t)rows;
    if (observe) {
        bool finished=lie_qual_blas_rows_finish(&observer);
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
        json_object *b=json_object_new_object();
        if (!b) return actual?actual:1;
        json_object_object_add(b,"start",json_object_new_uint64(observer.batch_start));
        json_object_object_add(b,"rows",json_object_new_uint64(observer.batch_rows));
        json_object_object_add(b,"calls",json_object_new_uint64(observer.hits));
        json_object_object_add(b,"records",json_object_new_uint64(observer.records));
        json_object_object_add(b,"complete",json_object_new_boolean(finished));
        json_object_object_add(b,"original_BLAS_status",json_object_new_int(observer.original_status));
        json_object_array_add(batches,b);
        all_batches_complete=all_batches_complete && finished && !actual;
        /* The scratch is not reusable while an asynchronous copy is pending. */
        if (!lie_qual_blas_rows_destroy(&observer)) return actual?actual:1;
#endif
        if (actual) return actual;
        if (!finished) return 1;
    }
    return actual;
}
static bool write_receipt(int original) {
    if (output_dir<0) return false;
    json_object *j=json_object_new_object();
    if (!j) return false;
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
    json_object_object_add(j,"complete",json_object_new_boolean(all_batches_complete &&
        forwards==16 && next_position==31184 && batches && json_object_array_length(batches)==16));
    json_object_object_add(j,"format",json_object_new_string("sha256-per-F32-row-v1"));
    json_object_object_add(j,"selected_call_start",json_object_new_int(0));
    json_object_object_add(j,"selected_call_count",json_object_new_int(PREFIX_CALLS));
    json_object_object_add(j,"physical_rows",json_object_new_int(31184));
    json_object_object_add(j,"batches",batches?json_object_get(batches):json_object_new_array());
#else
    json_object_object_add(j,"complete",json_object_new_boolean(observer.complete && !observer.failed));
    json_object_object_add(j,"position",json_object_new_uint64(31183));
    json_object_object_add(j,"batch_rows",json_object_new_uint64(464));
    json_object_object_add(j,"calls",json_object_new_uint64(observer.hits));
    json_object_object_add(j,"records",json_object_new_uint64(observer.records));
    json_object_object_add(j,"last_BLAS_status",json_object_new_int(observer.original_status));
#endif
    json_object_object_add(j,"graph_callback_absent",json_object_new_boolean(callback_absent));
    json_object_object_add(j,"forward_calls",json_object_new_uint64(forwards));
    json_object_object_add(j,"original_client_exit",json_object_new_int(original));
    json_object_object_add(j,"artifacts",artifacts?json_object_get(artifacts):json_object_new_object());
    const char *text=json_object_to_json_string_ext(j,JSON_C_TO_STRING_PLAIN);
    int fd=openat(output_dir,"blas-rows.json",O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    bool ok=fd>=0 && text && dprintf(fd,"%s\n",text)>0 && !fsync(fd);
    if (fd>=0 && close(fd)) ok=false;
    json_object_put(j); return ok;
}
int main(int argc,char **argv) {
    const bool check_only=argc==4 && !strcmp(argv[1],"--check-input");
    if (!check_only && argc!=5) return original_reference_main(argc,argv);
    json_object *input=read_case(argv[2],argv[3]), *p=NULL,*f=NULL;
    bool valid=input && json_object_object_get_ex(input,"prompt_ids",&p) &&
        json_object_is_type(p,json_type_array) && json_object_array_length(p)==31184 &&
        json_object_object_get_ex(input,"prefix_ids",&f) &&
        json_object_is_type(f,json_type_array) && json_object_array_length(f)==0;
    json_object_put(input);
    const char *precision=getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (!valid || (!check_only && (!precision || strcmp(precision,"f32")))) {
        fputs("Fixed prompt-tail case and F32 BLAS required\n",stderr); return 2;
    }
    if (!check_only) output_path=argv[4];
    const int original=original_reference_main(argc,argv);
    if (check_only) return original;
    bool ok=original==0 && forwards==16 &&
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
        all_batches_complete && next_position==31184;
#else
        observer.complete && !observer.failed;
#endif
    if (observation_attempted && !write_receipt(original)) ok=false;
    if (observer.armed) (void)lie_qual_blas_rows_finish(&observer);
    if (!lie_qual_blas_rows_retire(&observer) || !lie_qual_blas_rows_destroy(&observer)) ok=false;
    if (output_dir>=0 && close(output_dir)) ok=false;
    if (artifacts) json_object_put(artifacts);
#ifdef LIE_QUAL_BLAS_PREFIX_HASHES
    if (batches) json_object_put(batches);
#endif
    return original?original:(ok?0:1);
}
