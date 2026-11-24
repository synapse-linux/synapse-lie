/* SPDX-License-Identifier: MIT */
/* Compile the actual qualification client. Only its file/argument helpers are
 * used; the uncalled GPU main/body sections are discarded at link time.
 * There are no fake HIP/vendor functions and no device execution. */
#define main lie_qual_unexecuted_GPU_main
#include "../tools/qualification/qwen_f32_stack_gpu.c"
#undef main

#define CHECK(x) do {if (!(x)) { \
    fprintf(stderr,"F32 client host fixture failed at %d: %s\n",__LINE__,#x); \
    return 1; }} while(0)

static bool write_file(const char *path,const void *data,size_t bytes) {
    FILE *file=fopen(path,"wb");if(!file)return false;
    bool ok=fwrite(data,1,bytes,file)==bytes;
    return fclose(file)==0&&ok;
}

int main(void) {
    uint32_t parsed=999;
    const char *allowed[]={"1","2","4","8","9","16","32","2048","0002"};
    for(size_t i=0;i<sizeof(allowed)/sizeof(*allowed);++i)
        CHECK(allowed_rows(allowed[i],&parsed)&&parsed>0&&parsed<=2048);
    const char *invalid[]={"","0","3","31","2049","-1","+2"," 2","2 ",
        "2.0","2x","18446744073709551616","999999999999999999999999999999999999"};
    CHECK(!allowed_rows(NULL,&parsed));
    for(size_t i=0;i<sizeof(invalid)/sizeof(*invalid);++i){
        parsed=999;CHECK(!allowed_rows(invalid[i],&parsed)&&parsed==999);
    }
    char root[]="/tmp/lie-f32-client-XXXXXX";
    CHECK(mkdtemp(root));char path[256],link[256],prefix[256],output[320];
    CHECK(snprintf(path,sizeof(path),"%s/weights.bin",root)>0);
    CHECK(snprintf(link,sizeof(link),"%s/weights-link.bin",root)>0);
    CHECK(snprintf(prefix,sizeof(prefix),"%s/output",root)>0);
    CHECK(snprintf(output,sizeof(output),"%s-epoch0-check.f32",prefix)>0);
    float values[]={1.0f,0x1p-30f,-2.0f};
    CHECK(read_weights(path,3)==NULL);
    CHECK(read_weights(root,3)==NULL); /* Regular files only. */
    CHECK(write_file(path,values,sizeof(values)));
    float *got=read_weights(path,3);CHECK(got);
    CHECK(memcmp(got,values,sizeof(values))==0);
    for(size_t i=3;i<3+TAIL_BYTES/sizeof(float);++i)CHECK(got[i]==0.0f);
    free(got);
    CHECK(read_weights(path,2)==NULL); /* No trailing data. */
    CHECK(read_weights(path,4)==NULL); /* No short read. */
    CHECK(symlink(path,link)==0&&read_weights(link,3)==NULL);
    values[1]=NAN;CHECK(write_file(path,values,sizeof(values)));
    CHECK(read_weights(path,3)==NULL);
    values[1]=INFINITY;CHECK(write_file(path,values,sizeof(values)));
    CHECK(read_weights(path,3)==NULL);
    values[1]=0x1p-30f;
    CHECK(save_array(prefix,0,"check.f32",values,3,sizeof(float)));
    CHECK(!save_array(prefix,0,"check.f32",values,3,sizeof(float)));
    got=read_weights(output,3);CHECK(got);
    CHECK(memcmp(got,values,sizeof(values))==0);free(got);
    char long_prefix[4100];memset(long_prefix,'a',sizeof(long_prefix)-1);
    long_prefix[sizeof(long_prefix)-1]=0;
    CHECK(!save_array(long_prefix,0,"check.f32",values,3,sizeof(float)));
    CHECK(unlink(output)==0&&unlink(link)==0&&unlink(path)==0&&rmdir(root)==0);
    puts("Actual F32 qualification client file/argument helpers: finite exact-sized input, padded bytes, symlink/type/extent refusal and no-overwrite output verified; no GPU calls");
    return 0;
}
