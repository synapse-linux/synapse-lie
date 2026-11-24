/* SPDX-License-Identifier: MIT */
#include "../tools/qualification/qwen_f32_stack_oracle.h"
#include <stdio.h>
#include <string.h>

#define CHECK(x) do {if (!(x)) { \
    fprintf(stderr,"F32 fixture oracle failed at line %d: %s\n",__LINE__,#x); \
    return 1; }} while (0)

/* Deliberately incorrect backend-input transform, for the finite normal
 * input range generated here. Round mantissas to binary16 precision with
 * ties to even; this is not a general F16 codec or product implementation. */
static bool reduced_input(float value,float *out) {
    if(!isfinite(value)||(value!=0.0f&&
       (fabsf(value)<0x1p-14f||fabsf(value)>2.0f)))return false;
    uint32_t bits;memcpy(&bits,&value,sizeof(bits));
    bits=(bits+UINT32_C(0xfff)+((bits>>13)&1u))&UINT32_C(0xffffe000);
    memcpy(out,&bits,sizeof(bits));return true;
}

int main(void) {
    /* Deliberately asymmetric dimensions, signs, row ordering and small F32
     * coefficients that become zero in F16. No GPU or original model data. */
    enum {M=3,K=7,T=35};
    float weights[M*K], input[T*K], actual[T*M];
    double reference[T*M];
    for (unsigned i=0;i<M*K;++i)
        weights[i]=(float)((int)(i*17%31)-15)*0x1p-6f;
    weights[0]=0x1p-30f;weights[K]=-0x1p-29f;
    lie_qual_f32_stack_errors summary;
    CHECK(!lie_qual_f32_stack_geometry(0,K,T));
    CHECK(!lie_qual_f32_stack_geometry(M,2561,T));
    CHECK(!lie_qual_f32_stack_geometry(M,K,2049));
    CHECK(!lie_qual_f32_stack_input(NULL,M,K,T,0));
    CHECK(!lie_qual_f32_stack_input(input,M,K,T,3));
    for (unsigned rows=1;rows<=T;++rows) {
        for (unsigned epoch=0;epoch<3;++epoch) {
            CHECK(lie_qual_f32_stack_input(input,M,K,rows,epoch));
            /* Independent direct dot loop, without the oracle's sparse
             * shortcuts or coefficient indexing. */
            for (unsigned t=0;t<rows;++t)
                for (unsigned m=0;m<M;++m) {
                    double sum=0;
                    for (unsigned k=0;k<K;++k)
                        sum+=(double)weights[m*K+k]*input[t*K+k];
                    actual[t*M+m]=(float)sum;
                }
            CHECK(lie_qual_f32_stack_check(weights,input,actual,M,K,rows,epoch,
                                           reference,&summary));
            CHECK(summary.outputs==rows*M && summary.mismatches==0);
            CHECK(summary.exact_basis_checks==(epoch==1?0u:rows*M));
            unsigned tail=rows*M-1;
            float saved=actual[tail];actual[tail]+=1.0f;
            CHECK(!lie_qual_f32_stack_check(weights,input,actual,M,K,rows,epoch,
                                            NULL,&summary));
            CHECK(summary.mismatches>0);actual[tail]=NAN;
            CHECK(!lie_qual_f32_stack_check(weights,input,actual,M,K,rows,epoch,
                                            NULL,&summary));
            CHECK(summary.nonfinite==1);actual[tail]=saved;
            input[rows*K-1]+=1.0f;
            CHECK(!lie_qual_f32_stack_check(weights,input,actual,M,K,rows,epoch,
                                            NULL,&summary));
        }
    }
    CHECK(lie_qual_f32_stack_input(input,M,K,1,0));
    for (unsigned m=0;m<M;++m)actual[m]=weights[m*K];
    CHECK(lie_qual_f32_stack_check(weights,input,actual,M,K,1,0,NULL,&summary));
    actual[0]=0.0f; /* A narrowed-parent oracle must fail here. */
    CHECK(!lie_qual_f32_stack_check(weights,input,actual,M,K,1,0,NULL,&summary));
    CHECK(summary.mismatches==1);
    weights[2]=NAN;
    CHECK(!lie_qual_f32_stack_check(weights,input,actual,M,K,1,0,NULL,&summary));
    bool covered[2560]={false};
    for (unsigned epoch=0;epoch<=2;epoch+=2)
        for (unsigned row=0;row<2048;++row)
            covered[lie_qual_f32_stack_column(row,2560,epoch)]=true;
    for (unsigned k=0;k<2560;++k)CHECK(covered[k]);
    CHECK(lie_qual_f32_stack_input(input,M,K,1,1));
    weights[2]=0.125f; /* Restore the earlier nonfinite refusal operand. */
    float narrowed[K];size_t changed=0;
    for(unsigned k=0;k<K;++k){
        CHECK(reduced_input(input[k],&narrowed[k]));
        changed+=narrowed[k]!=input[k];
    }
    for(unsigned m=0;m<M;++m){
        double sum=0;
        for(unsigned k=0;k<K;++k)sum+=(double)weights[m*K+k]*narrowed[k];
        actual[m]=(float)sum;
    }
    bool narrowed_accepted=lie_qual_f32_stack_check(weights,input,actual,M,K,1,1,NULL,&summary);
    printf("{\"deliberate_F16_input_transform\":true,\"changed_input_values\":%zu,"
           "\"checker_accepted_wrong_input_precision\":%s}\n",changed,narrowed_accepted?"true":"false");
    CHECK(!narrowed_accepted);
    CHECK(changed>0);
    puts("F32 stack oracle: asymmetric full outputs, small/large row paths, NaN, changed input, weight underflow, activation precision and complete K coverage verified; CPU fixture only");
    return 0;
}
