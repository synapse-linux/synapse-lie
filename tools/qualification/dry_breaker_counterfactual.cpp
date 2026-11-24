// SPDX-License-Identifier: MIT
// CPU sampler/metadata analysis over saved GPU logits; NOT a model forward.
// The history extensions are synthetic. No sampled text or quality score.
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "lie/dry.h"
#include "lie/sampling.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <json-c/json.h>
namespace {
constexpr std::size_t vocab=248320;
void require(bool x){if(!x)throw std::runtime_error("Counterfactual input or sampler check failed");}
struct File {
    int fd;
    ~File(){if(fd>=0)(void)close(fd);}
    bool finish(){int current=fd;fd=-1;return close(current)==0;}
};
template<class T> std::vector<T> read(const char *path,std::size_t count){
    File file{open(path,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK)};require(file.fd>=0);
    struct stat st{};bool valid=!fstat(file.fd,&st)&&S_ISREG(st.st_mode)&&st.st_size==static_cast<off_t>(count*sizeof(T));
    std::vector<T> values(valid?count:0);std::size_t at=0;
    while(valid&&at<count*sizeof(T)){
        auto n=::read(file.fd,reinterpret_cast<char*>(values.data())+at,count*sizeof(T)-at);
        if(n<0&&errno==EINTR)continue;
        if(n<=0){valid=false;break;}at+=static_cast<std::size_t>(n);
    }
    if(!file.finish())valid=false;
    require(valid);return values;
}
struct Tokenizer {
    gufo::tokenization::QwenTokenizer *value;
    std::string piece;
    static int text(void *ctx,uint32_t token,const char **out,std::size_t *bytes){
        try{
            auto &t=*static_cast<Tokenizer*>(ctx);t.piece=t.value->DecodeTokenCopy(token);
            if(t.piece.size()>1024*1024)return -1;
            *out=t.piece.data();*bytes=t.piece.size();return 0;
        }catch(...){return -1;}
    }
    static int tail(void *ctx,const char *text,std::size_t bytes,uint32_t *out,std::size_t cap,std::size_t *count){
        try{
            auto &t=*static_cast<Tokenizer*>(ctx);
            auto tokens=t.value->Encode(std::string_view(text,bytes),{false,false,false});
            *count=std::min(cap,tokens.size());std::copy_n(tokens.data(),*count,out);return 0;
        }catch(...){return -1;}
    }
};
struct Dry {
    lie_dry_state *value=nullptr;std::size_t records=0;
    Dry(Tokenizer &tokenizer,const std::vector<uint32_t>& history,bool quotes){
        const char *all[]={"\n",":","\"","*"},*without[]={"\n",":","*"};
        lie_dry_breaker *raw=nullptr;
        require(lie_dry_compile_breakers(vocab,quotes?all:without,quotes?4:3,
            Tokenizer::text,Tokenizer::tail,&tokenizer,32u*1024*1024,&raw,&records)==LIE_DRY_OK);
        std::unique_ptr<lie_dry_breaker,decltype(&lie_dry_breakers_free)> owned(raw,lie_dry_breakers_free);
        lie_dry_options options;lie_dry_options_init(&options);options.multiplier=1;
        require(lie_dry_create(&options,vocab,raw,records,64u*1024*1024,&value)==LIE_DRY_OK);
        if(lie_dry_reset(value,history.data(),history.size())!=LIE_DRY_OK){lie_dry_destroy(value);value=nullptr;require(false);}
    }
    ~Dry(){lie_dry_destroy(value);}
    Dry(const Dry&)=delete;
};
struct Distribution {
    lie_sampling_workspace workspace{};std::size_t count=0;
    Distribution(const std::vector<float>& logits,lie_dry_state *dry){
        workspace.grow=+[](void*,std::size_t n,lie_sampling_probability **p,std::size_t *cap)->int{
            if(n>vocab)return 1;
            void *next=std::realloc(*p,n*sizeof(**p));if(!next)return 1;
            *p=static_cast<lie_sampling_probability*>(next);*cap=n;return 0;
        };
        lie_sampling_options options;lie_sampling_options_init(&options);
        options.temperature=1;options.top_k=20;options.top_p=.95f;
        lie_sampling_row row{};row.logits=logits.data();row.count=logits.size();row.dry=dry;
        if(lie_sampling_build(&row,&options,&workspace,&count)!=LIE_SAMPLING_OK){std::free(workspace.entries);workspace.entries=nullptr;require(false);}
    }
    ~Distribution(){std::free(workspace.entries);}
    Distribution(const Distribution&)=delete;
    double probability(uint32_t token)const{
        double total=0;for(std::size_t i=0;i<count;++i)if(workspace.entries[i].token==token)total+=workspace.entries[i].value;return total;
    }
    uint32_t best()const{
        require(count>0);auto best=workspace.entries[0];
        for(std::size_t i=1;i<count;++i)if(workspace.entries[i].value>best.value)best=workspace.entries[i];
        return best.token;
    }
};
double difference(const Distribution&a,const Distribution&b){
    double sum=0;
    for(std::size_t i=0;i<a.count;++i){auto x=a.workspace.entries[i];sum+=std::abs(x.value-b.probability(x.token));}
    for(std::size_t i=0;i<b.count;++i){auto x=b.workspace.entries[i];if(a.probability(x.token)==0)sum+=x.value;}
    return sum;
}
void number(json_object *j,const char *key,double value){require(std::isfinite(value));json_object_object_add(j,key,json_object_new_double(value));}
void flag(json_object*j,const char*k,bool x){json_object_object_add(j,k,json_object_new_boolean(x));}
void integer(json_object*j,const char*k,std::size_t n){json_object_object_add(j,k,json_object_new_uint64(n));}
}
int main(int argc,char **argv){
    if(argc!=5)return 2;
    umask(077);
    try{
        struct stat st{};require(!lstat(argv[1],&st)&&S_ISREG(st.st_mode)&&st.st_size==10933476);
        auto logits=read<float>(argv[2],vocab);auto history=read<uint32_t>(argv[3],64);
        require(std::all_of(logits.begin(),logits.end(),[](float x){return std::isfinite(x);}));
        require(std::all_of(history.begin(),history.end(),[](uint32_t x){return x<vocab;}));
        std::string error;auto gguf=gufo::core::GgufReader::OpenFile(argv[1],&error);require(gguf!=nullptr);
        auto tokenizer=gufo::tokenization::QwenTokenizer::CreateFromGguf(*gguf,&error);
        require(tokenizer&&tokenizer->GetVocabSize()==vocab);Tokenizer words{tokenizer.get(),{}};
        Dry original(words,history,true),candidate(words,history,false);
        std::unique_ptr<json_object,decltype(&json_object_put)> result(json_object_new_object(),json_object_put);
        require(result!=nullptr);auto *root=result.get(),*rows=json_object_new_array();require(rows!=nullptr);
        json_object_object_add(root,"steps",rows);flag(root,"CPU_sampler_only",true);flag(root,"GPU_used",false);
        flag(root,"neural_forward",false);flag(root,"quality_qualified",false);flag(root,"RNG_drawn",false);
        integer(root,"original_breaker_records",original.records);integer(root,"no_quote_breaker_records",candidate.records);
        Distribution initial(logits,original.value);uint32_t observed=initial.best();
        flag(root,"original_dominant_piece_contains_quote",tokenizer->DecodeTokenCopy(observed).find('"')!=std::string::npos);
        number(root,"original_initial_dominant_probability",initial.probability(observed));
        std::size_t added=0;
        for(std::size_t step:std::array<std::size_t,8>{0,1,2,4,8,16,32,64}){
            while(added<step){require(lie_dry_accept(original.value,&observed,1)==LIE_DRY_OK&&lie_dry_accept(candidate.value,&observed,1)==LIE_DRY_OK);++added;}
            Distribution a(logits,original.value),b(logits,candidate.value);auto *row=json_object_new_object();require(row!=nullptr);
            integer(row,"synthetic_identical_history_extensions",step);
            number(row,"original_dominant_probability",a.probability(observed));
            number(row,"no_quote_dominant_probability",b.probability(observed));
            integer(row,"original_support",a.count);integer(row,"no_quote_support",b.count);
            number(row,"distribution_L1",difference(a,b));
            flag(row,"same_selected_maximum",a.best()==b.best());
            lie_dry_prepare(original.value);lie_dry_prepare(candidate.value);
            number(row,"original_adjusted_dominant_logit",lie_dry_adjust(original.value,observed,logits[observed]));
            float adjusted=lie_dry_adjust(candidate.value,observed,logits[observed]);
            if(std::isfinite(adjusted))number(row,"no_quote_adjusted_dominant_logit",adjusted);
            else json_object_object_add(row,"no_quote_adjusted_dominant_logit",nullptr);
            json_object_array_add(rows,row);
        }
        const char *text=json_object_to_json_string_ext(root,JSON_C_TO_STRING_PRETTY);std::size_t n=std::strlen(text);
        File file{open(argv[4],O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW|O_CLOEXEC,0600)};require(file.fd>=0);bool ok=true;
        for(std::size_t at=0;at<n;){auto bytes=write(file.fd,text+at,n-at);if(bytes<0&&errno==EINTR)continue;if(bytes<=0){ok=false;break;}at+=static_cast<std::size_t>(bytes);}
        if(!file.finish())ok=false;
        require(ok);
        std::puts("{\"passed\":true,\"CPU_sampler_only\":true,\"GPU_or_model_forward\":false,\"quality_qualified\":false}");return 0;
    }catch(...){std::fputs("Saved-row DRY counterfactual refused\n",stderr);return 1;}
}
