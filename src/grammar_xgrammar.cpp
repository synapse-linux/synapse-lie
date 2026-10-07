/* SPDX-License-Identifier: MIT */
/* ABI adapter only: algorithms/compiler/matcher remain the original optional
 * Apache2 XGrammar library. C17 owns all public control, DFS and lifetimes. */
#include "grammar_backend.h"
#include <xgrammar/xgrammar.h>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <utility>
#include <variant>
namespace {
struct Compiler {
    xgrammar::TokenizerInfo info;
    xgrammar::GrammarCompiler compiler;
    explicit Compiler(xgrammar::TokenizerInfo v):info(std::move(v)),compiler(info,8,true,INT64_C(256)<<20){}
};
struct Matcher {
    xgrammar::CompiledGrammar compiled;
    xgrammar::GrammarMatcher matcher;
    explicit Matcher(xgrammar::CompiledGrammar v):compiled(std::move(v)),matcher(compiled){}
};
static xgrammar::CompiledGrammar compile(Compiler *owner,lie_grammar_kind kind,const char *text,size_t bytes) {
    auto &compiler=owner->compiler;
    if(kind==LIE_GRAMMAR_JSON)return compiler.CompileJSONSchema("{\"type\": \"object\"}",true,std::nullopt,std::nullopt,true,32);
    std::string source(text,bytes);
    if(kind==LIE_GRAMMAR_JSON_SCHEMA)return compiler.CompileJSONSchema(source,true,std::nullopt,std::nullopt,true,32);
    if(kind==LIE_GRAMMAR_REGEX)return compiler.CompileRegex(source);
    return compiler.CompileGrammar(source); /* choice has original root alternatives */
}
static bool blank(char c) {return c==' ' || c=='\t' || c=='\r' || c=='\n';}
/* Original _message: first trimmed line, strip optional timestamp/source/line
 * prefix. Keep diagnostics locale-neutral without allocating while catching. */
static void diagnostic(lie_error *e,const char *message) {
    if(!e)return;const char *first=message;while(*first && blank(*first))++first;
    const char *last=first;while(*last && *last!='\n' && *last!='\r')++last;
    while(last>first && blank(last[-1]))--last;
    if(first<last && *first=='[') {
        const char *close=first;while(close<last && *close!=']')++close;
        if(close<last){const char *at=close+1;while(at<last && blank(*at))++at;const char *token=at;
            while(token<last && !blank(*token))++token;const char *cut=nullptr;
            for(const char *p=at;p<token;++p)if(*p==':') {
                const char *digits=p+1;while(digits<token && *digits>='0' && *digits<='9')++digits;
                if(p>at && digits>p+1 && digits<token && *digits==':')cut=digits+1;
            }
            if(cut){first=cut;while(first<last && blank(*first))++first;}
        }
    }
    size_t n=(size_t)(last-first);if(n>200)n=200;
    std::snprintf(e->message,sizeof(e->message),"Original XGrammar: %.*s",(int)n,first);
}
template<class F>lie_status protect(F f,lie_error *e,lie_status failure=LIE_BACKEND_FAILED) {
    try {f();return LIE_OK;}
    catch(const std::bad_alloc &){if(e)std::snprintf(e->message,sizeof(e->message),"Original XGrammar allocation failed");return LIE_RESOURCE_LIMIT;}
    catch(const std::exception &x){diagnostic(e,x.what());return failure;}
    catch(...){if(e)std::snprintf(e->message,sizeof(e->message),"Original XGrammar raised an unknown exception");return failure;}
}
}
extern "C" lie_status lie_xgrammar_compiler_create(const char *json,size_t bytes,uint32_t vocabulary,void **out,lie_error *e) {
    return protect([&]{
        auto value=xgrammar::TokenizerInfo::DeserializeJSON(std::string(json,bytes));
        if(std::holds_alternative<xgrammar::SerializationError>(value)) {
            std::visit([](const auto &error){throw std::runtime_error(error.what());},std::get<xgrammar::SerializationError>(value));
        }
        auto info=std::get<xgrammar::TokenizerInfo>(std::move(value));
        if(info.GetVocabSize()!=(int)vocabulary)throw std::runtime_error("TokenizerInfo differs from logits vocabulary");
        *out=new Compiler(std::move(info));
    },e,LIE_INVALID);
}
extern "C" lie_status lie_xgrammar_compile(void *owner,lie_grammar_kind kind,const char *text,size_t bytes,void **out,uint64_t *estimate,lie_error *e) {
    return protect([&]{auto compiled=compile((Compiler *)owner,kind,text,bytes);
        uint64_t size=compiled.MemorySizeBytes();auto matcher=new Matcher(std::move(compiled));*estimate=size;*out=matcher;
    },e,LIE_INVALID);
}
extern "C" lie_status lie_xgrammar_validate(void *owner,lie_grammar_kind kind,const char *text,size_t bytes,lie_error *e) {
    return protect([&]{(void)compile((Compiler *)owner,kind,text,bytes);},e,LIE_INVALID);
}
extern "C" lie_status lie_xgrammar_cache(void *owner,uint64_t *out,lie_error *e) {
    return protect([&]{int64_t size=((Compiler *)owner)->compiler.GetCacheSizeBytes();if(size<0)throw std::runtime_error("Negative grammar cache estimate");*out=(uint64_t)size;},e);
}
extern "C" lie_status lie_xgrammar_stops(void *owner,const int32_t *ids,uint32_t n,lie_error *e) {
    return protect([&]{const auto &stops=((Compiler *)owner)->info.GetStopTokenIds();
        if(stops.size()!=n)throw std::runtime_error("TokenizerInfo stop token IDs differ from checkpoint");
        for(uint32_t i=0;i<n;++i)if(stops[i]!=ids[i])throw std::runtime_error("TokenizerInfo stop token IDs differ from checkpoint");
    },e,LIE_INVALID);
}
extern "C" lie_status lie_xgrammar_compiler_close(void **at,lie_error *e) {return protect([&]{delete (Compiler *)*at;*at=nullptr;},e);}
extern "C" lie_status lie_xgrammar_terminated(void *owner,uint32_t *out,lie_error *e) {return protect([&]{*out=((Matcher *)owner)->matcher.IsTerminated();},e);}
extern "C" lie_status lie_xgrammar_accept(void *owner,int32_t token,uint32_t *out,lie_error *e) {return protect([&]{*out=((Matcher *)owner)->matcher.AcceptToken(token);},e);}
extern "C" lie_status lie_xgrammar_rollback(void *owner,lie_error *e) {return protect([&]{((Matcher *)owner)->matcher.Rollback(1);},e);}
extern "C" lie_status lie_xgrammar_fill(void *owner,int32_t *bits,uint32_t rows,uint32_t words,uint32_t row,lie_error *e) {
    return protect([&]{int64_t shape[2]={(int64_t)rows,(int64_t)words};DLTensor tensor={};
        tensor.data=bits;tensor.device={kDLCPU,0};tensor.ndim=2;tensor.dtype={kDLInt,32,1};tensor.shape=shape;
        /* The reference ignores need_apply. All filled rows stay present,
         * including an all-true mask. No batch/traverse/jump shortcut. */
        ((Matcher *)owner)->matcher.FillNextTokenBitmask(&tensor,(int)row);
    },e);
}
extern "C" lie_status lie_xgrammar_matcher_close(void **at,lie_error *e) {return protect([&]{delete (Matcher *)*at;*at=nullptr;},e);}
