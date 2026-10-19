/* SPDX-License-Identifier: MIT */
/* Qwen text rendering port from independently pinned official Gufo
 * f783fedb9bea2ec7de941f6da4e02f4a4596b29e, src/models/qwen/chat_template.cpp.
 * Retained notices: third_party/gufo-NOTICE and third_party/gufo-LICENSE.
 * LIE owns bounded formatting, correlation and strict-tool guidance in C17. */
#include "lie/qwen_chat.h"
#include "lie/chat_history.h"
#include "lie/json_value.h"
#include "lie/tool_arguments.h"
#include <limits.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char guide[]=
    "For constrained function calls, use the JSON form "
    "<tool_call>{\"name\":\"function_name\",\"arguments\":{...}}</tool_call>. "
    "This replaces the XML function and parameter blocks described above. "
    "Arguments must satisfy the selected function's schema.";
const lie_tool_syntax *lie_qwen_tool_syntax(void) {
    static const lie_tool_syntax syntax = {
        LIE_TOOL_SYNTAX_ABI, sizeof(lie_tool_syntax), "<tool_call>", "</tool_call>",
        "\n<function=", ">\n", "</function>\n",
        "<parameter=", ">\n", "\n</parameter>\n", "</parameter>"
    };
    return &syntax;
}
static const char low_reasoning_instruction[] =
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration.";
static const char longest_reasoning_instruction[]=
    "Reasoning effort is set to xhigh. Please think carefully through the "
    "task, validate key assumptions, consider plausible alternatives, and "
    "prioritize correctness, consistency, and clarity in the final answer.";
static const char tool_suffix[]=
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the "
    "following format with NO suffix:\n\n<tool_call>\n"
    "<function=example_function_name>\n<parameter=example_parameter_1>\n"
    "value_1\n</parameter>\n<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\nthat can span\nmultiple "
    "lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner "
    "<function=...></function> block must be nested within "
    "<tool_call></tool_call> XML tags\n- Required parameters MUST be "
    "specified\n- You may provide optional reasoning for your function call "
    "in natural language BEFORE the function call, but NOT after\n- If "
    "there is no function call available, answer the question like normal "
    "with your current knowledge and do not tell the user about function "
    "calls\n</IMPORTANT>";
/* Current ICU/Python whitespace semantics, including ASCII information
 * separators. Compare exact UTF-8 encodings; malformed bytes remain unchanged. */
static const char *const wide_space[]={
    "\xc2\x85","\xc2\xa0","\xe1\x9a\x80",
    "\xe2\x80\x80","\xe2\x80\x81","\xe2\x80\x82",
    "\xe2\x80\x83","\xe2\x80\x84","\xe2\x80\x85",
    "\xe2\x80\x86","\xe2\x80\x87","\xe2\x80\x88",
    "\xe2\x80\x89","\xe2\x80\x8a","\xe2\x80\xa8",
    "\xe2\x80\xa9","\xe2\x80\xaf","\xe2\x81\x9f","\xe3\x80\x80"
};
typedef struct {const char *p;size_t n;} span;
typedef struct {
    char *p;size_t n,limit;bool valid;
    lie_prompt_span *spans;size_t span_count,span_capacity;
    size_t *image_offsets,image_count,image_capacity,vision_number;
    size_t stable_prefix_bytes;
} sink;
static bool ascii_space(unsigned char c){return (c>=9&&c<=13)||(c>=0x1c&&c<=0x20);}
static span strip(span s){
    for(;;){
        size_t n=0;
        if(s.n&&ascii_space((unsigned char)*s.p))n=1;
        else for(size_t i=0;i<sizeof(wide_space)/sizeof(*wide_space);++i){
            size_t k=strlen(wide_space[i]);
            if(k<=s.n&&!memcmp(s.p,wide_space[i],k)){n=k;break;}
        }
        if(!n)break;
        s.p+=n;s.n-=n;
    }
    for(;;){
        size_t n=0;
        if(s.n&&ascii_space((unsigned char)s.p[s.n-1]))n=1;
        else for(size_t i=0;i<sizeof(wide_space)/sizeof(*wide_space);++i){
            size_t k=strlen(wide_space[i]);
            if(k<=s.n&&!memcmp(s.p+s.n-k,wide_space[i],k)){n=k;break;}
        }
        if(!n)break;
        s.n-=n;
    }
    return s;
}
static void put(sink *s,const char *p,size_t n){
    if(!s->valid)return;
    if(n>s->limit-s->n){s->valid=false;return;}
    if(s->p&&n)memcpy(s->p+s->n,p,n);
    s->n+=n;
}
static void text(sink *s,const char *p){put(s,p,strlen(p));}
static void content_end(sink *s,size_t start){
    if(!s->valid||s->n==start)return;
    if(s->spans){
        if(s->span_count>=s->span_capacity){s->valid=false;return;}
        s->spans[s->span_count]=(lie_prompt_span){start,s->n-start};
    }
    ++s->span_count;
}
static void content(sink *s,const char *p,size_t n){
    const size_t start=s->n;put(s,p,n);content_end(s,start);
}
static size_t image_count_for(const lie_image_input *images,size_t count,size_t message){
    size_t found=0;
    for(size_t i=0;i<count;++i)found+=images[i].message_index==message;
    return found;
}
static void image_content(sink *s,const lie_chat_message *message,size_t message_index,
                          const lie_image_input *images,size_t image_count,bool vision_id){
    const size_t count=image_count_for(images,image_count,message_index);
    if(!count){span c=strip((span){message->content,message->bytes});content(s,c.p,c.n);return;}
    if(s->image_offsets&&count>s->image_capacity-s->image_count){s->valid=false;return;}
    if(message->bytes>SIZE_MAX-count*64u-1){s->valid=false;return;}
    char *rendered=malloc(message->bytes+count*64u+1);
    if(!rendered){s->valid=false;return;}
    size_t at=0,cursor=0,seen=0,offsets[LIE_VISION_MAX_IMAGES];
    for(size_t i=0;i<image_count;++i){
        if(images[i].message_index!=message_index)continue;
        const size_t point=images[i].text_offset;
        memcpy(rendered+at,message->content+cursor,point-cursor);at+=point-cursor;
        ++s->vision_number;
        if(vision_id){
            int n=snprintf(rendered+at,32,"Picture %zu: ",s->vision_number);
            if(n<0||n>=32){s->valid=false;break;}
            at+=(size_t)n;
        }
        const char start[]="<|vision_start|>";
        const char pad[]="<|image_pad|><|vision_end|>";
        memcpy(rendered+at,start,sizeof(start)-1);at+=sizeof(start)-1;
        offsets[seen++]=at;
        memcpy(rendered+at,pad,sizeof(pad)-1);at+=sizeof(pad)-1;
        cursor=point;
    }
    if(s->valid){
        memcpy(rendered+at,message->content+cursor,message->bytes-cursor);
        at+=message->bytes-cursor;
        span trimmed=strip((span){rendered,at});
        const size_t removed=(size_t)(trimmed.p-rendered),base=s->n;
        content(s,trimmed.p,trimmed.n);
        for(size_t i=0;s->valid&&i<count;++i){
            if(s->image_offsets)s->image_offsets[s->image_count+i]=base+offsets[i]-removed;
        }
        s->image_count+=count;
    }
    free(rendered);
}
static void spacing(sink *s,const char *p){
    bool quoted=false,escaped=false;
    for(;*p;++p){put(s,p,1);
        if(quoted){if(escaped)escaped=false;else if(*p=='\\')escaped=true;else if(*p=='"')quoted=false;}
        else if(*p=='"')quoted=true;
        else if(*p==':'||*p==',')text(s," ");
    }
}
static void json_string(sink *s,const char *p){
    text(s,"\"");
    for(;*p;++p){const char *replacement=NULL;
        switch(*p){case '"':replacement="\\\"";break;case '\\':replacement="\\\\";break;
        case '\b':replacement="\\b";break;case '\f':replacement="\\f";break;
        case '\n':replacement="\\n";break;case '\r':replacement="\\r";break;
        case '\t':replacement="\\t";break;default:break;}
        if(replacement)text(s,replacement);else put(s,p,1);
    }
    text(s,"\"");
}
static bool native_identifier(const char *p,size_t n){
    if(!n||n>128)return false;
    for(size_t i=0;i<n;++i){unsigned char c=(unsigned char)p[i];
        if(!((c>='a'&&c<='z')||(c>='A'&&c<='Z')||
             (c>='0'&&c<='9')||c=='_'||c=='-'))return false;
    }
    return true;
}
static bool contains_marker(const char *p,size_t n,const char *marker){
    size_t len=strlen(marker);
    for(size_t i=0;len<=n&&i<=n-len;++i)
        if(!memcmp(p+i,marker,len))return true;
    return false;
}
static bool native_call(const lie_tool_call *c){
    if(!native_identifier(c->name,strlen(c->name)))return false;
    for(size_t i=0;i<c->argument_count;++i){lie_tool_argument_view a;
        if(!lie_tool_argument_view_init(c->arguments+i,&a)||
           !native_identifier(a.name,a.name_bytes)||
           memchr(a.value,0,a.value_bytes)||
           contains_marker(a.value,a.value_bytes,"</parameter>")||
           contains_marker(a.value,a.value_bytes,"<tool_call>")||
           contains_marker(a.value,a.value_bytes,"</tool_call>")||
           contains_marker(a.value,a.value_bytes,"</function>"))return false;
    }
    return true;
}
static bool string_bound(const char *p,size_t *total){
    const size_t bound=4u*LIE_CHAT_BODY_BYTES;
    if(!p)return false;
    size_t n=strnlen(p,bound+1);
    if(n>bound-*total)return false;
    *total+=n;return true;
}
static lie_status refuse(lie_error *e,lie_status rc,const char *message){
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return rc;
}
static lie_status validate(const lie_chat_template *in,size_t order[LIE_CHAT_MAX_MESSAGES],
                            lie_tool_format preference,bool *guided,size_t *estimate,lie_error *e){
  if (!in || !in->messages || !in->count || in->count > LIE_CHAT_MAX_MESSAGES ||
      in->tool_count > LIE_CHAT_MAX_TOOLS || (in->tool_count && !in->tools) ||
      in->reasoning.mode > LIE_THINKING_ON ||
      in->reasoning.effort > LIE_REASONING_XHIGH ||
      in->reasoning.discard_history > 1 || in->require_tool_call > 1 ||
      (in->require_tool_call && !in->tool_count))
    return refuse(e, LIE_INVALID, "invalid/bounded chat template");
  size_t total = 0;
  *estimate = 64 + 64 + sizeof(longest_reasoning_instruction) - 1;
  *guided = false;
  for (size_t i = 0; i < in->count; ++i) {
    const lie_chat_message *m = &in->messages[i];
    if (!m->content || m->bytes > 4u * LIE_CHAT_BODY_BYTES - total ||
        m->role < LIE_CHAT_SYSTEM || m->role > LIE_CHAT_TOOL)
      return refuse(e, LIE_INVALID, "invalid/bounded chat message");
    total += m->bytes;
    *estimate += m->bytes + 32;
    if (in->details) {
      const lie_chat_details *d = &in->details[i];
      if (d->call_count > LIE_CHAT_MAX_CALLS ||
          (d->call_count && (!d->calls || m->role != LIE_CHAT_ASSISTANT)) ||
          (d->reasoning_content &&
           (m->role != LIE_CHAT_ASSISTANT ||
            !string_bound(d->reasoning_content, &total))) ||
          (d->name && !string_bound(d->name, &total)) ||
          (d->tool_call_id && !string_bound(d->tool_call_id, &total)))
        return refuse(e, LIE_INVALID, "invalid/bounded chat details");
      if (d->reasoning_content)
        *estimate += strlen(d->reasoning_content);
      for (size_t k = 0; k < d->call_count; ++k) {
        const lie_tool_call *c = &d->calls[k];
        if (!string_bound(c->id, &total) || !string_bound(c->name, &total) ||
            !lie_tool_arguments_valid(c))
          return refuse(e, LIE_INVALID, "invalid/bounded tool call");
        *estimate += strlen(c->name) + 64;
        for (size_t a = 0; a < c->argument_count; ++a) {
          const lie_tool_argument *arg = &c->arguments[a];
          lie_tool_argument_view view;
          if (!lie_tool_argument_view_init(arg, &view) ||
              view.name_bytes > 4u*LIE_CHAT_BODY_BYTES-total)
            return refuse(e, LIE_INVALID, "invalid/bounded tool argument");
          total += view.name_bytes;
          if (view.value_bytes > 4u*LIE_CHAT_BODY_BYTES-total)
            return refuse(e, LIE_INVALID, "invalid/bounded tool argument");
          total += view.value_bytes;
          *estimate += view.name_bytes + view.value_bytes + 40;
        }
      }
    }
    if (m->role == LIE_CHAT_TOOL &&
        (!in->details || !in->details[i].tool_call_id ||
         !*in->details[i].tool_call_id))
      return refuse(e, LIE_INVALID, "invalid tool-result correlation");
  }
    if(!lie_chat_render_order(in,LIE_CHAT_ORDER_LEADING_SYSTEM,order,LIE_CHAT_MAX_MESSAGES))
        return refuse(e,LIE_INVALID,"invalid tool-result correlation");
    for(size_t i=0;i<in->tool_count;++i){const lie_chat_tool *t=&in->tools[i];
        if(!string_bound(t->name,&total)||!string_bound(t->description,&total)||
           !string_bound(t->parameters_json,&total)||!string_bound(t->definition_json,&total))
            return refuse(e,LIE_INVALID,"invalid/bounded tool definition");
        *estimate+=strlen(t->name)+strlen(t->description)+strlen(t->parameters_json)+2*strlen(t->definition_json)+96;
    }
    lie_tool_format_plan plan;lie_tool_format_plan_init(&plan);
    lie_status status=lie_tool_format_select(in->tools,in->tool_count,in->require_tool_call,
        lie_qwen_tool_syntax(),preference,&plan,e);
    if(status!=LIE_OK)return status;
    *guided=plan.constrained&&plan.format==LIE_TOOL_FORMAT_JSON;
    if(*guided)*estimate+=sizeof(guide)-1+(in->messages[order[0]].role==LIE_CHAT_SYSTEM?2:32);
    return LIE_OK;
}
static void tools(sink *s,const lie_chat_template *in){
    if(!in->tool_count)return;
    text(s,"# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for(size_t i=0;i<in->tool_count;++i){const lie_chat_tool *t=&in->tools[i];
        text(s,"\n");
        const size_t start=s->n;
        if(*t->definition_json){spacing(s,t->definition_json);content_end(s,start);continue;}
        text(s,"{\"type\": \"function\", \"function\": {\"name\": ");json_string(s,t->name);
        text(s,", \"description\": ");json_string(s,t->description);
        text(s,", \"parameters\": ");spacing(s,*t->parameters_json?t->parameters_json:"{}");text(s,"}}");
        content_end(s,start);
    }
    text(s,tool_suffix);
    if(in->require_tool_call)text(s,"\n\nYou must call at least one available function. Do not answer the user directly.");
}
static void calls(sink *s,const lie_chat_details *d){
    if(!d)return;
    for(size_t i=0;i<d->call_count;++i){const lie_tool_call *c=&d->calls[i];
        if(i)text(s,"\n");
        if(!native_call(c)){
            char *encoded=NULL;size_t bytes=0;
            if(!lie_tool_arguments_json(c,&encoded,&bytes)){s->valid=false;return;}
            text(s,"<tool_call>{\"name\":");json_string(s,c->name);
            text(s,",\"arguments\":");put(s,encoded,bytes);
            text(s,"}</tool_call>");free(encoded);continue;
        }
        text(s,"<tool_call>\n<function=");text(s,c->name);text(s,">\n");
        for(size_t k=0;k<c->argument_count;++k){lie_tool_argument_view a;
            if(!lie_tool_argument_view_init(c->arguments+k,&a)){s->valid=false;return;}
            text(s,"<parameter=");put(s,a.name,a.name_bytes);text(s,">\n");
            put(s,a.value,a.value_bytes);text(s,"\n</parameter>\n");}
        text(s,"</function>\n</tool_call>");
    }
}
static bool render(sink *s,const lie_chat_template *in,const size_t *order,bool guided,
                   const lie_image_input *images,size_t image_count,bool vision_id){
    size_t first=0,last_user=in->count;
    while(first<in->count&&in->messages[order[first]].role==LIE_CHAT_SYSTEM)++first;
    for(size_t i=in->count;i>0;--i)if(in->messages[order[i-1]].role==LIE_CHAT_USER){
        const lie_chat_message *m=&in->messages[order[i-1]];span c=strip((span){m->content,m->bytes});
        if(!image_count_for(images,image_count,order[i-1])&&
           c.n>=sizeof("<tool_response>")-1+sizeof("</tool_response>")-1&&
           !memcmp(c.p,"<tool_response>",15)&&!memcmp(c.p+c.n-16,"</tool_response>",16))continue;
        last_user=i-1;break;
    }
    if(last_user==in->count)return false;
    bool thinking = in->reasoning.mode == LIE_THINKING_ON;
    const char *instruction =
        !thinking || in->reasoning.effort == LIE_REASONING_MEDIUM ? ""
        : in->reasoning.effort == LIE_REASONING_LOW ||
                in->reasoning.effort == LIE_REASONING_MINIMAL
            ? low_reasoning_instruction
            : longest_reasoning_instruction;
    bool system = in->tool_count || guided || *instruction;
    for(size_t i=0;i<first;++i){const lie_chat_message *m=&in->messages[order[i]];
        system|=strip((span){m->content,m->bytes}).n!=0;}
    if (system) {
      text(s, "<|im_start|>system\n");
      text(s, instruction);
      if (*instruction && in->tool_count)
        text(s, "\n\n");
      tools(s, in);
      bool has_content = false;
      if (guided && first == 0) {
        if (in->tool_count || *instruction)
          text(s, "\n\n");
        text(s, guide);
        has_content = true;
      }
      for (size_t i = 0; i < first; ++i) {
        const lie_chat_message *m = &in->messages[order[i]];
        span c = strip((span){m->content, m->bytes});
        if (!c.n && !(guided && i == 0))
          continue;
        if (has_content)
          text(s, "\n");
        else if (in->tool_count || *instruction)
          text(s, "\n\n");
        if (guided && i == 0) {
          /* Appending guidance keeps the first system's trailing space
           * inside the prompt; only its original leading space strips. */
          span head = strip((span){m->content, m->bytes});
          if (head.n)
            content(s, head.p, m->bytes - (size_t)(head.p - m->content));
          if (head.n)
            text(s, "\n\n");
          text(s, guide);
        } else
          content(s, c.p, c.n);
        has_content = true;
      }
      text(s, "<|im_end|>\n");
    }
    for(size_t i=first;i<in->count;++i){const lie_chat_message *m=&in->messages[order[i]];
        span c=strip((span){m->content,m->bytes});
        if(m->role==LIE_CHAT_SYSTEM)return false;
        if(m->role==LIE_CHAT_TOOL){text(s,"<|im_start|>user\n");
            do {m=&in->messages[order[i]];c=strip((span){m->content,m->bytes});
                text(s,"<tool_response>\n");content(s,c.p,c.n);text(s,"\n</tool_response>");++i;
                if(i<in->count&&in->messages[order[i]].role==LIE_CHAT_TOOL)text(s,"\n");
            }while(i<in->count&&in->messages[order[i]].role==LIE_CHAT_TOOL);
            --i;text(s,"<|im_end|>\n");continue;
        }
        if(s->stable_prefix_bytes==SIZE_MAX&&in->reasoning.discard_history&&
           m->role==LIE_CHAT_ASSISTANT&&i>last_user)
            s->stable_prefix_bytes=s->n;
        text(s, m->role == LIE_CHAT_USER ? "<|im_start|>user\n"
                                         : "<|im_start|>assistant\n");
        const lie_chat_details *d=in->details?&in->details[order[i]]:NULL;
        if (m->role == LIE_CHAT_ASSISTANT &&
            (!in->reasoning.discard_history || i > last_user)) {
          text(s, lie_qwen_reasoning_format()->open_text);
          if (d && d->reasoning_content) {
            span thought = strip(
                (span){d->reasoning_content, strlen(d->reasoning_content)});
            content(s, thought.p, thought.n);
          }
          text(s, lie_qwen_reasoning_close_text());
        }
        if(m->role==LIE_CHAT_USER&&images)
            image_content(s,m,order[i],images,image_count,vision_id);
        else content(s, c.p, c.n);
        if(m->role==LIE_CHAT_ASSISTANT&&d&&d->call_count){if(c.n)text(s,"\n\n");calls(s,d);}
        text(s,"<|im_end|>\n");
    }
    if(s->stable_prefix_bytes==SIZE_MAX)s->stable_prefix_bytes=s->n;
    text(s, "<|im_start|>assistant\n");
    text(s, lie_qwen_reasoning_format()->open_text);
    if (!thinking)
      text(s, lie_qwen_reasoning_close_text());
    return s->valid;
}
void lie_qwen_chat_options_init(lie_qwen_chat_options *o){
    if(o)*o=(lie_qwen_chat_options){LIE_QWEN_CHAT_ABI,sizeof(*o),4096,LIE_TOOL_FORMAT_AUTO};
}
const char *lie_qwen_reasoning_close_text(void) {
    return lie_qwen_reasoning_format()->close_text;
}
const lie_reasoning_format *lie_qwen_reasoning_format(void) {
    static const lie_reasoning_format format = {
        .abi_version = LIE_REASONING_FORMAT_ABI, .struct_bytes = sizeof(format),
        .supported = 1, .open_text = "<think>\n", .close_marker = "</think>",
        .close_text = "\n</think>\n\n"};
    return &format;
}
static lie_status render_output(const lie_chat_template *in,const lie_qwen_chat_options *o,
    char *output,size_t capacity,size_t *required,lie_prompt_span *spans,
    size_t span_capacity,size_t *span_required,lie_error *e){
    if(!o||o->abi_version!=LIE_QWEN_CHAT_ABI||o->struct_bytes!=sizeof(*o)||!o->context_tokens||
       o->context_tokens>LIE_CONTEXT_LIMIT||!required||(!output&&capacity)||
       (!spans&&span_capacity))
        return refuse(e,LIE_INVALID,"invalid Qwen rendering configuration/output");
    size_t order[LIE_CHAT_MAX_MESSAGES],estimate=0;bool guided=false;
    lie_status rc=validate(in,order,o->tool_format,&guided,&estimate,e);if(rc!=LIE_OK)return rc;
    size_t bound=(size_t)o->context_tokens*128u;if(bound<1024u*1024u)bound=1024u*1024u;
    if(estimate>bound||estimate>INT32_MAX)return refuse(e,LIE_INVALID,"rendered prompt estimated length exceeds maximum bound");
    sink measure={.limit=bound,.valid=true,.stable_prefix_bytes=SIZE_MAX};
    if(!render(&measure,in,order,guided,NULL,0,false))return refuse(e,LIE_INVALID,"invalid Qwen message order or rendered prompt bound");
    if(span_required&&measure.span_count>LIE_PROMPT_MAX_SPANS)
        return refuse(e,LIE_RESOURCE_LIMIT,"chat content span limit exceeded");
    if(measure.n>=capacity||(span_required&&measure.span_count>span_capacity)){
        *required=measure.n;if(span_required)*span_required=measure.span_count;
        return refuse(e,LIE_BUFFER_SMALL,"chat rendering buffer too small");}
    sink write={.p=output,.limit=measure.n,.valid=true,.spans=spans,.span_capacity=span_capacity,.stable_prefix_bytes=SIZE_MAX};
    if(!render(&write,in,order,guided,NULL,0,false)||write.n!=measure.n)return refuse(e,LIE_INVALID,"chat inputs changed during rendering");
    output[write.n]=0;*required=write.n;if(span_required)*span_required=write.span_count;
    if(e)e->message[0]=0;
    return LIE_OK;
}
lie_status lie_qwen_chat_render(const lie_chat_template *in,const lie_qwen_chat_options *o,
    char *output,size_t capacity,size_t *required,lie_error *e){
    return render_output(in,o,output,capacity,required,NULL,0,NULL,e);
}
lie_status lie_qwen_chat_render_spans(const lie_chat_template *in,const lie_qwen_chat_options *o,
    char *output,size_t capacity,size_t *required,lie_prompt_span *spans,
    size_t span_capacity,size_t *span_required,lie_error *e){
    if(!span_required)return refuse(e,LIE_INVALID,"missing chat span count");
    return render_output(in,o,output,capacity,required,spans,span_capacity,span_required,e);
}
lie_status lie_qwen_chat_render_vision(const lie_chat_template *in,
    const lie_qwen_chat_options *o,const lie_image_input *images,size_t image_count,
    bool vision_id,char *output,size_t capacity,size_t *required,
    size_t *image_offsets,size_t offset_capacity,size_t *offset_required,
    size_t *stable_prefix_bytes,lie_error *e){
    if(!o||o->abi_version!=LIE_QWEN_CHAT_ABI||o->struct_bytes!=sizeof(*o)||
       !o->context_tokens||o->context_tokens>LIE_CONTEXT_LIMIT||!required||
       !offset_required||!stable_prefix_bytes||(!output&&capacity)||
       (!image_offsets&&offset_capacity)||!images||!image_count)
        return refuse(e,LIE_INVALID,"invalid Qwen vision rendering configuration/output");
    lie_status rc=lie_vision_batch_validate(in,images,image_count,e);
    if(rc!=LIE_OK)return rc;
    size_t order[LIE_CHAT_MAX_MESSAGES],estimate=0;bool guided=false;
    rc=validate(in,order,o->tool_format,&guided,&estimate,e);
    if(rc!=LIE_OK)return rc;
    size_t bound=(size_t)o->context_tokens*128u;
    if(bound<1024u*1024u)bound=1024u*1024u;
    if(estimate>bound||estimate>INT32_MAX)
        return refuse(e,LIE_INVALID,"rendered prompt estimated length exceeds maximum bound");
    sink measure={.limit=bound,.valid=true,.stable_prefix_bytes=SIZE_MAX};
    if(!render(&measure,in,order,guided,images,image_count,vision_id)||
       measure.image_count!=image_count)
        return refuse(e,LIE_INVALID,"invalid Qwen vision message order or rendered prompt bound");
    if(measure.n>=capacity||image_count>offset_capacity){
        *required=measure.n;*offset_required=image_count;
        return refuse(e,LIE_BUFFER_SMALL,"vision rendering buffer too small");
    }
    char *scratch=malloc(measure.n+1);
    if(!scratch)return refuse(e,LIE_RESOURCE_LIMIT,"vision rendering allocation failed");
    size_t offsets[LIE_VISION_MAX_IMAGES];
    sink write={.p=scratch,.limit=measure.n,.valid=true,
        .image_offsets=offsets,.image_capacity=image_count,
        .stable_prefix_bytes=SIZE_MAX};
    if(!render(&write,in,order,guided,images,image_count,vision_id)||
       write.n!=measure.n||write.image_count!=image_count||
       write.stable_prefix_bytes!=measure.stable_prefix_bytes){
        free(scratch);
        return refuse(e,LIE_INVALID,"vision chat inputs changed during rendering");
    }
    scratch[write.n]=0;
    memcpy(output,scratch,write.n+1);
    memcpy(image_offsets,offsets,image_count*sizeof(*offsets));
    free(scratch);
    *required=write.n;*offset_required=image_count;
    *stable_prefix_bytes=write.stable_prefix_bytes;
    if(e)e->message[0]=0;
    return LIE_OK;
}
