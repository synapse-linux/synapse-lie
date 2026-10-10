/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* C17 translation of TensorFold v0.6.1 server/messages.py at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * Copyright 2026 TensorFold contributors. Retain capsule LICENSE/NOTICE.
 * Native bounded ownership and C contracts: Synapse (MIT). */
#include "lie/prompt_messages.h"
#include "prompt_messages_internal.h"
#include "json_document_internal.h"
#include "json_float.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_prompt_messages {
    pthread_t creator;lie_prompt_messages_options options;jp_tree tree;
    size_t bytes,normalized_bytes,float_peak;char *raw,*normalized;
    uint32_t *instructions,messages,converted,root,json_materialized;
    lie_status result;lie_error *error;
};
static lie_status fail(lie_error *e,lie_status r,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return r;
}
static int span(const void *p,size_t n,size_t align) {
    return p && (uintptr_t)p%align==0 && n<=UINTPTR_MAX-(uintptr_t)p;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static int external(lie_prompt_messages *p,const void *out,size_t n,size_t align) {
    return span(out,n,align) && !overlap(p,p->bytes,out,n);
}
static lie_status owner(lie_prompt_messages *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing prompt message owner");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Prompt messages require their creator");
    return LIE_OK;
}
static int admitted(const lie_prompt_messages_options *v) {
    return v && v->abi_version==1 && v->struct_bytes==sizeof(*v) && v->maximum_nodes && v->maximum_nodes<UINT32_MAX &&
        v->maximum_depth && v->maximum_depth<=256 && v->maximum_body_bytes && v->maximum_body_bytes<=UINT32_MAX &&
        v->maximum_decoded_bytes && v->maximum_decoded_bytes<=UINT32_MAX &&
        v->maximum_normalized_bytes<=UINT32_MAX && v->maximum_number_bytes && v->maximum_number_bytes<=4300 &&
        v->float_scratch_budget_bytes && v->metadata_budget_bytes &&
        (v->late_system==LIE_PROMPT_LATE_SYSTEM || v->late_system==LIE_PROMPT_LATE_USER) &&
        (v->input_kind==LIE_PROMPT_MESSAGE_ARRAY || v->input_kind==LIE_PROMPT_REQUEST_BODY);
}
lie_status lie_prompt_messages_plan(const lie_prompt_messages_options *v,size_t *out,lie_error *e) {
    if(!admitted(v) || !span(out,sizeof(*out),_Alignof(size_t)))return fail(e,LIE_INVALID,"Invalid prompt message admission");
    uint64_t n=sizeof(lie_prompt_messages)+_Alignof(max_align_t)-1+lie_json_float_storage()+_Alignof(jp_value)-1;
    n+=(uint64_t)v->maximum_nodes*(sizeof(jp_value)+3*sizeof(uint32_t));
    n+=(uint64_t)v->maximum_body_bytes+v->maximum_decoded_bytes+v->maximum_normalized_bytes+(v->maximum_normalized_bytes?1u:0u)+v->maximum_number_bytes+1;
    if(n>SIZE_MAX || n>v->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Prompt message metadata ceiling exceeded");
    *out=(size_t)n;return LIE_OK;
}
static uint32_t node(lie_prompt_messages *p,jp_kind kind) {
    if(p->result!=LIE_OK)return JP_NONE;
    if(p->tree.nodes==p->options.maximum_nodes){p->result=fail(p->error,LIE_RESOURCE_LIMIT,"Prompt message node ceiling exceeded");return JP_NONE;}
    uint32_t i=p->tree.nodes++;p->tree.values[i]=(jp_value){.kind=kind,.first=JP_NONE,.next=JP_NONE,.selected=i};return i;
}
static int append(lie_prompt_messages *p,const char *text,size_t bytes) {
    if(p->result!=LIE_OK)return 0;
    if(bytes>p->options.maximum_decoded_bytes-p->tree.decoded_bytes){p->result=fail(p->error,LIE_RESOURCE_LIMIT,"Prompt message decoded-text ceiling exceeded");return 0;}
    if(bytes)memmove(p->tree.decoded+p->tree.decoded_bytes,text,bytes);
    p->tree.decoded_bytes+=bytes;return 1;
}
static uint32_t text_node(lie_prompt_messages *p,const char *text,size_t bytes) {
    uint32_t i=node(p,JP_STRING);if(i==JP_NONE)return i;
    p->tree.values[i].text=p->tree.decoded_bytes;p->tree.values[i].text_bytes=bytes;
    return append(p,text,bytes)?i:JP_NONE;
}
static uint32_t copy_node(lie_prompt_messages *p,uint32_t from) {
    uint32_t i=node(p,p->tree.values[from].kind);if(i==JP_NONE)return i;
    p->tree.values[i]=p->tree.values[from];p->tree.values[i].next=JP_NONE;p->tree.values[i].selected=i;p->tree.values[i].duplicate=0;return i;
}
static uint32_t copy_object(lie_prompt_messages *p,uint32_t from) {
    uint32_t object=node(p,JP_OBJECT),last=JP_NONE;if(object==JP_NONE)return object;
    for(uint32_t c=p->tree.values[from].first;c!=JP_NONE;c=p->tree.values[c].next) {
        jp_value *v=p->tree.values+c;if(v->duplicate)continue;
        uint32_t i=copy_node(p,v->selected);if(i==JP_NONE)return i;
        p->tree.values[i].key=v->key;p->tree.values[i].key_bytes=v->key_bytes;
        if(last==JP_NONE)p->tree.values[object].first=i;else p->tree.values[last].next=i;
        last=i;
    }
    return object;
}
static int set(lie_prompt_messages *p,uint32_t object,const char *key,uint32_t replacement) {
    if(p->result!=LIE_OK || object==JP_NONE || replacement==JP_NONE)return 0;
    uint32_t at=jp_member(&p->tree,object,key);
    if(at!=JP_NONE) {
        jp_value previous=p->tree.values[at];p->tree.values[at]=p->tree.values[replacement];
        p->tree.values[at].key=previous.key;p->tree.values[at].key_bytes=previous.key_bytes;
        p->tree.values[at].next=previous.next;p->tree.values[at].selected=at;p->tree.values[at].duplicate=0;return 1;
    }
    at=copy_node(p,replacement);if(at==JP_NONE)return 0;
    p->tree.values[at].key=p->tree.decoded_bytes;p->tree.values[at].key_bytes=strlen(key);
    if(!append(p,key,strlen(key)))return 0;
    uint32_t *link=&p->tree.values[object].first;
    while(*link!=JP_NONE)link=&p->tree.values[*link].next;
    *link=at;return 1;
}
static const char *const media[]={"image","images","image_url","input_image","audio","input_audio","video","video_url"};
static int has_media(lie_prompt_messages *p,uint32_t object) {
    for(size_t i=0;i<sizeof(media)/sizeof(*media);++i)if(jp_truth(&p->tree,jp_member(&p->tree,object,media[i])))return 1;
    return 0;
}
static int visual(lie_prompt_messages *p,uint32_t part) {
    uint32_t type=jp_member(&p->tree,part,"type");
    return jp_equal_string(&p->tree,type,"image_url") || jp_equal_string(&p->tree,type,"image") ||
        jp_equal_string(&p->tree,type,"video_url") || jp_equal_string(&p->tree,type,"video");
}
static lie_status modalities(lie_prompt_messages *p,uint32_t root) {
    uint32_t m=jp_member(&p->tree,root,"modalities");int valid=m==JP_NONE || p->tree.values[m].kind==JP_NULL;
    if(!valid && p->tree.values[m].kind==JP_ARRAY) {
        uint32_t first=p->tree.values[m].first;
        valid=first!=JP_NONE && p->tree.values[first].next==JP_NONE && jp_equal_string(&p->tree,first,"text");
    }
    return !has_media(p,root) && valid?LIE_OK:fail(p->error,LIE_INVALID,"this server accepts and produces text only; image, audio and video are unsupported");
}
static uint32_t normalized_content(lie_prompt_messages *p,uint32_t content,int user) {
    if(content==JP_NONE || p->tree.values[content].kind==JP_NULL)return text_node(p,"",0);
    if(p->tree.values[content].kind==JP_STRING)return content;
    if(p->tree.values[content].kind!=JP_ARRAY){p->result=fail(p->error,LIE_INVALID,"message content must be text or an array of text parts");return JP_NONE;}
    int images=0;
    if(p->options.allow_images)for(uint32_t c=p->tree.values[content].first;c!=JP_NONE;c=p->tree.values[c].next)if(visual(p,c)){images=1;break;}
    if(images && !user){p->result=fail(p->error,LIE_INVALID,"images and videos are supported only in user messages");return JP_NONE;}
    for(uint32_t c=p->tree.values[content].first;c!=JP_NONE;c=p->tree.values[c].next) {
        int text=jp_equal_string(&p->tree,jp_member(&p->tree,c,"type"),"text");
        if(p->tree.values[c].kind!=JP_OBJECT || (images?(!text && !visual(p,c)):(!text || has_media(p,c)))) {
            p->result=fail(p->error,LIE_INVALID,images?"image messages may contain text and image_url (or video_url) parts only":
                "this server accepts text parts only; image, audio and video inputs are unsupported");return JP_NONE;
        }
        uint32_t value=jp_member(&p->tree,c,"text");
        if(text && (value==JP_NONE || p->tree.values[value].kind!=JP_STRING)) {
            p->result=fail(p->error,LIE_INVALID,"a text content part must contain a text string");return JP_NONE;
        }
    }
    if(images)return content; /* Immutable validated parts, for the separate vision fork. */
    uint32_t result=node(p,JP_STRING);if(result==JP_NONE)return result;
    size_t start=p->tree.decoded_bytes;p->tree.values[result].text=start;
    for(uint32_t c=p->tree.values[content].first;c!=JP_NONE;c=p->tree.values[c].next) {
        jp_value *v=p->tree.values+jp_member(&p->tree,c,"text");
        if(!append(p,p->tree.decoded+v->text,v->text_bytes))return JP_NONE;
    }
    p->tree.values[result].text_bytes=p->tree.decoded_bytes-start;return result;
}
static uint32_t normalize(lie_prompt_messages *p,uint32_t messages) {
    if(messages==JP_NONE || p->tree.values[messages].kind!=JP_ARRAY || p->tree.values[messages].first==JP_NONE) {
        p->result=fail(p->error,LIE_INVALID,"messages must be a non-empty list");return JP_NONE;
    }
    uint32_t result=node(p,JP_ARRAY),last=JP_NONE,instructions=0;if(result==JP_NONE)return result;
    for(uint32_t c=p->tree.values[messages].first;c!=JP_NONE;c=p->tree.values[c].next) {
        if(p->tree.values[c].kind!=JP_OBJECT){p->result=fail(p->error,LIE_INVALID,"each message must be an object");return JP_NONE;}
        uint32_t role=jp_member(&p->tree,c,"role");
        int system=jp_equal_string(&p->tree,role,"system"),developer=jp_equal_string(&p->tree,role,"developer"),user=jp_equal_string(&p->tree,role,"user");
        if(!system && !developer && !user && !jp_equal_string(&p->tree,role,"assistant") && !jp_equal_string(&p->tree,role,"tool")) {
            p->result=fail(p->error,LIE_INVALID,"message role must be system, developer, user, assistant or tool");return JP_NONE;
        }
        if(has_media(p,c)){p->result=fail(p->error,LIE_INVALID,"this server accepts text only; image, audio and video inputs are unsupported");return JP_NONE;}
        uint32_t content=normalized_content(p,jp_member(&p->tree,c,"content"),user),item=JP_NONE;
        if(content==JP_NONE)return JP_NONE;
        item=copy_object(p,c);if(item==JP_NONE || !set(p,item,"content",content))return JP_NONE;
        if(system || developer) {
            if(!p->messages){p->instructions[instructions++]=item;continue;}
            const char *late=p->options.late_system==LIE_PROMPT_LATE_SYSTEM?"system":"user";
            if(!jp_equal_string(&p->tree,role,late) && !set(p,item,"role",text_node(p,late,strlen(late))))return JP_NONE;
        }
        if(last==JP_NONE)p->tree.values[result].first=item;else p->tree.values[last].next=item;
        last=item;++p->messages;
    }
    if(instructions) {
        uint32_t head=p->instructions[0],content=node(p,JP_STRING);if(content==JP_NONE)return JP_NONE;
        size_t start=p->tree.decoded_bytes;p->tree.values[content].text=start;
        for(uint32_t i=0;i<instructions;++i) {
            if(i && !append(p,"\n\n",2))return JP_NONE;
            jp_value *v=p->tree.values+jp_member(&p->tree,p->instructions[i],"content");
            if(!append(p,p->tree.decoded+v->text,v->text_bytes))return JP_NONE;
        }
        p->tree.values[content].text_bytes=p->tree.decoded_bytes-start;
        if(!set(p,head,"role",text_node(p,"system",6)) || !set(p,head,"content",content))return JP_NONE;
        p->tree.values[head].next=p->tree.values[result].first;p->tree.values[result].first=head;++p->messages;
    }
    return result;
}
static int tool_arguments(lie_prompt_messages *p,uint32_t message) {
    uint32_t calls=jp_member(&p->tree,message,"tool_calls");if(!jp_truth(&p->tree,calls))return 1;
    jp_kind kind=p->tree.values[calls].kind;
    if(kind==JP_STRING || kind==JP_OBJECT)return 1; /* Original iterates chars/keys; none is a call dict. */
    if(kind!=JP_ARRAY){p->result=fail(p->error,LIE_INVALID,"tool_calls must be iterable");return 0;}
    uint32_t initial_nodes=p->tree.nodes;size_t initial_decoded=p->tree.decoded_bytes;
    uint32_t list=node(p,JP_ARRAY),last=JP_NONE;if(list==JP_NONE)return 0;int touched=0;
    for(uint32_t c=p->tree.values[calls].first;c!=JP_NONE;c=p->tree.values[c].next) {
        uint32_t item=c,fn=jp_member(&p->tree,c,"function"),args=jp_member(&p->tree,fn,"arguments");
        if(args!=JP_NONE && p->tree.values[args].kind==JP_STRING) {
            uint32_t saved_nodes=p->tree.nodes,parsed=JP_NONE;size_t saved_decoded=p->tree.decoded_bytes;
            jp_value *a=p->tree.values+args;lie_error ignored={0};
            lie_status r=jp_parse(&p->tree,p->tree.decoded+a->text,a->text_bytes,&parsed,&ignored);
            if(r==LIE_OK && p->tree.values[parsed].kind==JP_OBJECT) {
                uint32_t function=copy_object(p,fn);item=copy_object(p,c);
                if(!set(p,function,"arguments",parsed) || !set(p,item,"function",function))return 0;
                touched=1;++p->converted;
            }else {
                p->tree.nodes=saved_nodes;p->tree.decoded_bytes=saved_decoded;
                if(r!=LIE_OK && r!=LIE_INVALID){p->result=fail(p->error,r,ignored.message);return 0;}
            }
        }
        uint32_t copy=copy_node(p,item);if(copy==JP_NONE)return 0;
        if(last==JP_NONE)p->tree.values[list].first=copy;else p->tree.values[last].next=copy;
        last=copy;
    }
    if(touched)return set(p,message,"tool_calls",list);
    p->tree.nodes=initial_nodes;p->tree.decoded_bytes=initial_decoded;return 1;
}
static uintptr_t aligned(uintptr_t p,size_t a) {return (p+a-1)&~(uintptr_t)(a-1);}
lie_status lie_prompt_messages_create(const lie_prompt_messages_options *v,const char *body,size_t n,lie_prompt_messages **out,lie_error *e) {
    if(!admitted(v) || !span(out,sizeof(*out),_Alignof(lie_prompt_messages *)) || *out || !n || n>v->maximum_body_bytes ||
       !span(body,n,1) || overlap(body,n,out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid counted prompt message input");
    size_t bytes;lie_status r=lie_prompt_messages_plan(v,&bytes,e);if(r!=LIE_OK)return r;
    lie_prompt_messages *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Prompt message arena allocation failed");
    p->creator=pthread_self();p->options=*v;p->bytes=bytes;p->result=LIE_OK;p->error=e;
    uintptr_t at=aligned((uintptr_t)(p+1),_Alignof(max_align_t));p->tree.floats=(void *)at;
    at=aligned(at+lie_json_float_storage(),_Alignof(jp_value));p->tree.values=(jp_value *)at;at+=(size_t)v->maximum_nodes*sizeof(jp_value);
    p->tree.sort=(uint32_t *)at;at+=(size_t)v->maximum_nodes*sizeof(uint32_t);
    p->tree.sort_scratch=(uint32_t *)at;at+=(size_t)v->maximum_nodes*sizeof(uint32_t);
    p->instructions=(uint32_t *)at;at+=(size_t)v->maximum_nodes*sizeof(uint32_t);
    p->raw=(char *)at;at+=v->maximum_body_bytes;p->tree.decoded=(char *)at;at+=v->maximum_decoded_bytes;
    p->normalized=v->maximum_normalized_bytes?(char *)at:NULL;
    at+=v->maximum_normalized_bytes+(v->maximum_normalized_bytes?1u:0u);p->tree.number=(char *)at;
    p->tree.options=(jp_limits){v->maximum_nodes,v->maximum_depth,v->maximum_body_bytes,v->maximum_number_bytes,v->maximum_decoded_bytes};
    memcpy(p->raw,body,n);r=lie_json_float_init(p->tree.floats,v->float_scratch_budget_bytes,e);
    if(r!=LIE_OK){free(p);return r;}
    uint32_t root=JP_NONE,messages=JP_NONE;r=jp_parse(&p->tree,p->raw,n,&root,e);
    if(r==LIE_OK) {
        if(v->input_kind==LIE_PROMPT_REQUEST_BODY) {
            if(p->tree.values[root].kind!=JP_OBJECT)r=fail(e,LIE_INVALID,"Prompt request body must be an object");
            else {r=modalities(p,root);messages=jp_member(&p->tree,root,"messages");}
        }else messages=root;
    }
    if(r==LIE_OK) {
        root=normalize(p,messages);r=p->result;
        if(r==LIE_OK)for(uint32_t c=p->tree.values[root].first;c!=JP_NONE;c=p->tree.values[c].next)if(!tool_arguments(p,c)){r=p->result;break;}
    }
    p->float_peak=lie_json_float_peak(p->tree.floats);lie_json_float_close(p->tree.floats);p->tree.floats=NULL;
    if(r!=LIE_OK){free(p);return r;}
    p->root=root;p->error=NULL;*out=p;if(e)e->message[0]=0;return LIE_OK;
}
lie_status lie_prompt_messages_get(lie_prompt_messages *p,const char **text,size_t *bytes,uint32_t *count,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,text,sizeof(*text),_Alignof(char *)) || !external(p,bytes,sizeof(*bytes),_Alignof(size_t)) ||
       !external(p,count,sizeof(*count),_Alignof(uint32_t)) || overlap(text,sizeof(*text),bytes,sizeof(*bytes)) ||
       overlap(text,sizeof(*text),count,sizeof(*count)) || overlap(bytes,sizeof(*bytes),count,sizeof(*count)))return fail(e,LIE_INVALID,"Invalid prompt message output loans");
    if(!p->options.maximum_normalized_bytes)return fail(e,LIE_UNSUPPORTED,"Prompt JSON export is disabled by admission");
    if(!p->json_materialized) {
        size_t written=0;r=jp_json_write(&p->tree,p->root,p->normalized,p->options.maximum_normalized_bytes,&written,e);
        if(r!=LIE_OK)return r;
        p->normalized_bytes=written;p->normalized[written]=0;p->json_materialized=1;
    }
    *text=p->normalized;*bytes=p->normalized_bytes;*count=p->messages;return LIE_OK;
}
lie_status lie_prompt_messages_document(lie_prompt_messages *p,const jp_tree **tree,uint32_t *root,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,tree,sizeof(*tree),_Alignof(jp_tree *)) || !external(p,root,sizeof(*root),_Alignof(uint32_t)) ||
       overlap(tree,sizeof(*tree),root,sizeof(*root)))return fail(e,LIE_INVALID,"Invalid normalized prompt document loans");
    *tree=&p->tree;*root=p->root;return LIE_OK;
}
lie_status lie_prompt_messages_snapshot(lie_prompt_messages *p,lie_prompt_messages_status *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,out,sizeof(*out),_Alignof(lie_prompt_messages_status)))return fail(e,LIE_INVALID,"Invalid prompt message snapshot");
    *out=(lie_prompt_messages_status){p->tree.nodes,p->messages,p->converted,p->json_materialized,p->bytes,p->normalized_bytes,p->float_peak};return LIE_OK;
}
lie_status lie_prompt_messages_close(lie_prompt_messages **out,lie_error *e) {
    if(!span(out,sizeof(*out),_Alignof(lie_prompt_messages *)))return fail(e,LIE_INVALID,"Invalid prompt message close");
    lie_prompt_messages *p=*out;if(!p)return LIE_OK;
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(!external(p,out,sizeof(*out),_Alignof(lie_prompt_messages *)))return fail(e,LIE_INVALID,"Prompt message close aliases owned storage");
    free(p);*out=NULL;return LIE_OK;
}
lie_status lie_prompt_messages_detect_late_system(lie_prompt_probe_render render,void *context,lie_prompt_late_role *role,lie_error *e) {
    static const char probe[]="[{\"role\":\"system\",\"content\":\"s\"},{\"role\":\"user\",\"content\":\"u\"},{\"role\":\"assistant\",\"content\":\"a\"},{\"role\":\"system\",\"content\":\"tensorfold-late-system-probe\"},{\"role\":\"user\",\"content\":\"v\"}]";
    static const char sentinel[]="tensorfold-late-system-probe";
    if(!render || !span(role,sizeof(*role),_Alignof(lie_prompt_late_role)))return fail(e,LIE_INVALID,"Invalid prompt template probe");
    const char *text=NULL;size_t bytes=0;lie_error ignored={0};
    lie_status r=render(context,probe,sizeof(probe)-1,false,&text,&bytes,&ignored);lie_prompt_late_role selected=LIE_PROMPT_LATE_USER;
    if(r==LIE_OK) {
        if(bytes && !span(text,bytes,1))return fail(e,LIE_INVALID,"Invalid rendered prompt probe loan");
        if(overlap(text,bytes,role,sizeof(*role)))return fail(e,LIE_INVALID,"Prompt probe result aliases rendered text");
        if(bytes>=sizeof(sentinel)-1)for(size_t at=0;at<=bytes-(sizeof(sentinel)-1);++at)if(!memcmp(text+at,sentinel,sizeof(sentinel)-1)){selected=LIE_PROMPT_LATE_SYSTEM;break;}
    }
    *role=selected;return LIE_OK;
}
