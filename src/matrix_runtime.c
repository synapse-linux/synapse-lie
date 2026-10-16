/* SPDX-License-Identifier: MIT */
#include "lie/matrix_runtime.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct node {
    struct node *left,*right;
    unsigned height;
    lie_matrix_plan key;
    void *plan;
    bool initialized,ready;
} node;
struct lie_matrix_runtime {
    lie_matrix_operations ops;
    lie_matrix_runtime_options options;
    pthread_t owner;
    void *context;
    node *root;
    bool busy,context_initialized;
    lie_matrix_runtime_info info;
};
static lie_status fail(lie_error *e,lie_status rc,const char *text) {
    if(e){snprintf(e->message,sizeof(e->message),"%s",text);}
    return rc;
}
static void *allocate_raw(const lie_matrix_allocator *a,size_t n) {
    return a->allocate?a->allocate(a->context,n):malloc(n);
}
static void release_raw(const lie_matrix_allocator *a,void *p) {
    if(a->release)a->release(a->context,p);else free(p);
}
static void *take(lie_matrix_runtime *r,size_t n) {
    if(n>SIZE_MAX-r->info.metadata_bytes||
       (r->options.metadata_budget&&n>r->options.metadata_budget-r->info.metadata_bytes))return NULL;
    void *p=allocate_raw(&r->options.allocator,n);
    if(p){memset(p,0,n);r->info.metadata_bytes+=n;}return p;
}
static void drop(lie_matrix_runtime *r,void *p,size_t n) {
    if(p){release_raw(&r->options.allocator,p);r->info.metadata_bytes-=n;}
}
static lie_status enter(lie_matrix_runtime *r,lie_error *e) {
    if(!r)return fail(e,LIE_INVALID,"Invalid matrix runtime");
    if(!pthread_equal(r->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Matrix runtime belongs to another owner");
    if(r->busy)return fail(e,LIE_BACKEND_FAILED,"Matrix callback reentry is not permitted");
    r->busy=true;return LIE_OK;
}
static int compare(const lie_matrix_plan *a,const lie_matrix_plan *b) {
    const uint32_t x[]={a->variant,a->storage,a->m,a->n,a->k};
    const uint32_t y[]={b->variant,b->storage,b->m,b->n,b->k};
    for(unsigned i=0;i<5;++i)if(x[i]!=y[i])return x[i]<y[i]?-1:1;
    return 0;
}
static unsigned height(const node *n){return n?n->height:0;}
static void update(node *n){unsigned a=height(n->left),b=height(n->right);n->height=1+(a>b?a:b);}
static node *left(node *n){node *p=n->right;n->right=p->left;p->left=n;update(n);update(p);return p;}
static node *right(node *n){node *p=n->left;n->left=p->right;p->right=n;update(n);update(p);return p;}
static node *insert(node *root,node *added) {
    if(!root)return added;
    if(compare(&added->key,&root->key)<0)root->left=insert(root->left,added);
    else root->right=insert(root->right,added);
    update(root);
    if(height(root->left)>height(root->right)+1){
        if(height(root->left->right)>height(root->left->left))root->left=left(root->left);
        return right(root);
    }
    if(height(root->right)>height(root->left)+1){
        if(height(root->right->left)>height(root->right->right))root->right=right(root->right);
        return left(root);
    }
    return root;
}
static node *find(node *n,const lie_matrix_plan *key) {
    while(n){int order=compare(key,&n->key);if(!order)return n;n=order<0?n->left:n->right;}return NULL;
}
lie_status lie_matrix_runtime_open(const lie_matrix_operations *ops,void *stream,
    const lie_matrix_runtime_options *options,lie_matrix_runtime **out,lie_error *e) {
    if(!ops||!options||!out||options->abi_version!=LIE_MATRIX_RUNTIME_ABI||
       options->struct_bytes!=sizeof(*options)||!ops->context_bytes||!ops->plan_bytes||
       !ops->context_alignment||!ops->plan_alignment||ops->context_alignment>_Alignof(max_align_t)||
       ops->plan_alignment>_Alignof(max_align_t)||!ops->open||!ops->make_plan||!ops->execute||
       !ops->close_plan||!ops->close||!!options->allocator.allocate!=!!options->allocator.release)
        return fail(e,LIE_INVALID,"Invalid matrix runtime operations/options");
    if(options->metadata_budget&&options->metadata_budget<sizeof(lie_matrix_runtime))
        return fail(e,LIE_RESOURCE_LIMIT,"Matrix owner metadata budget exceeded");
    lie_matrix_runtime *r=allocate_raw(&options->allocator,sizeof(*r));
    if(!r)return fail(e,LIE_RESOURCE_LIMIT,"Matrix owner allocation failed");
    memset(r,0,sizeof(*r));r->ops=*ops;r->options=*options;r->owner=pthread_self();
    r->info.metadata_bytes=sizeof(*r);
    r->context=take(r,ops->context_bytes);
    if(!r->context){release_raw(&options->allocator,r);return fail(e,LIE_RESOURCE_LIMIT,"Matrix context allocation failed");}
    *out=r;r->context_initialized=true;r->busy=true;
    lie_status rc=ops->open(r->context,stream,e);r->busy=false;r->info.ready=rc==LIE_OK;
    return rc;
}
lie_status lie_matrix_runtime_execute(lie_matrix_runtime *r,const lie_matrix_plan *key,
    const void *weights,const void *input,float *output,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!r->info.ready||r->info.closing){rc=fail(e,LIE_BACKEND_FAILED,"Matrix runtime is closing or incomplete");goto done;}
    if(!key||!weights||!input||!output||!key->m||!key->n||!key->k||
       key->m>INT_MAX||key->n>INT_MAX||key->k>INT_MAX){rc=fail(e,LIE_INVALID,"Invalid matrix binding/geometry");goto done;}
    void *plan=NULL;
    if(key->cached){
        node *n=find(r->root,key);
        if(n&&n->ready)++r->info.hits;
        else {
            ++r->info.misses;
            if(!n){
                n=take(r,sizeof(*n));
                if(!n){rc=fail(e,LIE_RESOURCE_LIMIT,"Matrix cache node allocation failed");goto done;}
                n->key=*key;n->height=1;r->root=insert(r->root,n);++r->info.nodes;
            }
            n->plan=take(r,r->ops.plan_bytes);
            if(!n->plan){rc=fail(e,LIE_RESOURCE_LIMIT,"Matrix plan allocation failed");goto done;}
            n->initialized=true;rc=r->ops.make_plan(r->context,n->plan,key,e);
            if(rc){
                ++r->info.plan_failures;lie_error cleanup={0};
                lie_status closed=r->ops.close_plan(r->context,n->plan,&cleanup);
                if(closed){++r->info.close_failures;r->info.closing=true;
                    if(e)snprintf(e->message,sizeof(e->message),"Matrix plan failed; partial close failed: %.180s",cleanup.message);
                }else{n->initialized=false;drop(r,n->plan,r->ops.plan_bytes);n->plan=NULL;}
                goto done;
            }
            n->ready=true;++r->info.ready_plans;
        }
        plan=n->plan;
    }
    rc=r->ops.execute(r->context,plan,key,weights,input,output,e);
    if(!rc)++r->info.submissions;
done:r->busy=false;return rc;
}
lie_status lie_matrix_runtime_inspect(lie_matrix_runtime *r,lie_matrix_runtime_info *out,lie_error *e) {
    lie_status rc=enter(r,e);if(rc)return rc;
    if(!out)rc=fail(e,LIE_INVALID,"Invalid matrix status destination");else *out=r->info;
    r->busy=false;return rc;
}
static lie_status close_nodes(lie_matrix_runtime *r,node **slot,bool legacy,lie_error *e) {
    node *n=*slot;if(!n)return LIE_OK;
    lie_status rc=close_nodes(r,&n->left,legacy,e),next=close_nodes(r,&n->right,legacy,e);if(!rc)rc=next;
    if(n->initialized){
        lie_error local={0};next=r->ops.close_plan(r->context,n->plan,&local);
        if(next){++r->info.close_failures;if(!rc){rc=next;if(e)*e=local;}}
        if(!next||legacy){n->initialized=false;if(n->ready){n->ready=false;--r->info.ready_plans;}}
    }
    if(!n->initialized){drop(r,n->plan,r->ops.plan_bytes);n->plan=NULL;}
    if(!n->left&&!n->right&&!n->initialized){drop(r,n,sizeof(*n));*slot=NULL;--r->info.nodes;}
    return rc;
}
static lie_status close_runtime(lie_matrix_runtime **slot,bool legacy,lie_error *e) {
    if(!slot||!*slot)return fail(e,LIE_INVALID,"Invalid matrix runtime close");
    lie_matrix_runtime *r=*slot;lie_status rc=enter(r,e);if(rc)return rc;
    r->info.closing=true;rc=close_nodes(r,&r->root,legacy,e);
    if(!r->root&&r->context_initialized){
        lie_error local={0};lie_status next=r->ops.close(r->context,&local);
        if(next){++r->info.close_failures;if(!rc){rc=next;if(e)*e=local;}}
        if(!next||legacy)r->context_initialized=false;
    }
    if(!r->root&&!r->context_initialized){
        drop(r,r->context,r->ops.context_bytes);
        lie_matrix_allocator allocator=r->options.allocator;release_raw(&allocator,r);*slot=NULL;
    }else r->busy=false;
    return rc;
}
lie_status lie_matrix_runtime_close(lie_matrix_runtime **r,lie_error *e){return close_runtime(r,false,e);}
lie_status lie_matrix_runtime_release_legacy(lie_matrix_runtime **r,lie_error *e){return close_runtime(r,true,e);}
