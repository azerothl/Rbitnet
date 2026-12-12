// SPDX-License-Identifier: MIT
// GPT-OSS fixed-bank token graph and segmented expert admission path.
namespace {
__device__ unsigned gpt_total_key(float value) {
    unsigned bits=__float_as_uint(value);
    return bits&0x80000000u?~bits:bits^0x80000000u;
}
__global__ void gpt_norm_ordered(float *x,const float *weights,float epsilon,unsigned n,float *y,const float *residual=nullptr) {
    const unsigned token=blockIdx.x;
    x+=size_t(token)*n;y+=size_t(token)*n;if(residual)residual+=size_t(token)*n;
    __shared__ float inv;
    if(!threadIdx.x) {
        float total=0;
        for(unsigned i=0;i<n;i++) {
            float value=residual?__fadd_rn(x[i],residual[i]):x[i];
            if(residual)x[i]=value;
            total=__fadd_rn(total,__fmul_rn(value,value));
        }
        inv=1.0f/sqrtf(total/float(n)+epsilon);
    }
    __syncthreads();
    for(unsigned i=threadIdx.x;i<n;i+=256)y[i]=__fmul_rn(__fmul_rn(x[i],inv),weights[i]);
}
#include "gpt_ordered_norm.cuh"
// Independent rows run on separate SMs during decode. Unrolling gives
// the compiler room to issue loads ahead of the ordered FMA dependency.
template<unsigned Lanes, bool Stage>
__global__ void gpt_router_rows(const float *weights, size_t row_bytes, const float *x,
    unsigned cols, unsigned rows, float *out) {
    const unsigned row = blockIdx.x, lane = threadIdx.x;
    const auto *w = reinterpret_cast<const float*>(
        reinterpret_cast<const uint8_t*>(weights) + size_t(row)*row_bytes);
    x += size_t(blockIdx.y)*cols;
    // At decode there are only a few rows. Load both operands cooperatively
    // before the long dependent FMA chain, without rounding the products.
    extern __shared__ float staged[];
    if constexpr (Stage) {
        for (unsigned i=lane; i<cols; i+=blockDim.x) {
            staged[i]=w[i];
            staged[cols+i]=x[i];
        }
        __syncthreads();
        if (lane>=32) return;
        w=staged;
        x=staged+cols;
    }
    float sum = 0;
    if (lane < Lanes) {
        #pragma unroll 12
        for (unsigned i = lane; i < cols; i += Lanes) sum = fmaf(w[i],x[i],sum);
    }
    float total = 0;
    #pragma unroll
    for (unsigned i = 0; i < Lanes; ++i)
        total = __fadd_rn(total,__shfl_sync(0xffffffff,sum,i));
    if (!lane) out[size_t(blockIdx.y)*rows+row] = total;
}

__global__ void gpt_router_matrix_ordered(const float *weights,size_t row_bytes,const float *x,unsigned cols,unsigned rows,unsigned lanes,float *out) {
    const unsigned token=blockIdx.y;x+=size_t(token)*cols;out+=size_t(token)*rows;
    unsigned row=(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    const float *w=reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(weights)+size_t(row)*row_bytes);
    // Match the eight/sixteen FMA accumulators of the existing AVX2/AVX512 F32
    // router, followed by its sequential lane sum. No expert selection heuristic.
    float sum=0;
    if(lane<lanes)for(unsigned i=lane;i<cols/lanes*lanes;i+=lanes)sum=fmaf(w[i],x[i],sum);
    float total=0;
    for(unsigned i=0;i<lanes;i++)total=__fadd_rn(total,__shfl_sync(0xffffffff,sum,i));
    if(!lane) {
        for(unsigned i=cols/lanes*lanes;i<cols;i++)total=__fadd_rn(total,__fmul_rn(w[i],x[i]));
        out[row]=total;
    }
}
void launch_gpt_router_matrix(const RbitnetLlamaMatrix &m, const float *x, unsigned cols,
    unsigned rows, unsigned lanes, unsigned count, float *out, cudaStream_t stream) {
    auto w = static_cast<const float*>(m.weights);
    if (ordered_tile_enabled() && (lanes==8 || lanes==16) && cols%lanes==0) {
        const dim3 grid(rows,count);
        if (count==1 && cols<=4096) {
            const size_t bytes=2*size_t(cols)*sizeof(float);
            if (lanes==8) gpt_router_rows<8,true><<<grid,256,bytes,stream>>>(w,m.row_bytes,x,cols,rows,out);
            else gpt_router_rows<16,true><<<grid,256,bytes,stream>>>(w,m.row_bytes,x,cols,rows,out);
        } else {
            if (lanes==8) gpt_router_rows<8,false><<<grid,32,0,stream>>>(w,m.row_bytes,x,cols,rows,out);
            else gpt_router_rows<16,false><<<grid,32,0,stream>>>(w,m.row_bytes,x,cols,rows,out);
        }
    } else {
        gpt_router_matrix_ordered<<<dim3((rows+7)/8,count),256,0,stream>>>(w,m.row_bytes,x,cols,rows,lanes,out);
    }
}

unsigned gpt_router_threads(unsigned experts) {
    return experts == 32 && ordered_tile_enabled() ? 32 : 1;
}

__global__ void gpt_router(const float *raw,const float *bias,unsigned count,unsigned used,
    float scale,unsigned *ids,float *probabilities,bool ordered=false) {
    raw+=size_t(blockIdx.x)*count;ids+=size_t(blockIdx.x)*used;probabilities+=size_t(blockIdx.x)*used;
    if (blockDim.x==32) {
        // Exactly 32 experts. Choose the first surviving lane on a tie, even
        // for the minimum possible total_cmp key. Normalize in slot order.
        const unsigned lane = threadIdx.x;
        const float value = raw[lane], b = bias ? bias[lane] : 0.0f;
        const unsigned key = gpt_total_key(isnan(value) ? value : (isnan(b) ? b : __fadd_rn(value,b)));
        bool active = true;
        for (unsigned s=0; s<used; ++s) {
            unsigned highest = active ? key : 0;
#if __CUDA_ARCH__ >= 800
            highest = __reduce_max_sync(0xffffffff,highest);
#else
            for (int d=16; d>0; d/=2)
                highest = max(highest,__shfl_xor_sync(0xffffffff,highest,d));
#endif
            const unsigned id = __ffs(__ballot_sync(0xffffffff,active && key==highest))-1;
            const float selected = __shfl_sync(0xffffffff,value,id);
            if (!lane) { ids[s]=id; probabilities[s]=selected; }
            active = active && lane!=id;
        }
        if (lane) return;
    } else for(unsigned s=0;s<used;s++) {
        unsigned best=0,key=0;bool found=false;
        for(unsigned e=0;e<count;e++) {
            bool selected=false;for(unsigned j=0;j<s;j++)selected|=ids[j]==e;
            if(selected)continue;
            // CUDA arithmetic canonicalizes NaNs; the CPU router's total_cmp
            // distinguishes their sign/payload. Preserve the source quiet NaN
            // when adding selection bias (ordinary finite arithmetic stays RN).
            float b=bias?bias[e]:0.0f;
            float selection=isnan(raw[e])?raw[e]:(isnan(b)?b:__fadd_rn(raw[e],b));
            unsigned candidate=gpt_total_key(selection);
            if(!found || candidate>key) {best=e;key=candidate;found=true;}
        }
        ids[s]=best;probabilities[s]=raw[best];
    }
    float maximum=-CUDART_INF_F;
    for(unsigned s=0;s<used;s++)maximum=fmaxf(maximum,probabilities[s]);
    float total=0;
    for(unsigned s=0;s<used;s++) {float delta=__fsub_rn(probabilities[s],maximum);probabilities[s]=ordered?float(exp(double(delta))):expf(delta);total=__fadd_rn(total,probabilities[s]);}
    for(unsigned s=0;s<used;s++)probabilities[s]=__fmul_rn(probabilities[s]/total,scale);
}
__global__ void gpt_rope(float *q,float *k,const float *frequency,const unsigned *position,
    unsigned heads,unsigned kv_heads,unsigned dim,unsigned rotary,float magnitude,const float *phases=nullptr) {
    const unsigned token=blockIdx.y,pos=*position+token;
    q+=size_t(token)*heads*dim;k+=size_t(token)*kv_heads*dim;
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x,half=rotary/2;
    if(i>=(heads+kv_heads)*half)return;
    unsigned head=i/half,j=i%half;
    float *row=head<heads?q+head*dim:k+(head-heads)*dim;
    float angle=float(pos)*frequency[j],s=sinf(angle),c=cosf(angle),a=row[j],b=row[j+half];
    if(phases) {size_t offset=(size_t(pos)*half+j)*2;s=phases[offset];c=phases[offset+1];}
    row[j]=__fmul_rn(__fsub_rn(__fmul_rn(a,c),__fmul_rn(b,s)),magnitude);
    row[j+half]=__fmul_rn(__fadd_rn(__fmul_rn(a,s),__fmul_rn(b,c)),magnitude);
}
__global__ void gpt_write_kv(const float *k,const float *v,float *cache_k,float *cache_v,
    const unsigned *position,unsigned width) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) {size_t offset=size_t(*position+blockIdx.y)*width+i;
        cache_k[offset]=k[size_t(blockIdx.y)*width+i];cache_v[offset]=v[size_t(blockIdx.y)*width+i];}
}
__global__ void gpt_trace_layer(const float *x,const float *router,const unsigned *ids,
    unsigned embd,unsigned experts,unsigned used,float *out) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<embd)out[i]=x[i];
    if(i<experts)out[embd+i]=router[i];
    if(i<used)out[embd+experts+i]=float(ids[i]);
}
uint64_t gpt_identity() {
    static std::mutex mutex;static uint64_t next=0;
    std::lock_guard<std::mutex> lock(mutex);
    if(next==std::numeric_limits<uint64_t>::max())return 0;
    return ++next;
}
struct GptSnapshot {
    uint64_t owner=0;unsigned layers=0,width=0,length=0;
    float *data=nullptr;
    ~GptSnapshot() {if(data)cudaFree(data);}
};

void gpt_block_destroy(void*);
void gpt_segmented_block_destroy(void*);
// Decode-only Q/K/V projections. Rows share one input vector. In particular,
// the smaller K and V matrices no longer run as separate under-filled grids.
template<QuantKind VKind>
__global__ void gpt_qkv_decode(RbitnetLlamaMatrix qm, RbitnetLlamaMatrix km, RbitnetLlamaMatrix vm,
    const float *x, const float *qb, const float *kb, const float *vb, float *q, float *k, float *v) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= qm.rows + km.rows + vm.rows) return;
    const bool query = row < qm.rows;
    const bool value = row >= qm.rows + km.rows;
    const auto &m = query ? qm : value ? vm : km;
    const auto *bias = query ? qb : value ? vb : kb;
    auto *y = query ? q : value ? v : k;
    row -= query ? 0 : value ? qm.rows + km.rows : qm.rows;
    const auto *weights = static_cast<const uint8_t*>(m.weights) + size_t(row)*m.row_bytes;
    const float *inputs[1]={x};
    float sum[1]={};
    if (value && VKind == QuantKind::Q8_0)
        quant_row_dots<QuantKind::Q8_0,1>(weights,inputs,m.cols,sum);
    else
        quant_row_dots<QuantKind::Q5_0,1,true>(weights,inputs,m.cols,sum);
    if (!(threadIdx.x & 31)) y[row]=__fadd_rn(sum[0],bias[row]);
}

struct ResidentGpt {
    void *block=nullptr;
    RbitnetGptConfig cfg;
    RbitnetLlamaMatrix head;
    std::vector<RbitnetGptLayer> layers;
    std::vector<void*> allocations;
    std::vector<float*> keys,values;
    float *x=nullptr,*h=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attn=nullptr,*projection=nullptr,*router=nullptr;
    float *norm=nullptr,*frequency=nullptr,*phases=nullptr,*logits=nullptr,*maxima=nullptr,*maximum=nullptr,*scratch=nullptr;
    unsigned *position=nullptr,*ids=nullptr,*token=nullptr;
    uint64_t identity=gpt_identity();
    unsigned filled=0,host_position=0,next_layer=0;
    bool segmented=false,prepared=false,token_started=false,output_ready=false;
    unsigned *selected_ids=nullptr;float *selected_probabilities=nullptr;
    std::vector<cudaGraph_t> segment_graphs;
    std::vector<cudaGraphExec_t> segment_executable;
    cudaStream_t stream=nullptr;
    cudaGraph_t graphs[3]={};cudaGraphExec_t executable[3]={};
    ~ResidentGpt() {
        if(stream)cudaStreamSynchronize(stream);
        if(block) {
            if(segmented)gpt_segmented_block_destroy(block);
            else gpt_block_destroy(block);
        }
        for(auto p:executable)if(p)cudaGraphExecDestroy(p);
        for(auto p:segment_executable)if(p)cudaGraphExecDestroy(p);
        for(auto p:segment_graphs)if(p)cudaGraphDestroy(p);
        for(auto p:graphs)if(p)cudaGraphDestroy(p);
        for(auto p:allocations)cudaFree(p);
        if(stream)cudaStreamDestroy(stream);
    }
    template<typename T> bool alloc(T *&p,size_t n,const T *host=nullptr) {
        if(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))!=cudaSuccess)return false;
        allocations.push_back(p);
        return !host || (cudaMemcpyAsync(p,host,n*sizeof(T),cudaMemcpyHostToDevice,stream)==cudaSuccess
            && cudaStreamSynchronize(stream)==cudaSuccess);
    }
    template<typename T> bool alloc_kv(T *&p,size_t n) {
        MemoryCategoryScope category(MemoryKv);return alloc(p,n);
    }
    bool copy(const float *&p,size_t n) {float *device=nullptr;if(!p)return false;if(!alloc(device,n,p))return false;p=device;return true;}
    void matrix(const RbitnetLlamaMatrix &m,const float *in,float *out) {
        QuantKind kind;resident_kind(m.type,kind);
        launch_quant_kernel(kind,m.weights,m.row_bytes,in,m.cols,m.rows,m.rows,out,stream);
    }
    void bias(float *out,const float *b,unsigned n) {resident_add<<<(n+255)/256,256,0,stream>>>(out,b,n);}
    void normalize(float *input,const float *norm,float *out,const float *residual=nullptr) {
        if(cfg.ordered)launch_gpt_ordered_norm(input,norm,cfg.epsilon,cfg.embd,out,residual,1,stream);
        else resident_norm<<<1,256,0,stream>>>(input,norm,cfg.epsilon,cfg.embd,out,residual);
    }
    void project_qkv(const RbitnetGptLayer &l) {
        if (ordered_tile_enabled() && l.q.type==6 && l.k.type==6 && (l.v.type==6 || l.v.type==8)
            && cfg.embd%32==0 && !(l.q.row_bytes%2 || l.k.row_bytes%2 || l.v.row_bytes%2)
            && !((uintptr_t(l.q.weights)|uintptr_t(l.k.weights)|uintptr_t(l.v.weights))&1)) {
            const unsigned blocks=(l.q.rows+l.k.rows+l.v.rows+3)/4;
            if (l.v.type==6)
                gpt_qkv_decode<QuantKind::Q5_0><<<blocks,128,0,stream>>>(
                    l.q,l.k,l.v,h,l.q_bias,l.k_bias,l.v_bias,q,k,v);
            else
                gpt_qkv_decode<QuantKind::Q8_0><<<blocks,128,0,stream>>>(
                    l.q,l.k,l.v,h,l.q_bias,l.k_bias,l.v_bias,q,k,v);
        } else {
            matrix(l.q,h,q);bias(q,l.q_bias,l.q.rows);
            matrix(l.k,h,k);bias(k,l.k_bias,l.k.rows);
            matrix(l.v,h,v);bias(v,l.v_bias,l.v.rows);
        }
    }
    void enqueue(unsigned mode,float *trace=nullptr) {
        const auto &c=cfg;unsigned ks=c.kv_heads*c.head_dim;
        for(unsigned il=0;il<c.layers;il++) {
            const auto &l=layers[il];
            normalize(x,l.attn_norm,h);
            project_qkv(l);
            if(c.rotary)gpt_rope<<<((c.heads+c.kv_heads)*(c.rotary/2)+255)/256,256,0,stream>>>(q,k,frequency,position,c.heads,c.kv_heads,c.head_dim,c.rotary,c.rope_magnitude,phases);
            gpt_write_kv<<<(ks+255)/256,256,0,stream>>>(k,v,keys[il],values[il],position,ks);
            unsigned window=il%2==0?c.window:0;
            float scale=1.0f/sqrtf(float(c.head_dim));
            if(c.split)launch_split_attention(keys[il],values[il],q,position,c.kv_heads,c.heads,c.head_dim,window,scale,c.capacity,1,scratch,attn,stream,l.sinks);
            else resident_attention<<<c.heads,128,size_t(c.capacity)*sizeof(float),stream>>>(keys[il],values[il],q,position,c.kv_heads,c.heads,c.head_dim,window,scale,attn,l.sinks);
            matrix(l.out,attn,projection);bias(projection,l.out_bias,c.embd);
            normalize(x,l.ffn_norm,h,projection);
            if(c.ordered && l.router.type==0)launch_gpt_router_matrix(l.router,h,c.embd,c.experts,c.ordered,1,router,stream);
            else matrix(l.router,h,router);
            bias(router,l.router_bias,c.experts);
            auto *moe=static_cast<ResidentMoe*>(l.moe);
            gpt_router<<<1,gpt_router_threads(c.experts),0,stream>>>(router,l.selection_bias,c.experts,c.used,c.weight_scale,moe->experts,moe->probabilities,c.ordered!=0);
            auto previous_stream=moe->stream;auto *previous_input=moe->input,*previous_output=moe->output;
            moe->stream=stream;moe->input=h;moe->output=projection;moe->enqueue();
            moe->stream=previous_stream;moe->input=previous_input;moe->output=previous_output;
            resident_add<<<(c.embd+255)/256,256,0,stream>>>(x,projection,c.embd);
            if(trace)gpt_trace_layer<<<(c.embd+255)/256,256,0,stream>>>(x,router,moe->experts,c.embd,c.experts,c.used,trace+size_t(il)*(c.embd+c.experts+c.used));
        }
        if(mode) {
            normalize(x,norm,h);matrix(head,h,logits);
        }
        if(mode==2) {
            unsigned blocks=(c.vocab+255)/256;
            resident_argmax<<<blocks,256,0,stream>>>(logits,nullptr,c.vocab,maxima,ids);
            resident_argmax<<<1,256,0,stream>>>(maxima,ids,blocks,maximum,token);
        }
    }
    void enqueue_prepare(unsigned il) {
        const auto &c=cfg;unsigned ks=c.kv_heads*c.head_dim;
        const auto &l=layers[il];
            normalize(x,l.attn_norm,h);
            project_qkv(l);
            if(c.rotary)gpt_rope<<<((c.heads+c.kv_heads)*(c.rotary/2)+255)/256,256,0,stream>>>(q,k,frequency,position,c.heads,c.kv_heads,c.head_dim,c.rotary,c.rope_magnitude,phases);
            gpt_write_kv<<<(ks+255)/256,256,0,stream>>>(k,v,keys[il],values[il],position,ks);
            unsigned window=il%2==0?c.window:0;
            float scale=1.0f/sqrtf(float(c.head_dim));
            if(c.split)launch_split_attention(keys[il],values[il],q,position,c.kv_heads,c.heads,c.head_dim,window,scale,c.capacity,1,scratch,attn,stream,l.sinks);
            else resident_attention<<<c.heads,128,size_t(c.capacity)*sizeof(float),stream>>>(keys[il],values[il],q,position,c.kv_heads,c.heads,c.head_dim,window,scale,attn,l.sinks);
            matrix(l.out,attn,projection);bias(projection,l.out_bias,c.embd);
            normalize(x,l.ffn_norm,h,projection);
            if(c.ordered && l.router.type==0)launch_gpt_router_matrix(l.router,h,c.embd,c.experts,c.ordered,1,router,stream);
            else matrix(l.router,h,router);
            bias(router,l.router_bias,c.experts);
            gpt_router<<<1,gpt_router_threads(c.experts),0,stream>>>(router,l.selection_bias,c.experts,c.used,c.weight_scale,
                selected_ids,selected_probabilities,c.ordered!=0);
    }
    void enqueue_finish(unsigned il,bool cpu) {
        if(!cpu) {
            auto *m=static_cast<ResidentMoe*>(layers[il].moe);
            cudaMemcpyAsync(m->experts,selected_ids,cfg.used*sizeof(unsigned),cudaMemcpyDeviceToDevice,stream);
            cudaMemcpyAsync(m->probabilities,selected_probabilities,cfg.used*sizeof(float),cudaMemcpyDeviceToDevice,stream);
            auto previous_stream=m->stream;auto *previous_input=m->input,*previous_output=m->output;
            m->stream=stream;m->input=h;m->output=projection;m->enqueue();
            m->stream=previous_stream;m->input=previous_input;m->output=previous_output;
        }
        resident_add<<<(cfg.embd+255)/256,256,0,stream>>>(x,projection,cfg.embd);
    }
    void enqueue_head(unsigned mode) {
        const auto &c=cfg;
        if(mode) {
            normalize(x,norm,h);matrix(head,h,logits);
        }
        if(mode==2) {
            unsigned blocks=(c.vocab+255)/256;
            resident_argmax<<<blocks,256,0,stream>>>(logits,nullptr,c.vocab,maxima,ids);
            resident_argmax<<<1,256,0,stream>>>(maxima,ids,blocks,maximum,token);
        }
    }
    template<typename Fn> bool launch_segment(unsigned slot,Fn enqueue) {
        if(!cfg.graphs) {enqueue();return cudaGetLastError()==cudaSuccess;}
        if(!segment_executable[slot]) {
            if(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)return false;
            enqueue();
            if(cudaStreamEndCapture(stream,&segment_graphs[slot])!=cudaSuccess
                || cudaGraphInstantiate(&segment_executable[slot],segment_graphs[slot],0)!=cudaSuccess)return false;
        }
        return cudaGraphLaunch(segment_executable[slot],stream)==cudaSuccess && cudaGetLastError()==cudaSuccess;
    }
};
int gpt_step(ResidentGpt *r,const float *input,unsigned pos,unsigned mode,float *out,unsigned *id,bool hidden=false) {
    if(!r || r->segmented || !input || mode>2 || pos>=r->cfg.capacity || (mode==1 && !out) || (mode==2 && !id) || (hidden && !out))return 1;
    NativeCallCompletion completion(r->stream);
    if(pos==0)r->filled=0;if(pos!=r->filled)return 2;
    if(cudaMemcpyAsync(r->x,input,r->cfg.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess
        || cudaMemcpyAsync(r->position,&pos,sizeof(pos),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 3;
    if(r->cfg.graphs) {
        if(!r->executable[mode]) {
            if(cudaStreamBeginCapture(r->stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)return 4;
            r->enqueue(mode);
            if(cudaStreamEndCapture(r->stream,&r->graphs[mode])!=cudaSuccess
                || cudaGraphInstantiate(&r->executable[mode],r->graphs[mode],0)!=cudaSuccess)return 5;
        }
        if(cudaGraphLaunch(r->executable[mode],r->stream)!=cudaSuccess)return 6;
    } else r->enqueue(mode);
    if(cudaGetLastError()!=cudaSuccess
        || (hidden && cudaMemcpyAsync(out,r->x,r->cfg.embd*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)
        || (mode==1 && cudaMemcpyAsync(out,r->logits,r->cfg.vocab*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)
        || (mode==2 && cudaMemcpyAsync(id,r->token,sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)
        || cudaStreamSynchronize(r->stream)!=cudaSuccess)return 7;
    r->filled=pos+1;completion.dismiss();return 0;
}
}
extern "C" {
static void *gpt_create(const RbitnetGptConfig *c,const RbitnetGptLayer *layers,
    const RbitnetLlamaMatrix *head,const float *norm,const float *frequency,bool segmented) {
    if(!c || !layers || !head || !norm || (c->rotary && !frequency) || !c->embd || c->embd>32768
        || !c->vocab || c->vocab>1048576 || !c->layers || c->layers>256 || !c->heads || c->heads>128
        || !c->kv_heads || c->heads%c->kv_heads || !c->head_dim || c->head_dim>512 || c->rotary>c->head_dim
        || c->rotary%2 || !c->capacity || c->capacity>8192 || !c->experts || c->experts>128
        || !c->used || c->used>c->experts || c->graphs>1 || c->split>1 || (c->ordered!=0 && c->ordered!=8 && c->ordered!=16)
        || !isfinite(c->epsilon) || c->epsilon<=0 || !isfinite(c->rope_magnitude) || c->rope_magnitude<=0
        || !isfinite(c->weight_scale) || !qwen_matrix_valid(*head,c->embd,c->vocab))return nullptr;
    unsigned qs=c->heads*c->head_dim,ks=c->kv_heads*c->head_dim;
    for(unsigned i=0;i<c->layers;i++) {
        const auto &l=layers[i];auto *m=static_cast<ResidentMoe*>(l.moe);
        if((!segmented && (!m || m->dynamic)) || (m && (m->cfg.embd!=c->embd || m->cfg.experts!=c->experts || m->cfg.used!=c->used || !m->cfg.oai))
            || !l.attn_norm || !l.ffn_norm || !l.q_bias || !l.k_bias || !l.v_bias || !l.out_bias || !l.router_bias || !l.sinks
            || !qwen_matrix_valid(l.q,c->embd,qs) || !qwen_matrix_valid(l.k,c->embd,ks) || !qwen_matrix_valid(l.v,c->embd,ks)
            || !qwen_matrix_valid(l.out,qs,c->embd) || !qwen_matrix_valid(l.router,c->embd,c->experts))return nullptr;
        // Complete any work on the borrowed stream before capturing on ours.
        if(m && cudaStreamSynchronize(m->stream)!=cudaSuccess)return nullptr;
    }
    auto *r=new(std::nothrow) ResidentGpt;if(!r)return nullptr;r->cfg=*c;r->head=*head;r->layers.assign(layers,layers+c->layers);
    if(!r->identity) {delete r;return nullptr;}
    r->segmented=segmented;
    if(segmented) {
        r->segment_graphs.resize(size_t(c->layers)*3+3,nullptr);
        r->segment_executable.resize(r->segment_graphs.size(),nullptr);
    }
    unsigned maxima=(c->vocab+255)/256;
    if(cudaStreamCreateWithFlags(&r->stream,cudaStreamNonBlocking)!=cudaSuccess || !r->alloc(r->x,c->embd) || !r->alloc(r->h,c->embd)
        || !r->alloc(r->q,qs) || !r->alloc(r->k,ks) || !r->alloc(r->v,ks) || !r->alloc(r->attn,qs)
        || !r->alloc(r->projection,c->embd) || !r->alloc(r->router,c->experts) || !r->alloc(r->norm,c->embd,norm)
        || (c->rotary && !r->alloc(r->frequency,c->rotary/2,frequency)) || !r->alloc(r->position,1)
        || !r->alloc(r->logits,c->vocab) || !r->alloc(r->maxima,maxima) || !r->alloc(r->ids,maxima)
        || !r->alloc(r->maximum,1) || !r->alloc(r->token,1)
        || (segmented && (!r->alloc(r->selected_ids,c->used) || !r->alloc(r->selected_probabilities,c->used)))
        || (c->split && !r->alloc(r->scratch,size_t(c->heads)*((c->capacity+attention_tile-1)/attention_tile)*(c->head_dim+2)))) {delete r;return nullptr;}
    if(c->ordered && c->rotary) {
        std::vector<float> phase(size_t(c->capacity)*c->rotary);
        for(unsigned pos=0;pos<c->capacity;pos++)for(unsigned i=0;i<c->rotary/2;i++) {
            float angle=float(pos)*frequency[i];size_t offset=(size_t(pos)*(c->rotary/2)+i)*2;
            phase[offset]=sinf(angle);phase[offset+1]=cosf(angle);
        }
        if(!r->alloc(r->phases,phase.size(),phase.data())) {delete r;return nullptr;}
    }
    for(auto &l:r->layers) {
        float *key=nullptr,*value=nullptr;
        if(!r->alloc_kv(key,size_t(c->capacity)*ks) || !r->alloc_kv(value,size_t(c->capacity)*ks)
            || !r->copy(l.attn_norm,c->embd) || !r->copy(l.ffn_norm,c->embd) || !r->copy(l.q_bias,qs)
            || !r->copy(l.k_bias,ks) || !r->copy(l.v_bias,ks) || !r->copy(l.out_bias,c->embd)
            || !r->copy(l.router_bias,c->experts) || !r->copy(l.sinks,c->heads)
            || (l.selection_bias && !r->copy(l.selection_bias,c->experts))) {delete r;return nullptr;}
        r->keys.push_back(key);r->values.push_back(value);
    }
    return r;
}
void *rbitnet_cuda_gpt_full_create(const RbitnetGptConfig *c,const RbitnetGptLayer *layers,
    const RbitnetLlamaMatrix *head,const float *norm,const float *frequency) {
    return gpt_create(c,layers,head,norm,frequency,false);
}
void *rbitnet_cuda_gpt_segmented_create(const RbitnetGptConfig *c,const RbitnetGptLayer *layers,
    const RbitnetLlamaMatrix *head,const float *norm,const float *frequency) {
    return gpt_create(c,layers,head,norm,frequency,true);
}
int rbitnet_cuda_gpt_segmented_begin(void *context,const float *embedding,unsigned pos) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !r->segmented || !embedding || pos>=r->cfg.capacity || pos>r->filled)return 1;
    NativeCallCompletion completion(r->stream);
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 2;
    r->host_position=pos;r->next_layer=0;r->prepared=false;r->token_started=false;r->output_ready=false;r->filled=pos;
    if(cudaMemcpyAsync(r->x,embedding,r->cfg.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess
        || cudaMemcpyAsync(r->position,&r->host_position,sizeof(unsigned),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 2;
    int status=completion.complete(0,2);if(!status)r->token_started=true;return status;
}
int rbitnet_cuda_gpt_segmented_prepare(void *context,unsigned il,unsigned *ids,float *probabilities) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !r->segmented || !r->token_started || !ids || !probabilities || il>=r->cfg.layers || il!=r->next_layer || r->prepared)return 1;
    NativeCallCompletion completion(r->stream);
    if(!r->launch_segment(il*3,[&]{r->enqueue_prepare(il);}))return 2;
    if(cudaMemcpyAsync(ids,r->selected_ids,r->cfg.used*sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess
        || cudaMemcpyAsync(probabilities,r->selected_probabilities,r->cfg.used*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess
        || cudaStreamSynchronize(r->stream)!=cudaSuccess)return 3;
    r->prepared=true;completion.dismiss();return 0;
}
int rbitnet_cuda_gpt_segmented_ffn_input(void *context,float *input) {
    auto *r=static_cast<ResidentGpt*>(context);if(!r || !r->segmented || !input || !r->prepared)return 1;
    NativeCallCompletion completion(r->stream);
    return completion.complete(cudaMemcpyAsync(input,r->h,r->cfg.embd*sizeof(float),cudaMemcpyDeviceToHost,r->stream)==cudaSuccess?0:2,2);
}
int rbitnet_cuda_gpt_segmented_finish(void *context,unsigned il,const void *const *selected,const float *cpu_routed) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !r->segmented || il>=r->cfg.layers || il!=r->next_layer || !r->prepared)return 1;
    NativeCallCompletion completion(r->stream);
    if(cpu_routed) {
        if(cudaMemcpyAsync(r->projection,cpu_routed,r->cfg.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 2;
    } else {
        auto *m=static_cast<ResidentMoe*>(r->layers[il].moe);
        if(!m || (m->dynamic && !selected))return 1;
        if(m->dynamic) {
            for(unsigned i=0;i<3*r->cfg.used;i++)if(!selected[i])return 1;
            if(cudaMemcpyAsync(m->selected,selected,3*r->cfg.used*sizeof(void*),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 2;
        }
    }
    if(!r->launch_segment(il*3+(cpu_routed?2:1),[&]{r->enqueue_finish(il,cpu_routed!=nullptr);})
        || cudaStreamSynchronize(r->stream)!=cudaSuccess)return 3;
    r->prepared=false;r->next_layer++;if(r->next_layer==r->cfg.layers)r->filled=r->host_position+1;
    completion.dismiss();return 0;
}
int rbitnet_cuda_gpt_segmented_end(void *context,unsigned mode,float *logits,unsigned *token) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !r->segmented || !r->token_started || mode>2 || r->prepared || r->next_layer!=r->cfg.layers
        || (mode==1 && !logits) || (mode==2 && !token))return 1;
    NativeCallCompletion completion(r->stream);
    if(!r->launch_segment(r->cfg.layers*3+mode,[&]{r->enqueue_head(mode);}))return 2;
    if(mode==1 && cudaMemcpyAsync(logits,r->logits,r->cfg.vocab*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 3;
    if(mode==2 && cudaMemcpyAsync(token,r->token,sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 3;
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 3;
    r->token_started=false;r->output_ready=true;completion.dismiss();return 0;
}
void rbitnet_cuda_gpt_snapshot_destroy(void *snapshot) {delete static_cast<GptSnapshot*>(snapshot);}
void *rbitnet_cuda_gpt_snapshot(void *context,unsigned length) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !length || length>r->filled || r->prepared
        || (r->segmented && (r->token_started || r->next_layer!=r->cfg.layers)))return nullptr;
    auto *s=new(std::nothrow) GptSnapshot;if(!s)return nullptr;
    s->owner=r->identity;s->layers=r->cfg.layers;
    s->width=r->cfg.kv_heads*r->cfg.head_dim;s->length=length;
    size_t words=size_t(length)*s->width;
    {MemoryCategoryScope category(MemoryPrefix);
        if(cudaMalloc(reinterpret_cast<void**>(&s->data),size_t(s->layers)*2*words*sizeof(float))!=cudaSuccess) {delete s;return nullptr;}}
    for(unsigned il=0;il<s->layers;il++) {
        if(cudaMemcpyAsync(s->data+size_t(il)*2*words,r->keys[il],words*sizeof(float),cudaMemcpyDeviceToDevice,r->stream)!=cudaSuccess
            || cudaMemcpyAsync(s->data+(size_t(il)*2+1)*words,r->values[il],words*sizeof(float),cudaMemcpyDeviceToDevice,r->stream)!=cudaSuccess) {
            cudaStreamSynchronize(r->stream);delete s;return nullptr;
        }
    }
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess) {delete s;return nullptr;}
    return s;
}
int rbitnet_cuda_gpt_restore(void *context,const void *snapshot,unsigned length) {
    auto *r=static_cast<ResidentGpt*>(context);auto *s=static_cast<const GptSnapshot*>(snapshot);
    if(!r || !s || s->owner!=r->identity || s->layers!=r->cfg.layers || s->width!=r->cfg.kv_heads*r->cfg.head_dim
        || !length || length>s->length || length>r->cfg.capacity)return 1;
    NativeCallCompletion completion(r->stream);
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 2;
    // Restoring KV does not restore the last-token activation. Never expose
    // a previously completed token as the hidden state of this prefix.
    r->output_ready=false;
    size_t words=size_t(length)*s->width,source_words=size_t(s->length)*s->width;
    for(unsigned il=0;il<s->layers;il++) {
        if(cudaMemcpyAsync(r->keys[il],s->data+size_t(il)*2*source_words,words*sizeof(float),cudaMemcpyDeviceToDevice,r->stream)!=cudaSuccess
            || cudaMemcpyAsync(r->values[il],s->data+(size_t(il)*2+1)*source_words,words*sizeof(float),cudaMemcpyDeviceToDevice,r->stream)!=cudaSuccess) {
            cudaStreamSynchronize(r->stream);return 2;
        }
    }
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 2;
    r->filled=length;r->next_layer=r->cfg.layers;r->prepared=false;r->token_started=false;completion.dismiss();return 0;
}
int rbitnet_cuda_gpt_segmented_hidden_check(void *context,float *hidden) {
    auto *r=static_cast<ResidentGpt*>(context);
    if(!r || !r->segmented || !hidden || !r->output_ready || r->prepared || r->token_started || r->next_layer!=r->cfg.layers)return 1;
    NativeCallCompletion completion(r->stream);
    return completion.complete(cudaMemcpyAsync(hidden,r->x,r->cfg.embd*sizeof(float),cudaMemcpyDeviceToHost,r->stream)==cudaSuccess?0:2,2);
}

void rbitnet_cuda_gpt_full_destroy(void *p) {delete static_cast<ResidentGpt*>(p);}
int rbitnet_cuda_gpt_full_step(void *p,const float *input,unsigned pos,unsigned mode,float *out,unsigned *id) {
    return gpt_step(static_cast<ResidentGpt*>(p),input,pos,mode,out,id);
}
int rbitnet_cuda_gpt_full_hidden_check(void *p,const float *input,unsigned pos,float *out) {
    return gpt_step(static_cast<ResidentGpt*>(p),input,pos,0,out,nullptr,true);
}
int rbitnet_cuda_gpt_full_layers_check(void *p,const float *input,unsigned pos,float *out) {
    auto *r=static_cast<ResidentGpt*>(p);if(!r || r->segmented || !input || !out || pos>=r->cfg.capacity || (pos && pos!=r->filled))return 1;
    if(!pos)r->filled=0;
    float *trace=nullptr;size_t bytes=size_t(r->cfg.layers)*(r->cfg.embd+r->cfg.experts+r->cfg.used)*sizeof(float);
    if(cudaMalloc(reinterpret_cast<void**>(&trace),bytes)!=cudaSuccess)return 2;
    int status=0;
    if(cudaMemcpyAsync(r->x,input,r->cfg.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess
        || cudaMemcpyAsync(r->position,&pos,sizeof(pos),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)status=3;
    if(!status) {
        r->enqueue(0,trace);
        if(cudaGetLastError()!=cudaSuccess || cudaMemcpyAsync(out,trace,bytes,cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess
            || cudaStreamSynchronize(r->stream)!=cudaSuccess)status=4;
    }
    cudaFree(trace);if(!status)r->filled=pos+1;return status;
}
int rbitnet_cuda_gpt_router_check(const float *raw,const float *bias,unsigned count,unsigned used,float scale,unsigned *ids,float *probs) {
    if(!raw || !ids || !probs || !count || count>128 || !used || used>count || !isfinite(scale))return 1;
    ResidentGpt r;
    float *device_raw=nullptr,*device_bias=nullptr,*device_prob=nullptr;unsigned *device_ids=nullptr;
    if(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking)!=cudaSuccess || !r.alloc(device_raw,count,raw)
        || (bias && !r.alloc(device_bias,count,bias)) || !r.alloc(device_prob,used) || !r.alloc(device_ids,used))return 2;
    gpt_router<<<1,gpt_router_threads(count),0,r.stream>>>(device_raw,device_bias,count,used,scale,device_ids,device_prob);
    if(cudaGetLastError()!=cudaSuccess || cudaMemcpyAsync(ids,device_ids,used*sizeof(unsigned),cudaMemcpyDeviceToHost,r.stream)!=cudaSuccess
        || cudaMemcpyAsync(probs,device_prob,used*sizeof(float),cudaMemcpyDeviceToHost,r.stream)!=cudaSuccess
        || cudaStreamSynchronize(r.stream)!=cudaSuccess)return 3;return 0;
}
}
