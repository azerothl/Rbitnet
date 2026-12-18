// SPDX-License-Identifier: MIT
// Private streams and state per runtime: no mutable model state is process-global.
#include <vector>
#include <new>
#include "split_attention.cuh"
#include "kv_storage.cuh"
#include "paged_pool.cuh"
#include "paged_kernels.cuh"
#include "llama_tiled_attention_f32.cuh"

namespace {
void launch_ordered_gemm(QuantKind,const uint8_t*,size_t,const float*,unsigned,unsigned,unsigned,float*,cudaStream_t,unsigned);

// The 1B and 8B MMQ profiles also use fixed widths for resident decode.
// Keep one warp per row and exactly the same per-lane FMAs and reduction as
// quant_row_dots. The fixed shapes avoid a per-row batch division.
template<QuantKind kind, unsigned cols>
__global__ void llama_fixed_matvec(const uint8_t *__restrict__ weights, size_t row_bytes,
    const float *__restrict__ x, float *__restrict__ output) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const auto *w = weights + size_t(row) * row_bytes;
    float sum = 0.0f;
    if constexpr (kind == QuantKind::Q4_K) {
        const unsigned shift = lane & 24;
        #pragma unroll 2
        for (unsigned block = 0; block < cols / 256; ++block) {
            const auto *b = w + block * 144;
            // Each eight-lane group reads one byte of every packed scale word.
            const uint4 header = *reinterpret_cast<const uint4 *>(b);
            const float d = fp16_bits_to_f32(uint16_t(header.x));
            const float dm = fp16_bits_to_f32(uint16_t(header.x >> 16));
            const unsigned a = header.y >> shift, m = header.z >> shift, t = header.w >> shift;
            #pragma unroll
            for (unsigned step = 0; step < 2; ++step) {
                const unsigned sc = step ? (t & 15) | ((a >> 2) & 48) : a & 63;
                const unsigned mn = step ? ((t >> 4) & 15) | ((m >> 2) & 48) : m & 63;
                const float scale = d * float(sc), minimum = dm * float(mn);
                const auto *codes = reinterpret_cast<const uint32_t *>(b + 16 + step * 64);
                const unsigned packed = codes[(lane / 16) * 8 + lane % 8] >> ((lane & 8) / 2);
                const float4 v = reinterpret_cast<const float4 *>(x)[block * 64 + step * 32 + lane];
                #pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    const float q = float((packed >> (8 * k)) & 15);
                    const float value = __fsub_rn(__fmul_rn(scale, q), minimum);
                    sum = fmaf(value, k == 0 ? v.x : k == 1 ? v.y : k == 2 ? v.z : v.w, sum);
                }
            }
        }
        #pragma unroll
        for (unsigned shift = 16; shift; shift /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, shift);
    } else {
        sum = quant_row_dot<kind>(w, x, cols);
    }
    if (!lane) output[row] = sum;
}

template<unsigned cols>
static bool launch_llama_fixed_matvec(QuantKind kind, const RbitnetLlamaMatrix &m,
    const float *x, float *y, cudaStream_t stream) {
    const auto *w = static_cast<const uint8_t *>(m.weights);
    if (m.rows % 4 || reinterpret_cast<uintptr_t>(x) % 16) return false;
    if (kind == QuantKind::Q4_K && !(reinterpret_cast<uintptr_t>(w) % 16) && !(m.row_bytes % 16))
        llama_fixed_matvec<QuantKind::Q4_K, cols><<<m.rows / 4, 128, 0, stream>>>(w, m.row_bytes, x, y);
    else if (kind == QuantKind::Q6_K)
        llama_fixed_matvec<QuantKind::Q6_K, cols><<<m.rows / 4, 128, 0, stream>>>(w, m.row_bytes, x, y);
    else
        return false;
    return true;
}

__global__ void resident_norm(float *x,const float *weights,float epsilon,unsigned n,float *y,const float *residual=nullptr) {
    x+=size_t(blockIdx.x)*n;y+=size_t(blockIdx.x)*n;if(residual)residual+=size_t(blockIdx.x)*n;
    __shared__ float sums[8];
    const unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
    float total=0;
    for(unsigned i=tid;i<n;i+=blockDim.x) {float value=x[i];if(residual) {value+=residual[i];x[i]=value;} total+=value*value;}
    for(int shift=16;shift;shift/=2)total+=__shfl_down_sync(0xffffffff,total,shift);
    if(lane==0)sums[warp]=total;
    __syncthreads();
    if(tid==0) {total=0;for(unsigned i=0;i<blockDim.x/32;i++)total+=sums[i];sums[0]=1.0f/sqrtf(total/n+epsilon);}
    __syncthreads();
    for(unsigned i=tid;i<n;i+=blockDim.x)y[i]=(x[i]*sums[0])*weights[i];
}
__global__ void resident_add(float *x,const float *y,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)x[i]+=y[i];
}
__global__ void resident_silu(float *gate,const float *up,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {float g=gate[i];gate[i]=(g/(1.0f+expf(-g)))*up[i];}
}
__global__ void resident_rope_kv(float *q,float *k,const float *v,float *cache_k,float *cache_v,
    const float *frequency,const unsigned *position,unsigned heads,unsigned kv_heads,unsigned dim,unsigned rotary) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    unsigned pos=*position+blockIdx.y, pairs=dim/2;
    q+=size_t(blockIdx.y)*heads*dim;k+=size_t(blockIdx.y)*kv_heads*dim;v+=size_t(blockIdx.y)*kv_heads*dim;
    if(i<(heads+kv_heads)*pairs) {
        unsigned head=i/pairs,j=i%pairs;
        float *src=head<heads?q+head*dim:k+(head-heads)*dim;
        float a=src[2*j],b=src[2*j+1];
        if(2*j<rotary) {float angle=pos*frequency[j],s=sinf(angle),c=cosf(angle);src[2*j]=a*c-b*s;src[2*j+1]=a*s+b*c;}
        if(head>=heads) {
            size_t offset=size_t(pos)*kv_heads*dim+(head-heads)*dim+2*j;
            cache_k[offset]=src[2*j];cache_k[offset+1]=src[2*j+1];
            cache_v[offset]=v[(head-heads)*dim+2*j];cache_v[offset+1]=v[(head-heads)*dim+2*j+1];
        }
    }
}
__global__ void resident_attention(const float *k,const float *v,const float *q,const unsigned *position,
    unsigned kv_heads,unsigned heads,unsigned dim,unsigned window,float scale,float *y,const float *sinks=nullptr) {
    extern __shared__ float scores[];
    __shared__ float reductions[4];
    const unsigned tid=threadIdx.x,lane=tid&31,warp=tid/32;
    const unsigned head=blockIdx.x,kh=head/(heads/kv_heads),seq=*position+blockIdx.y+1;
    q+=size_t(blockIdx.y)*heads*dim;y+=size_t(blockIdx.y)*heads*dim;
    const unsigned first=window && seq>window?seq-window:0;
    for(unsigned p=first+warp;p<seq;p+=4) {
        float s=0;
        for(unsigned i=lane;i<dim;i+=32)s=fmaf(q[head*dim+i],k[size_t(p)*kv_heads*dim+kh*dim+i],s);
        for(int shift=16;shift;shift/=2)s+=__shfl_down_sync(0xffffffff,s,shift);
        if(lane==0)scores[p-first]=s*scale;
    }
    __syncthreads();
    float maximum=-CUDART_INF_F;
    for(unsigned i=tid;i<seq-first;i+=128)maximum=fmaxf(maximum,scores[i]);
    for(int shift=16;shift;shift/=2)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffff,maximum,shift));
    if(lane==0)reductions[warp]=maximum;
    __syncthreads();maximum=fmaxf(fmaxf(reductions[0],reductions[1]),fmaxf(reductions[2],reductions[3]));
    if(sinks)maximum=fmaxf(maximum,sinks[head]);
    __syncthreads();
    float sum=0;
    for(unsigned i=tid;i<seq-first;i+=128) {scores[i]=expf(scores[i]-maximum);sum+=scores[i];}
    for(int shift=16;shift;shift/=2)sum+=__shfl_down_sync(0xffffffff,sum,shift);
    if(lane==0)reductions[warp]=sum;
    __syncthreads();sum=reductions[0]+reductions[1]+reductions[2]+reductions[3];
    if(sinks)sum+=expf(sinks[head]-maximum);
    for(unsigned i=tid;i<dim;i+=128) {
        float output=0;
        for(unsigned p=first;p<seq;p++)output=fmaf(scores[p-first]/sum,v[size_t(p)*kv_heads*dim+kh*dim+i],output);
        y[head*dim+i]=output;
    }
}
__device__ bool resident_better(float value,unsigned id,float previous,unsigned previous_id) {
    if(isnan(value))value=-CUDART_INF_F;
    unsigned bits=__float_as_uint(value),old=__float_as_uint(previous);
    unsigned key=(bits&0x80000000u)?~bits:bits^0x80000000u;
    unsigned old_key=(old&0x80000000u)?~old:old^0x80000000u;
    return key>old_key || (key==old_key && id>previous_id);
}
__global__ void resident_argmax(const float *values,const unsigned *indices,unsigned n,float *maxima,unsigned *ids) {
    values+=size_t(blockIdx.y)*n;if(indices)indices+=size_t(blockIdx.y)*n;
    maxima+=size_t(blockIdx.y)*gridDim.x;ids+=size_t(blockIdx.y)*gridDim.x;
    __shared__ float scores[256];
    __shared__ unsigned tokens[256];
    unsigned tid=threadIdx.x,i=blockIdx.x*blockDim.x+tid;
    scores[tid]=-CUDART_INF_F; tokens[tid]=0;
    for(;i<n;i+=gridDim.x*blockDim.x) {
        float value=isnan(values[i])?-CUDART_INF_F:values[i];unsigned id=indices?indices[i]:i;
        if(resident_better(value,id,scores[tid],tokens[tid])) {scores[tid]=value;tokens[tid]=id;}
    }
    __syncthreads();
    // Match Rust total_cmp and Iterator::max_by (the last token wins ties).
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(tid<stride && resident_better(scores[tid+stride],tokens[tid+stride],scores[tid],tokens[tid])) {scores[tid]=scores[tid+stride];tokens[tid]=tokens[tid+stride];}
        __syncthreads();
    }
    if(tid==0) {maxima[blockIdx.x]=scores[0];ids[blockIdx.x]=tokens[0];}
}

bool resident_kind(unsigned ty,QuantKind &kind) {
    switch(ty) {
        case 0:kind=QuantKind::F32;break;case 2:kind=QuantKind::Q4_0;break;
        case 6:kind=QuantKind::Q5_0;break;case 8:kind=QuantKind::Q8_0;break;
        case 12:kind=QuantKind::Q4_K;break;case 13:kind=QuantKind::Q5_K;break;
        case 14:kind=QuantKind::Q6_K;break;case 39:kind=QuantKind::MXFP4;break;
        default:return false;
    }
    return true;
}
uint64_t llama_identity() {
    static std::mutex mutex;static uint64_t next=0;
    std::lock_guard<std::mutex> lock(mutex);
    if(next==std::numeric_limits<uint64_t>::max())return 0;
    return ++next;
}
#include "llama_q4k_q8_probe.cuh"
#include "llama_q4k_mmq.cuh"
#include "llama_q6k_q8_probe.cuh"

struct ResidentLlama {
    const uint64_t identity=llama_identity();
    LlamaBlock *block=nullptr;
    unsigned prefill_capacity=LlamaBlock::capacity;
    std::unique_ptr<Q4KQ8Probe> q4k_q8_probe;
    uint64_t q4k_mmq_layers = 0;
    unsigned q4k_mmq_tile = 64;
    unsigned q4k_mmq_calls = 0;
    unsigned q4k_mmq_fused_tile = 0;
    uint64_t q4k_mmq_fused_extra_layers = 0;
    unsigned q4k_mmq_fused_calls = 0;
    std::unique_ptr<Q4KQ8DownProbe> q4k_q8_down_probe;
    std::unique_ptr<Q6KQ8Probe> q6k_q8_probe;
    std::unique_ptr<PagedKvState> paged;
    RbitnetLlamaConfig cfg;
    std::vector<RbitnetLlamaLayer> layers;
    std::vector<unsigned char> batch_model_key;
    RbitnetLlamaMatrix output;
    std::vector<void*> allocations;
    float *x=nullptr,*h=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attn=nullptr,*projection=nullptr,*gate=nullptr,*up=nullptr,*logits=nullptr,*kv_k=nullptr,*kv_v=nullptr,*out_norm=nullptr,*frequency=nullptr,*maxima=nullptr,*maximum=nullptr;
    unsigned *position=nullptr,*ids=nullptr,*token=nullptr;
    float *attention_scratch=nullptr,*block_attention_scratch=nullptr;
    size_t attention_scratch_size=0;
    bool split_kv=false;
    bool tiled_prefill_attention=false;
    bool tf32_prefill=false;
    bool ordered_verify=false;
    unsigned tensor_gemm_calls=0;
    unsigned filled=0,kv_format=0;size_t kv_layer_bytes=0;unsigned *kv_invalid=nullptr;bool kv_poisoned=false;
    cudaStream_t stream=nullptr;
    cudaGraph_t graphs[3]={};
    cudaGraphExec_t executable[3]={};
    cudaGraph_t verify_graphs[2][LlamaBlock::verify_capacity+1]={};
    cudaGraphExec_t verify_executable[2][LlamaBlock::verify_capacity+1]={};
    bool use_graphs=true;
    ~ResidentLlama() {
        if(stream)cudaStreamSynchronize(stream);
        delete block;
        for(auto &modes:verify_executable)for(auto exec:modes)if(exec)cudaGraphExecDestroy(exec);
        for(auto &modes:verify_graphs)for(auto graph:modes)if(graph)cudaGraphDestroy(graph);
        for(auto exec:executable)if(exec)cudaGraphExecDestroy(exec);
        for(auto graph:graphs)if(graph)cudaGraphDestroy(graph);
        for(auto p:allocations)cudaFree(p);
        paged.reset();
        if(stream)cudaStreamDestroy(stream);
    }
    template<typename T> bool alloc(T *&ptr,size_t count,const T *host=nullptr) {
        if(cudaMalloc(reinterpret_cast<void**>(&ptr),count*sizeof(T))!=cudaSuccess)return false;
        allocations.push_back(ptr);
        return !host || (cudaMemcpyAsync(ptr,host,count*sizeof(T),cudaMemcpyHostToDevice,stream)==cudaSuccess
            && cudaStreamSynchronize(stream)==cudaSuccess);
    }
    template<typename T> bool alloc_kv(T *&ptr,size_t count) {
        MemoryCategoryScope category(MemoryKv);return alloc(ptr,count);
    }
    bool alloc_kv_bytes(float *&ptr,size_t bytes) {
        MemoryCategoryScope category(MemoryKv);
        if(!bytes || cudaMalloc(reinterpret_cast<void**>(&ptr),bytes)!=cudaSuccess)return false;
        allocations.push_back(ptr);return true;
    }
    template<unsigned Format,bool Paged> void encoded_layer_t(float *q,float *k,const float *v,unsigned layer,unsigned count,float *scratch,float *out) {
        EncodedKvView<Format,Paged> view{paged?nullptr:reinterpret_cast<float*>(reinterpret_cast<char*>(kv_k)+layer*kv_layer_bytes),
            paged?nullptr:reinterpret_cast<float*>(reinterpret_cast<char*>(kv_v)+layer*kv_layer_bytes),paged?paged->table_k:nullptr,paged?paged->table_v:nullptr,
            layer,cfg.layers,cfg.capacity,cfg.kv_heads,cfg.head_dim};
        launch_encoded_kv(view,q,k,v,frequency,position,cfg.heads,cfg.rotary,cfg.window,count,split_kv,scratch,out,kv_invalid,stream);
    }
    void encoded_layer(float *q,float *k,const float *v,unsigned layer,unsigned count,float *scratch,float *out) {
        if(kv_format==1) {if(paged)encoded_layer_t<1,true>(q,k,v,layer,count,scratch,out);else encoded_layer_t<1,false>(q,k,v,layer,count,scratch,out);}
        else {if(paged)encoded_layer_t<2,true>(q,k,v,layer,count,scratch,out);else encoded_layer_t<2,false>(q,k,v,layer,count,scratch,out);}
    }
    void matrix(const RbitnetLlamaMatrix &m,const float *input,float *result) {
        QuantKind kind; resident_kind(m.type,kind);
        if (q4k_mmq_layers && cfg.embd == 4096 && cfg.ffn == 14336 && cfg.layers == 32) {
            if (m.cols == 4096 && launch_llama_fixed_matvec<4096>(kind, m, input, result, stream)) return;
            if (m.cols == 14336 && launch_llama_fixed_matvec<14336>(kind, m, input, result, stream)) return;
        } else if (q4k_mmq_layers && cfg.embd == 2048 && cfg.ffn == 8192 && cfg.layers == 16) {
            if (m.cols == 2048 && launch_llama_fixed_matvec<2048>(kind, m, input, result, stream)) return;
            if (m.cols == 8192 && launch_llama_fixed_matvec<8192>(kind, m, input, result, stream)) return;
        }
        launch_quant_kernel(kind,m.weights,m.row_bytes,input,m.cols,m.rows,m.rows,result,stream);
    }
    void enqueue(unsigned mode) {
        size_t stride=size_t(cfg.kv_heads)*cfg.head_dim,layer_stride=stride*cfg.capacity;
        resident_norm<<<1,256,0,stream>>>(x,layers[0].attn_norm,cfg.epsilon,cfg.embd,h);
        for(unsigned il=0;il<cfg.layers;il++) {
            const auto &layer=layers[il];
            matrix(layer.q,h,q);matrix(layer.k,h,k);matrix(layer.v,h,v);
            if(kv_format)encoded_layer(q,k,v,il,1,attention_scratch,attn);
            else if(paged) {
                paged_resident_rope_kv<<<((cfg.heads+cfg.kv_heads)*(cfg.head_dim/2)+255)/256,256,0,stream>>>(q,k,v,paged->table_k,paged->table_v,il,frequency,position,cfg.heads,cfg.kv_heads,cfg.head_dim,cfg.rotary);
                if(split_kv)launch_paged_split_attention(paged->table_k,paged->table_v,il,q,position,cfg.kv_heads,cfg.heads,cfg.head_dim,cfg.window,1.0f/sqrtf(float(cfg.head_dim)),cfg.capacity,1,attention_scratch,attn,stream);
                else paged_resident_attention<<<cfg.heads,128,cfg.capacity*sizeof(float),stream>>>(paged->table_k,paged->table_v,il,q,position,cfg.kv_heads,cfg.heads,cfg.head_dim,cfg.window,1.0f/sqrtf(float(cfg.head_dim)),attn);
            } else {
            resident_rope_kv<<<((cfg.heads+cfg.kv_heads)*(cfg.head_dim/2)+255)/256,256,0,stream>>>(q,k,v,kv_k+il*layer_stride,kv_v+il*layer_stride,frequency,position,cfg.heads,cfg.kv_heads,cfg.head_dim,cfg.rotary);
            if(split_kv)launch_split_attention(kv_k+il*layer_stride,kv_v+il*layer_stride,q,position,cfg.kv_heads,cfg.heads,cfg.head_dim,cfg.window,1.0f/sqrtf(float(cfg.head_dim)),cfg.capacity,1,attention_scratch,attn,stream);
            else resident_attention<<<cfg.heads,128,cfg.capacity*sizeof(float),stream>>>(kv_k+il*layer_stride,kv_v+il*layer_stride,q,position,cfg.kv_heads,cfg.heads,cfg.head_dim,cfg.window,1.0f/sqrtf(float(cfg.head_dim)),attn);
            }
            matrix(layer.out,attn,projection);
            resident_norm<<<1,256,0,stream>>>(x,layer.ffn_norm,cfg.epsilon,cfg.embd,h,projection);
            matrix(layer.gate,h,gate);matrix(layer.up,h,up);
            resident_silu<<<(cfg.ffn+255)/256,256,0,stream>>>(gate,up,cfg.ffn);
            matrix(layer.down,gate,projection);
            if(il+1<cfg.layers)resident_norm<<<1,256,0,stream>>>(x,layers[il+1].attn_norm,cfg.epsilon,cfg.embd,h,projection);
            else if(mode)resident_norm<<<1,256,0,stream>>>(x,out_norm,cfg.epsilon,cfg.embd,h,projection);
            else resident_add<<<(cfg.embd+255)/256,256,0,stream>>>(x,projection,cfg.embd);
        }
        if(mode)matrix(output,h,logits);
        if(mode==2) {
            unsigned blocks=(cfg.vocab+255)/256;
            resident_argmax<<<blocks,256,0,stream>>>(logits,nullptr,cfg.vocab,maxima,ids);
            resident_argmax<<<1,256,0,stream>>>(maxima,ids,blocks,maximum,token);
        }
    }
};
bool llama_paged_variant(ResidentLlama *r) {
    if(!r->paged)return true;
    auto &pool=*r->paged->pool;std::lock_guard<std::mutex> lock(pool.mutex);
    if(pool.split!=r->split_kv)return false;
    if(pool.tf32_mode<0)pool.tf32_mode=r->tf32_prefill;
    return pool.tf32_mode==int(r->tf32_prefill);
}
struct LlamaSnapshot {
    std::unique_ptr<PagedKvSnapshot> paged;
    uint64_t owner=0;
    unsigned layers=0,kv_heads=0,head_dim=0,length=0,format=0;
    float *k=nullptr,*v=nullptr;
    ~LlamaSnapshot() {if(k)cudaFree(k);if(v)cudaFree(v);}
};
}

std::vector<unsigned char> llama_paged_model_key(const RbitnetLlamaConfig &c,
    const RbitnetLlamaLayer *layers,const RbitnetLlamaMatrix &head,const float *norm,const float *freq) {
    std::vector<unsigned char> key;
    auto append=[&](const auto &v) {const auto *p=reinterpret_cast<const unsigned char*>(&v);key.insert(key.end(),p,p+sizeof(v));};
    for(unsigned v:{c.embd,c.ffn,c.vocab,c.layers,c.heads,c.kv_heads,c.head_dim,c.rotary,c.window})append(v);
    append(c.epsilon);
    auto matrix=[&](const RbitnetLlamaMatrix &m) {append(m.weights);append(m.row_bytes);append(m.type);append(m.cols);append(m.rows);};
    matrix(head);
    for(unsigned i=0;i<c.embd;i++)append(norm[i]);
    for(unsigned i=0;i<c.rotary/2;i++)append(freq[i]);
    for(unsigned i=0;i<c.layers;i++) {
        const auto &l=layers[i];for(const auto &m:{l.q,l.k,l.v,l.out,l.gate,l.up,l.down})matrix(m);
        for(unsigned j=0;j<c.embd;j++) {append(l.attn_norm[j]);append(l.ffn_norm[j]);}
    }
    return key;
}

static void *llama_create_impl(const RbitnetLlamaConfig *cfg,const RbitnetLlamaLayer *layers,
    const RbitnetLlamaMatrix *output,const float *out_norm,const float *frequency,unsigned page_limit,const ResidentLlama *peer,unsigned variants,unsigned format=0) {
    if(!cfg || !layers || !output || !out_norm || !frequency || !cfg->embd || !cfg->ffn || !cfg->vocab || !cfg->layers || !cfg->heads || !cfg->kv_heads || cfg->heads%cfg->kv_heads || cfg->head_dim%2 || cfg->heads*cfg->head_dim!=cfg->embd || !cfg->rotary || cfg->rotary%2 || cfg->rotary>cfg->head_dim || !cfg->capacity || cfg->capacity>8192)return nullptr;
    if(cfg->embd>32768 || cfg->ffn>1048576 || cfg->vocab>1048576 || cfg->layers>256
        || cfg->heads>1024 || cfg->kv_heads>cfg->heads || cfg->head_dim>4096
        || size_t(cfg->heads)*cfg->head_dim!=cfg->embd || !output->weights)return nullptr;
    for(unsigned i=0;i<cfg->layers;i++)if(!layers[i].attn_norm || !layers[i].ffn_norm)return nullptr;
    if(format>2 || (format && (cfg->head_dim%32 || (variants&2))) || variants>3 || page_limit>65536 || (peer && (!page_limit || !peer->paged)))return nullptr;
    auto *r=new(std::nothrow) ResidentLlama;
    if(!r)return nullptr;
    if(!r->identity) {delete r;return nullptr;}
    if(page_limit) {
        try {
            auto key=llama_paged_model_key(*cfg,layers,*output,out_norm,frequency);key.push_back(static_cast<unsigned char>(format));
            std::shared_ptr<PhysicalKvPool> pool;
            if(peer) {
                pool=peer->paged->pool;
                if(pool->limit!=page_limit || pool->model_key!=key || pool->split!=bool(variants&1)
                    || pool->tf32_mode!=int(bool(variants&2)&&tf32_prefill_supported())) {delete r;return nullptr;}
            } else {
                pool=std::make_shared<PhysicalKvPool>(cfg->layers,cfg->kv_heads*cfg->head_dim,page_limit,format,cfg->head_dim);
                pool->model_key=std::move(key);
                pool->split=bool(variants&1);
                pool->tf32_mode=bool(variants&2)&&tf32_prefill_supported();
            }
            r->paged=std::unique_ptr<PagedKvState>(new(std::nothrow) PagedKvState(cfg->capacity));
            if(!r->paged || !r->paged->init(pool)) {delete r;return nullptr;}
        } catch(const std::bad_alloc&) {delete r;return nullptr;}
    }
    r->kv_format=format;r->kv_layer_bytes=encoded_kv_plane_bytes(format,size_t(cfg->capacity)*cfg->kv_heads*cfg->head_dim,cfg->head_dim);
    try {r->batch_model_key=llama_paged_model_key(*cfg,layers,*output,out_norm,frequency);}
    catch(const std::bad_alloc&) {delete r;return nullptr;}
    r->cfg=*cfg;r->output=*output;r->layers.assign(layers,layers+cfg->layers);r->use_graphs=cfg->graphs!=0;
    r->split_kv=bool(variants&1);
    r->tf32_prefill=bool(variants&2)&&tf32_prefill_supported();
    r->attention_scratch_size=size_t(cfg->heads)*((cfg->capacity+attention_tile-1)/attention_tile)*(size_t(cfg->head_dim)+2);
    QuantKind kind;
    if(!resident_kind(output->type,kind)) {delete r;return nullptr;}
    for(auto &l:r->layers)for(auto m:{l.q,l.k,l.v,l.out,l.gate,l.up,l.down})if(!m.weights || !resident_kind(m.type,kind)) {delete r;return nullptr;}
    if(cudaStreamCreateWithFlags(&r->stream,cudaStreamNonBlocking)!=cudaSuccess) {delete r;return nullptr;}
    size_t kv=size_t(cfg->layers)*cfg->capacity*cfg->kv_heads*cfg->head_dim;
    if(!r->alloc(r->x,cfg->embd) || !r->alloc(r->h,cfg->embd) || !r->alloc(r->q,cfg->embd)
        || !r->alloc(r->k,cfg->kv_heads*cfg->head_dim) || !r->alloc(r->v,cfg->kv_heads*cfg->head_dim)
        || !r->alloc(r->attn,cfg->embd) || !r->alloc(r->projection,cfg->embd) || !r->alloc(r->gate,cfg->ffn)
        || !r->alloc(r->up,cfg->ffn) || !r->alloc(r->logits,cfg->vocab) || (!r->paged && (!r->alloc_kv_bytes(r->kv_k,r->kv_layer_bytes*cfg->layers) || !r->alloc_kv_bytes(r->kv_v,r->kv_layer_bytes*cfg->layers)))
        || !r->alloc(r->out_norm,cfg->embd,out_norm) || !r->alloc(r->frequency,cfg->rotary/2,frequency)
        || !r->alloc(r->position,1) || !r->alloc(r->maxima,(cfg->vocab+255)/256) || !r->alloc(r->ids,(cfg->vocab+255)/256)
        || !r->alloc(r->maximum,1) || !r->alloc(r->token,1)) {delete r;return nullptr;}
    if(format && !r->alloc(r->kv_invalid,1)) {delete r;return nullptr;}
    if(r->split_kv && !r->alloc(r->attention_scratch,r->attention_scratch_size)) {delete r;return nullptr;}
    for(auto &layer:r->layers) {
        float *norm=nullptr;
        if(!r->alloc(norm,cfg->embd,layer.attn_norm)) {delete r;return nullptr;}
        layer.attn_norm=norm;
        if(!r->alloc(norm,cfg->embd,layer.ffn_norm)) {delete r;return nullptr;}
        layer.ffn_norm=norm;
    }
    return r;
}
extern "C" {
void *rbitnet_cuda_llama_create(const RbitnetLlamaConfig *cfg,const RbitnetLlamaLayer *layers,
    const RbitnetLlamaMatrix *output,const float *norm,const float *freq) {
    // Unset enables exact split-KV. "0" keeps the dense attention kernel.
    const char *split_flag=std::getenv("RBITNET_CUDA_SPLIT_KV");
    unsigned split=!(split_flag && split_flag[0]=='0' && split_flag[1]=='\0');
    return llama_create_impl(cfg,layers,output,norm,freq,0,nullptr,split|(unsigned(tf32_prefill_requested())<<1));
}
void *rbitnet_cuda_llama_create_paged(const RbitnetLlamaConfig *cfg,const RbitnetLlamaLayer *layers,
    const RbitnetLlamaMatrix *output,const float *norm,const float *freq,unsigned limit,const void *peer,unsigned variants) {
    if(!limit)return nullptr;
    return llama_create_impl(cfg,layers,output,norm,freq,limit,static_cast<const ResidentLlama*>(peer),variants);
}
void *rbitnet_cuda_llama_create_kv(const RbitnetLlamaConfig *cfg,const RbitnetLlamaLayer *layers,
    const RbitnetLlamaMatrix *output,const float *norm,const float *freq,unsigned limit,const void *peer,unsigned variants,unsigned format) {
    return llama_create_impl(cfg,layers,output,norm,freq,limit,static_cast<const ResidentLlama*>(peer),variants,format);
}
int rbitnet_cuda_llama_paged_stats(const void *context,RbitnetPagedKvStats *out) {
    auto *r=static_cast<const ResidentLlama*>(context);if(!r || !r->paged || !out)return 1;
    auto &pool=*r->paged->pool;std::lock_guard<std::mutex> lock(pool.mutex);
    *out={};out->allocated_pages=pool.pages.size();out->peak_pages=pool.peak_pages;
    out->limit_pages=pool.limit;out->bytes_per_page=2*encoded_kv_plane_bytes(pool.format,size_t(pool.layers)*pool.stride*llama_page_tokens,pool.dim);
    out->allocations=pool.allocations;out->reuses=pool.reuses;out->cow_pages=pool.copies;out->refusals=pool.refusals;
    for(auto &p:pool.pages) {auto refs=p.use_count()-1;if(refs)out->referenced_pages++;out->references+=refs;}
    for(auto &p:r->paged->active)if(p)out->active_pages++;
    out->tokens=r->filled;return 0;
}
int rbitnet_cuda_llama_paged_trim(void *context) {
    auto *r=static_cast<ResidentLlama*>(context);if(!r || !r->paged)return 1;
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 2;
    r->paged->pool->trim();return 0;
}
void rbitnet_cuda_llama_destroy(void *context) {delete static_cast<ResidentLlama*>(context);}
unsigned rbitnet_cuda_llama_split_attention_layers(void *p) {
    auto *r=static_cast<ResidentLlama*>(p);return r && r->split_kv?r->cfg.layers:0;
}
unsigned rbitnet_cuda_llama_tensor_gemm_calls(void *p) {
    auto *r=static_cast<ResidentLlama*>(p);return r?r->tensor_gemm_calls:0;
}
int rbitnet_cuda_llama_configure_tensor_prefill(void *p,unsigned enabled) {
    auto *r=static_cast<ResidentLlama*>(p);if(!r || enabled>1 || (r->kv_format && enabled) || r->block || r->filled)return 1;
    const bool wanted=enabled && tf32_prefill_supported();
    if(r->paged) {
        auto &pool=*r->paged->pool;std::lock_guard<std::mutex> lock(pool.mutex);
        if(pool.tf32_mode>=0 && pool.tf32_mode!=int(wanted))return 2;
        pool.tf32_mode=wanted;
    }
    r->tf32_prefill=wanted;return 0;
}
int rbitnet_cuda_llama_configure_ordered_verify(void *p,unsigned enabled) {
    auto *r=static_cast<ResidentLlama*>(p);
    if(!r || enabled>1 || r->block || r->filled)return 1;
    r->ordered_verify=enabled!=0;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_ffn(void *p, unsigned first, unsigned layers,
    unsigned passes, unsigned repeats, unsigned up_layers) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || r->paged || r->kv_format || !r->tf32_prefill
        || first >= r->layers.size() || !layers || layers > r->layers.size() - first
        || passes < 1 || passes > 2 || repeats > 128 || up_layers > layers
        || (repeats && (layers != 1 || up_layers))) return 1;
    auto eligible = [&](const RbitnetLlamaMatrix &m) {
        QuantKind kind;
        return resident_kind(m.type, kind) && kind == QuantKind::Q4_K && m.rows % 16 == 0
            && m.cols == r->cfg.embd && m.cols % 256 == 0 && m.row_bytes % 4 == 0
            && use_tf32_prefill(m.cols, m.rows, 64, true);
    };
    for (unsigned i = first; i < first + layers; ++i)
        if (!eligible(r->layers[i].gate)) return 1;
    const unsigned first_up = first + (layers - up_layers) / 2;
    for (unsigned i = first_up; i < first_up + up_layers; ++i)
        if (!eligible(r->layers[i].up)) return 1;
    if (!r->q4k_q8_probe) r->q4k_q8_probe.reset(new (std::nothrow) Q4KQ8Probe);
    if (!r->q4k_q8_probe) return 2;
    auto &probe = *r->q4k_q8_probe;
    probe.first_layer = first;
    probe.end_layer = first + layers;
    probe.passes = passes;
    probe.repeats = repeats;
    probe.first_up = first_up;
    probe.end_up = first_up + up_layers;
    probe.calls = 0;
    return 0;
}
unsigned rbitnet_cuda_llama_q4k_q8_probe_results(void *p, float *timings) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe) return 0;
    const auto &probe = *r->q4k_q8_probe;
    if (timings) std::memcpy(timings, probe.timings, sizeof(probe.timings));
    return probe.calls;
}
static bool q4k_mmq_matrix_eligible(const ResidentLlama &r, const RbitnetLlamaMatrix &m) {
    QuantKind kind;
    return resident_kind(m.type, kind) && kind == QuantKind::Q4_K && m.cols == r.cfg.embd
        && m.cols && m.cols % 256 == 0 && m.rows && m.rows % 64 == 0 && m.row_bytes % 4 == 0;
}
uint64_t rbitnet_cuda_llama_q4k_mmq_eligible_layers(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    if (!r || r->paged || r->kv_format || !r->tf32_prefill
        || !tf32_prefill_supported() || r->layers.size() > 64) return 0;

    auto eligible = [&](const RbitnetLlamaMatrix &m) { return q4k_mmq_matrix_eligible(*r, m); };
    uint64_t mask = 0;
    for (unsigned layer = 0; layer < r->layers.size(); ++layer) {
        const auto &l = r->layers[layer];
        if (eligible(l.q) && eligible(l.k) && eligible(l.out) && eligible(l.gate) && eligible(l.up))
            mask |= uint64_t(1) << layer;
    }
    return mask;
}
int rbitnet_cuda_llama_configure_q4k_mmq_scope(void *p, uint64_t layers, unsigned tile) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !layers || (tile != 32 && tile != 64)
        || (layers & ~rbitnet_cuda_llama_q4k_mmq_eligible_layers(p))) return 1;
    if (!r->q4k_q8_probe) r->q4k_q8_probe.reset(new (std::nothrow) Q4KQ8Probe);
    if (!r->q4k_q8_probe) return 2;
    r->q4k_mmq_layers = layers;
    r->q4k_mmq_tile = tile;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_mmq(void *p, unsigned layer, unsigned tile) {
    return layer < 64 ? rbitnet_cuda_llama_configure_q4k_mmq_scope(p, uint64_t(1) << layer, tile) : 1;
}
unsigned rbitnet_cuda_llama_q4k_mmq_calls(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    return r ? r->q4k_mmq_calls : 0;
}
int rbitnet_cuda_llama_enable_q4k_mmq_fused_tile(void *p, unsigned tile) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_mmq_layers || r->q4k_mmq_tile != 64 || (tile != 32 && tile != 64)) return 1;
    for (unsigned i = 0; i < r->layers.size(); ++i) {
        if ((r->q4k_mmq_layers & (uint64_t(1) << i)) && r->layers[i].gate.rows != r->layers[i].up.rows)
            return 1;
    }
    r->q4k_mmq_fused_tile = tile;
    r->q4k_mmq_fused_extra_layers = 0;
    return 0;
}
int rbitnet_cuda_llama_extend_q4k_mmq_fused(void *p, unsigned tile, uint64_t layers) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_mmq_layers || r->layers.size() > 64 || !layers) return 1;
    uint64_t eligible = 0;
    for (unsigned i = 0; i < r->layers.size(); ++i) {
        const auto &l = r->layers[i];
        if (l.gate.rows == r->cfg.ffn && l.up.rows == r->cfg.ffn
            && q4k_mmq_matrix_eligible(*r, l.gate) && q4k_mmq_matrix_eligible(*r, l.up))
            eligible |= uint64_t(1) << i;
    }
    if (!eligible || (layers != UINT64_MAX && (layers & ~eligible))) return 1;
    if (rbitnet_cuda_llama_enable_q4k_mmq_fused_tile(p, tile)) return 1;
    r->q4k_mmq_fused_extra_layers = layers & eligible;
    return 0;
}
int rbitnet_cuda_llama_enable_q4k_mmq_fused(void *p) {
    return rbitnet_cuda_llama_enable_q4k_mmq_fused_tile(p, 64);
}
unsigned rbitnet_cuda_llama_q4k_mmq_fused_calls(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    return r ? r->q4k_mmq_fused_calls : 0;
}
int rbitnet_cuda_llama_enable_q4k_q8_tile32(void *p) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe || r->q4k_q8_probe->passes != 2) return 1;
    r->q4k_q8_probe->full_block_tile32 = true;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_shared(void *p, unsigned groups) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe || !r->q4k_q8_probe->full_block_tile32 || (groups != 4 && groups != 8))
        return 1;
    r->q4k_q8_probe->shared_groups = groups;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_tile64(void *p, unsigned mode) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe || r->q4k_q8_probe->passes != 2
        || (mode != 1 && mode != 2 && mode != 4))
        return 1;
    r->q4k_q8_probe->tile64_mode = mode;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_attention(void *p, unsigned passes) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe || r->layers.size() > 64 || (passes != 2 && passes != 3)) return 1;
    auto eligible = [&](const RbitnetLlamaMatrix &m) {
        QuantKind kind;
        return resident_kind(m.type, kind) && kind == QuantKind::Q4_K && m.cols == r->cfg.embd
            && m.rows == r->cfg.embd && m.cols % 256 == 0 && m.rows % 16 == 0 && m.row_bytes % 4 == 0
            && use_tf32_prefill(m.cols, m.rows, LlamaBlock::capacity, true);
    };
    uint64_t query = 0, output = 0;
    for (unsigned i = 0; i < r->layers.size(); ++i) {
        if (eligible(r->layers[i].q)) query |= uint64_t(1) << i;
        if (eligible(r->layers[i].out)) output |= uint64_t(1) << i;
    }
    if (!(query | output)) return 1;
    auto &probe = *r->q4k_q8_probe;
    probe.query_layers = query;
    probe.output_layers = output;
    probe.attention_passes = passes;
    probe.attention_calls = 0;
    return 0;
}
unsigned rbitnet_cuda_llama_q4k_q8_attention_calls(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    return r && r->q4k_q8_probe ? r->q4k_q8_probe->attention_calls : 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_attention_shared(void *p, unsigned groups) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_probe || r->q4k_q8_probe->attention_passes != 3 || (groups != 2 && groups != 4))
        return 1;
    r->q4k_q8_probe->attention_shared_groups = groups;
    return 0;
}
static int configure_q4k_q8_down(ResidentLlama *r, uint64_t layers, unsigned repeats, unsigned passes) {
    if (!r || r->paged || r->kv_format || !r->tf32_prefill
        || r->layers.size() > 64 || repeats > 128) return 1;
    uint64_t eligible = 0;
    for (unsigned layer = 0; layer < r->layers.size(); ++layer) {
        const uint64_t bit = uint64_t(1) << layer;
        const auto &m = r->layers[layer].down;
        QuantKind kind;
        if ((layers & bit) && resident_kind(m.type, kind) && kind == QuantKind::Q4_K
            && m.rows == r->cfg.embd && m.cols == r->cfg.ffn
            && m.rows % 16 == 0 && m.cols % (256 * q4k_down_splits) == 0 && m.row_bytes % 4 == 0
            && use_tf32_prefill(m.cols, m.rows, LlamaBlock::capacity, true)) eligible |= bit;
    }
    if (!eligible) return 1;
    if (!r->q4k_q8_down_probe) r->q4k_q8_down_probe.reset(new (std::nothrow) Q4KQ8DownProbe);
    if (!r->q4k_q8_down_probe) return 2;
    auto &probe = *r->q4k_q8_down_probe;
    probe.layers = eligible;
    probe.passes = passes;
    probe.repeats = repeats;
    probe.calls = 0;
    probe.mmq_layers = 0;
    probe.mmq_tile = 0;
    probe.mmq_calls = 0;
    return 0;
}
int rbitnet_cuda_llama_configure_q4k_q8_down(void *p, unsigned layer, unsigned repeats) {
    if (layer >= 64) return 1;
    return configure_q4k_q8_down(static_cast<ResidentLlama *>(p), uint64_t(1) << layer, repeats, 2);
}
int rbitnet_cuda_llama_configure_q4k_q8_down_scope(void *p, uint64_t layers) {
    return configure_q4k_q8_down(static_cast<ResidentLlama *>(p), layers, 0, 3);
}
static uint64_t q4k_mmq_down_eligible_layers(const ResidentLlama *r) {
    if (!r || !r->q4k_q8_down_probe || r->q4k_q8_down_probe->passes != 3
        || !tf32_prefill_supported()) return 0;
    const uint64_t down_layers = r->q4k_q8_down_probe->layers;
    uint64_t eligible = 0;
    for (unsigned layer = 0; layer < r->layers.size(); ++layer) {
        const uint64_t bit = uint64_t(1) << layer;
        if ((down_layers & bit) && r->layers[layer].down.rows % 64 == 0) eligible |= bit;
    }
    return eligible;
}
int rbitnet_cuda_llama_configure_q4k_mmq_down(void *p, unsigned layer, unsigned tile) {
    if (layer >= 64 || (tile != 32 && tile != 64)) return 1;
    auto *r = static_cast<ResidentLlama *>(p);
    const uint64_t bit = uint64_t(1) << layer;
    if (!(q4k_mmq_down_eligible_layers(r) & bit)) return 1;
    r->q4k_q8_down_probe->mmq_layers = bit;
    r->q4k_q8_down_probe->mmq_tile = tile;
    return 0;
}
int rbitnet_cuda_llama_enable_q4k_mmq_down_all(void *p) {
    auto *r = static_cast<ResidentLlama *>(p);
    const uint64_t layers = q4k_mmq_down_eligible_layers(r);
    if (!layers) return 1;
    r->q4k_q8_down_probe->mmq_layers = layers;
    r->q4k_q8_down_probe->mmq_tile = 64;
    return 0;
}
unsigned rbitnet_cuda_llama_q4k_mmq_down_calls(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    return r && r->q4k_q8_down_probe ? r->q4k_q8_down_probe->mmq_calls : 0;
}
unsigned rbitnet_cuda_llama_q4k_q8_down_results(void *p, float *timings) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q4k_q8_down_probe) return 0;
    const auto &probe = *r->q4k_q8_down_probe;
    if (timings) std::memcpy(timings, probe.timings, sizeof(probe.timings));
    return probe.calls;
}
int rbitnet_cuda_llama_configure_q6k_q8_scope(void *p, uint64_t down_layers, uint64_t value_layers) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || r->paged || r->kv_format || !r->tf32_prefill || r->layers.size() > 64) return 1;
    auto eligible = [](const RbitnetLlamaMatrix &m, unsigned cols, unsigned rows) {
        QuantKind kind;
        return resident_kind(m.type, kind) && kind == QuantKind::Q6_K && m.rows == rows
            && m.cols == cols && rows && cols && rows % 16 == 0 && cols % 256 == 0
            && m.row_bytes % 2 == 0;
    };
    uint64_t down = 0, value = 0;
    const auto &c = r->cfg;
    for (unsigned i = 0; i < r->layers.size(); ++i) {
        const uint64_t bit = uint64_t(1) << i;
        const auto &l = r->layers[i];
        if ((down_layers & bit) && eligible(l.down, c.ffn, c.embd)) down |= bit;
        if ((value_layers & bit) && eligible(l.v, c.embd, c.kv_heads * c.head_dim)) value |= bit;
    }
    if (!(down | value)) return 1;
    if (!r->q6k_q8_probe) r->q6k_q8_probe.reset(new (std::nothrow) Q6KQ8Probe);
    if (!r->q6k_q8_probe) return 2;
    auto &probe = *r->q6k_q8_probe;
    probe.down_layers = down;
    probe.value_layers = value;
    probe.repeats = 0;
    probe.calls = 0;
    return 0;
}
int rbitnet_cuda_llama_configure_q6k_q8_tile32(void *p, unsigned shared) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q6k_q8_probe || shared > 1) return 1;
    r->q6k_q8_probe->down_tile32 = true;
    r->q6k_q8_probe->down_shared = shared != 0;
    return 0;
}
int rbitnet_cuda_llama_configure_q6k_mmq_down(void *p, unsigned tile) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q6k_q8_probe || !r->q6k_q8_probe->down_layers || r->cfg.embd % 64
        || (tile != 32 && tile != 64) || !tf32_prefill_supported()) return 1;
    r->q6k_q8_probe->down_mmq_tile = tile;
    return 0;
}
unsigned rbitnet_cuda_llama_q6k_mmq_down_calls(void *p) {
    const auto *r = static_cast<ResidentLlama *>(p);
    return r && r->q6k_q8_probe ? r->q6k_q8_probe->down_mmq_calls : 0;
}
int rbitnet_cuda_llama_configure_q6k_q8_probe(void *p, unsigned layer, unsigned projection, unsigned repeats) {
    if (layer >= 64 || projection > 1 || repeats > 128) return 1;
    const uint64_t bit = uint64_t(1) << layer;
    const int status = rbitnet_cuda_llama_configure_q6k_q8_scope(p, projection == 0 ? bit : 0,
        projection == 1 ? bit : 0);
    if (!status) static_cast<ResidentLlama *>(p)->q6k_q8_probe->repeats = repeats;
    return status;
}
unsigned rbitnet_cuda_llama_q6k_q8_probe_results(void *p, float *timings) {
    auto *r = static_cast<ResidentLlama *>(p);
    if (!r || !r->q6k_q8_probe) return 0;
    const auto &probe = *r->q6k_q8_probe;
    if (timings) std::memcpy(timings, probe.timings, sizeof(probe.timings));
    return probe.calls;
}
int rbitnet_cuda_llama_enable_prefill_256(void *context) {
    auto *r = static_cast<ResidentLlama *>(context);
    if (!r || r->block || r->paged || r->kv_format || !r->tf32_prefill) return 1;
    r->prefill_capacity = LlamaBlock::wide_capacity;
    return 0;
}
int rbitnet_cuda_llama_enable_tiled_attention(void *context) {
    auto *r = static_cast<ResidentLlama *>(context);
    if (!r || r->paged || r->kv_format || !tf32_prefill_supported() || r->cfg.window
        || r->cfg.head_dim != 128 || r->cfg.heads != 4 * r->cfg.kv_heads) return 1;
    r->tiled_prefill_attention = true;
    return 0;
}
static int llama_prefill_impl(void *context,const float *embeddings,unsigned pos,unsigned count,
    unsigned mode,float *logits,unsigned *token,bool all) {
    auto *r=static_cast<ResidentLlama*>(context);
    if(!r || !embeddings || !count || count>r->prefill_capacity || pos>=r->cfg.capacity
        || count>r->cfg.capacity-pos || mode>2 || (mode==1 && !logits) || (mode==2 && !token)
        || (all && (!mode || count>LlamaBlock::verify_capacity)))return 1;
    NativeCallCompletion completion(r->stream);
    if(!llama_paged_variant(r))return 15;
    if(pos==0) {
        if(r->paged && !r->paged->reset(r->stream))return 13;
        r->filled=0;r->kv_poisoned=false;
    }if(pos!=r->filled)return 2;
    if(r->kv_format) {if(r->kv_poisoned)return 16;r->kv_poisoned=true;if(cudaMemsetAsync(r->kv_invalid,0,sizeof(unsigned),r->stream)!=cudaSuccess)return 16;}
    if(r->paged && !r->paged->prepare(pos,count,r->stream))return 14;
    const auto &c=r->cfg;unsigned stride=c.kv_heads*c.head_dim;
    if(!r->block) {
        auto *b=new(std::nothrow) LlamaBlock;if(!b)return 3;
        if(!b->init(c.embd,c.ffn,stride,r->prefill_capacity)) {delete b;return 3;}r->block=b;
    }
    const bool tiled_attention = r->tiled_prefill_attention && !all && !r->paged && !r->kv_format
        && count >= 128 && count % 4 == 0 && c.head_dim == 128
        && c.heads == 4 * c.kv_heads && c.window == 0;
    // Reserve split-KV scratch before the optional Q8 workspaces. Tiled attention
    // needs none, and any later verification graph must keep a stable pointer.
    const bool split_attention = r->split_kv && !tiled_attention;
    if (split_attention && !r->block_attention_scratch
        && !r->alloc(r->block_attention_scratch, r->attention_scratch_size * r->prefill_capacity)) return 3;
    auto *probe = !all && count >= 64 ? r->q4k_q8_probe.get() : nullptr;
    const bool full_quantized_block = LlamaBlock::full_quantized_block(count);
    bool attention_q8 = probe && full_quantized_block && probe->attention_passes;
    if (attention_q8 && !probe->prepare(c.embd, count, std::max(probe->passes, probe->attention_passes))) {
        cudaGetLastError();
        attention_q8 = false;
    }
    if (probe && !attention_q8 && !probe->prepare(c.embd, count, probe->passes)) {
        cudaGetLastError();
        probe = nullptr;
    }
    auto *q6_probe = !all && count >= 64 ? r->q6k_q8_probe.get() : nullptr;
    if (q6_probe && ((q6_probe->down_layers && !q6_probe->prepare(c.ffn, c.embd, count, true))
        || (q6_probe->value_layers && !q6_probe->prepare(c.embd, stride, count, false)))) {
        if (q6_probe->repeats) return 20;
        cudaGetLastError();
        q6_probe = nullptr;
    }
    auto *down_probe = !all && full_quantized_block ? r->q4k_q8_down_probe.get() : nullptr;
    if (down_probe && !down_probe->prepare(c.ffn, c.embd, count)) {
        if (down_probe->repeats) return 22;
        cudaGetLastError();
        down_probe = nullptr;
    }
    auto &p=r->block->p;
    if(all && !r->block->init_verify(c.vocab))return 3;
    if(cudaMemcpyAsync(p[0],embeddings,size_t(count)*c.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess
        || cudaMemcpyAsync(r->position,&pos,sizeof(pos),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 4;
    unsigned tensor_calls=0;
    const bool ordered_layers=all && count>1 && r->ordered_verify;
    auto uses_tensor=[&](const RbitnetLlamaMatrix &m) {return use_tf32_prefill(m.cols,m.rows,count,r->tf32_prefill);};
    if(!r->kv_format && !ordered_layers)
        for(const auto &layer:r->layers)for(const auto &m:{layer.q,layer.k,layer.v,layer.out,layer.gate,layer.up,layer.down})tensor_calls+=uses_tensor(m);
    if(mode && all)tensor_calls+=!r->kv_format && uses_tensor(r->output);
    bool use_graph=all && r->use_graphs;
    if(!use_graph || !r->verify_executable[mode-1][count]) {
    if(use_graph && cudaStreamBeginCapture(r->stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)return 9;
    auto matrix=[&](const RbitnetLlamaMatrix &m,const float *x,float *y,bool layer=true) {
        QuantKind kind;resident_kind(m.type,kind);
        if(r->kv_format || (layer && ordered_layers))launch_ordered_gemm(kind,static_cast<const uint8_t*>(m.weights),m.row_bytes,x,m.cols,m.rows,count,y,r->stream,0);
        else if (!all && r->q4k_mmq_layers && uses_tensor(m) && count % 32 == 0
                 && m.rows % 32 == 0 && m.cols % 256 == 0 && m.row_bytes % 2 == 0
                 && (kind == QuantKind::Q6_K || (kind == QuantKind::Q4_K && m.row_bytes % 4 == 0))
                 && reinterpret_cast<uintptr_t>(m.weights) % 4 == 0
                 && reinterpret_cast<uintptr_t>(x) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 32 == 0) {
            const dim3 grid(m.rows / 32, count / 32);
            const auto *w = static_cast<const uint8_t *>(m.weights);
            if (kind == QuantKind::Q6_K)
                quant_prefill_tf32x3<QuantKind::Q6_K, true><<<grid, 128, 0, r->stream>>>(
                    w, m.row_bytes, x, m.cols, m.rows, count, y);
            else
                quant_prefill_tf32x3<QuantKind::Q4_K, true><<<grid, 128, 0, r->stream>>>(
                    w, m.row_bytes, x, m.cols, m.rows, count, y);
        } else launch_prefill_gemm(kind,m.weights,m.row_bytes,x,m.cols,m.rows,count,y,r->stream,uses_tensor(m));
    };
    size_t layer_stride=size_t(stride)*c.capacity;
    resident_norm<<<count,256,0,r->stream>>>(p[0],r->layers[0].attn_norm,c.epsilon,c.embd,p[1]);
    for(unsigned il=0;il<c.layers;il++) {
        const auto &l=r->layers[il];
        const uint64_t layer_bit = il < 64 ? uint64_t(1) << il : 0;
        const bool mmq_input = probe
            && (count == 64 || full_quantized_block) && probe->scratch_groups >= size_t(c.embd / 32) * count * 2;
        const bool mmq_layer = mmq_input && (r->q4k_mmq_layers & layer_bit);
        auto mmq_pack = [&](const float *input) {
            const unsigned groups = c.embd / 32 * count;
            pack_q4k_probe_input<2><<<(groups + 3) / 4, 128, 0, r->stream>>>(input, probe->scratch, groups);
        };
        auto mmq = [&](const RbitnetLlamaMatrix &m, float *output) {
            launch_llama_q4k_mmq(m, probe->scratch, count, r->q4k_mmq_tile, output, r->stream);
            tensor_calls -= uses_tensor(m);
            ++r->q4k_mmq_calls;
        };
        if (mmq_layer) {
            mmq_pack(p[1]);
            mmq(l.q,p[2]);
            mmq(l.k,p[3]);
        } else if (attention_q8 && (probe->query_layers & layer_bit)) {
            if (!probe->run_attention(l.q, p[1], p[2], count, r->stream)) return 24;
            tensor_calls -= uses_tensor(l.q);
        } else {
            matrix(l.q,p[1],p[2]);
        }
        if (!mmq_layer) matrix(l.k,p[1],p[3]);
        if (q6_probe && (q6_probe->value_layers & layer_bit)) {
            if (!q6_probe->run(l.v, p[1], p[4], count, r->stream, uses_tensor(l.v), false)) return 21;
            tensor_calls -= uses_tensor(l.v);
        } else {
            matrix(l.v,p[1],p[4]);
        }
        dim3 rope(((c.heads+c.kv_heads)*(c.head_dim/2)+255)/256,count);
        if(r->kv_format)r->encoded_layer(p[2],p[3],p[4],il,count,r->block_attention_scratch,p[5]);
        else if(r->paged) {
            paged_resident_rope_kv<<<rope,256,0,r->stream>>>(p[2],p[3],p[4],r->paged->table_k,r->paged->table_v,il,r->frequency,r->position,c.heads,c.kv_heads,c.head_dim,c.rotary);
            if(split_attention)launch_paged_split_attention(r->paged->table_k,r->paged->table_v,il,p[2],r->position,c.kv_heads,c.heads,c.head_dim,c.window,1.0f/sqrtf(float(c.head_dim)),c.capacity,count,r->block_attention_scratch,p[5],r->stream);
            else paged_resident_attention<<<dim3(c.heads,count),128,c.capacity*sizeof(float),r->stream>>>(r->paged->table_k,r->paged->table_v,il,p[2],r->position,c.kv_heads,c.heads,c.head_dim,c.window,1.0f/sqrtf(float(c.head_dim)),p[5]);
        } else {
        resident_rope_kv<<<rope,256,0,r->stream>>>(p[2],p[3],p[4],r->kv_k+il*layer_stride,r->kv_v+il*layer_stride,r->frequency,r->position,c.heads,c.kv_heads,c.head_dim,c.rotary);
        if(tiled_attention)llama_tiled_prefill_attention_f32<<<dim3(c.kv_heads,count/4),512,0,r->stream>>>(r->kv_k+il*layer_stride,r->kv_v+il*layer_stride,p[2],r->position,c.kv_heads,p[5]);
        else if(split_attention)launch_split_attention(r->kv_k+il*layer_stride,r->kv_v+il*layer_stride,p[2],r->position,c.kv_heads,c.heads,c.head_dim,c.window,1.0f/sqrtf(float(c.head_dim)),c.capacity,count,r->block_attention_scratch,p[5],r->stream);
        else resident_attention<<<dim3(c.heads,count),128,c.capacity*sizeof(float),r->stream>>>(r->kv_k+il*layer_stride,r->kv_v+il*layer_stride,p[2],r->position,c.kv_heads,c.heads,c.head_dim,c.window,1.0f/sqrtf(float(c.head_dim)),p[5]);
        }
        if (mmq_layer) {
            mmq_pack(p[5]);
            mmq(l.out,p[6]);
        } else if (attention_q8 && (probe->output_layers & layer_bit)) {
            if (!probe->run_attention(l.out, p[5], p[6], count, r->stream)) return 24;
            tensor_calls -= uses_tensor(l.out);
        } else {
            matrix(l.out,p[5],p[6]);
        }
        resident_norm<<<count,256,0,r->stream>>>(p[0],l.ffn_norm,c.epsilon,c.embd,p[1],p[6]);
        const unsigned fused_tile = r->q4k_mmq_fused_tile;
        const bool fused_extra = mmq_input && count == LlamaBlock::wide_capacity
            && (r->q4k_mmq_fused_extra_layers & layer_bit);
        const bool fused_ffn = (mmq_layer || fused_extra) && fused_tile && r->q4k_mmq_tile == 64
            && l.gate.rows == l.up.rows;
        if (fused_ffn) {
            mmq_pack(p[1]);
            if (fused_tile == 32)
                launch_llama_q4k_mmq_gate_up<32>(l.gate, l.up, probe->scratch, count, p[7], r->stream);
            else
                launch_llama_q4k_mmq_gate_up<64>(l.gate, l.up, probe->scratch, count, p[7], r->stream);
            tensor_calls -= uses_tensor(l.gate) + uses_tensor(l.up);
            r->q4k_mmq_calls += 2;
            ++r->q4k_mmq_fused_calls;
        } else if (mmq_layer) {
            mmq_pack(p[1]);
            mmq(l.gate,p[7]);
            mmq(l.up,p[8]);
        } else if (probe && il >= probe->first_layer && il < probe->end_layer) {
            const bool paired = il >= probe->first_up && il < probe->end_up;
            if (!probe->run(l.gate, l.up, p[1], count, p[7], p[8], r->stream, paired)) return 17;
            tensor_calls -= uses_tensor(l.gate) + (paired && uses_tensor(l.up));
            if (!paired) matrix(l.up,p[1],p[8]);
        } else {
            matrix(l.gate,p[1],p[7]);
            matrix(l.up,p[1],p[8]);
        }
        if (!fused_ffn)
            resident_silu<<<(count*c.ffn+255)/256,256,0,r->stream>>>(p[7],p[8],count*c.ffn);
        if (down_probe && (down_probe->layers & layer_bit)) {
            if (!down_probe->run(l.down, p[7], p[6], count, r->stream, il)) return 23;
            tensor_calls -= uses_tensor(l.down);
        } else if (q6_probe && (q6_probe->down_layers & layer_bit)) {
            if (!q6_probe->run(l.down, p[7], p[6], count, r->stream, uses_tensor(l.down), true)) return 21;
            tensor_calls -= uses_tensor(l.down);
        } else {
            matrix(l.down,p[7],p[6]);
        }
        if(il+1<c.layers)resident_norm<<<count,256,0,r->stream>>>(p[0],r->layers[il+1].attn_norm,c.epsilon,c.embd,p[1],p[6]);
        else resident_add<<<(count*c.embd+255)/256,256,0,r->stream>>>(p[0],p[6],count*c.embd);
    }
    if(mode) {
        if(all) {
            resident_norm<<<count,256,0,r->stream>>>(p[0],r->out_norm,c.epsilon,c.embd,p[1]);
            matrix(r->output,p[1],r->block->verify_logits,false);
        } else {
            resident_norm<<<1,256,0,r->stream>>>(p[0]+size_t(count-1)*c.embd,r->out_norm,c.epsilon,c.embd,r->h);
            r->matrix(r->output,r->h,r->logits);
        }
    }
    if(mode==2) {
        unsigned blocks=(c.vocab+255)/256;
        if(all) {
            resident_argmax<<<dim3(blocks,count),256,0,r->stream>>>(r->block->verify_logits,nullptr,c.vocab,r->block->verify_maxima,r->block->verify_ids);
            resident_argmax<<<dim3(1,count),256,0,r->stream>>>(r->block->verify_maxima,r->block->verify_ids,blocks,p[1],r->block->verify_tokens);
        } else {
            resident_argmax<<<blocks,256,0,r->stream>>>(r->logits,nullptr,c.vocab,r->maxima,r->ids);
            resident_argmax<<<1,256,0,r->stream>>>(r->maxima,r->ids,blocks,r->maximum,r->token);
        }
    }
    if(use_graph) {
        if(cudaStreamEndCapture(r->stream,&r->verify_graphs[mode-1][count])!=cudaSuccess)return 10;
        if(cudaGraphInstantiate(&r->verify_executable[mode-1][count],r->verify_graphs[mode-1][count],0)!=cudaSuccess)return 11;
    }
    }
    if(use_graph && cudaGraphLaunch(r->verify_executable[mode-1][count],r->stream)!=cudaSuccess)return 12;
    if(cudaGetLastError()!=cudaSuccess)return 5;
    if(mode==1 && cudaMemcpyAsync(logits,all?r->block->verify_logits:r->logits,size_t(all?count:1)*c.vocab*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 6;
    if(mode==2 && cudaMemcpyAsync(token,all?r->block->verify_tokens:r->token,size_t(all?count:1)*sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 7;
    unsigned invalid=0;
    if(r->kv_format && cudaMemcpyAsync(&invalid,r->kv_invalid,sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 16;
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 8;
    if(invalid)return 16;r->kv_poisoned=false;
    r->filled=pos+count;r->tensor_gemm_calls=tensor_calls;completion.dismiss();return 0;
}
int rbitnet_cuda_llama_prefill(void *context,const float *embeddings,unsigned pos,unsigned count,unsigned mode,float *logits,unsigned *token) {
    return llama_prefill_impl(context,embeddings,pos,count,mode,logits,token,false);
}
int rbitnet_cuda_llama_verify(void *context,const float *embeddings,unsigned pos,unsigned count,unsigned mode,float *logits,unsigned *tokens) {
    return llama_prefill_impl(context,embeddings,pos,count,mode,logits,tokens,true);
}
int rbitnet_cuda_llama_truncate(void *context,unsigned length) {
    auto *r=static_cast<ResidentLlama*>(context);
    if(!r || length>r->filled || r->kv_poisoned)return 1;
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 2;
    // Dense causal attention never reads the discarded tail. Later writes replace it.
    if(r->paged && !r->paged->truncate(length,r->stream))return 3;
    r->filled=length;return 0;
}
void rbitnet_cuda_llama_snapshot_destroy(void *snapshot) {delete static_cast<LlamaSnapshot*>(snapshot);}
void *rbitnet_cuda_llama_snapshot(void *context,unsigned length) {
    auto *r=static_cast<ResidentLlama*>(context);
    if(!r || !length || length>r->filled || r->kv_poisoned)return nullptr;
    auto *s=new(std::nothrow) LlamaSnapshot;if(!s)return nullptr;
    s->format=r->kv_format;s->owner=r->identity;s->layers=r->cfg.layers;s->kv_heads=r->cfg.kv_heads;s->head_dim=r->cfg.head_dim;s->length=length;
    if(r->paged) {
        if(!llama_paged_variant(r)) {delete s;return nullptr;}
        if(cudaStreamSynchronize(r->stream)!=cudaSuccess) {delete s;return nullptr;}
        s->paged=r->paged->snapshot(length);
        if(!s->paged) {delete s;return nullptr;}return s;
    }
    size_t span=size_t(length)*s->kv_heads*s->head_dim,plane=encoded_kv_plane_bytes(s->format,span,s->head_dim),bytes=plane*s->layers;
    MemoryCategoryScope category(MemoryPrefix);
    if(cudaMalloc(reinterpret_cast<void**>(&s->k),bytes)!=cudaSuccess || cudaMalloc(reinterpret_cast<void**>(&s->v),bytes)!=cudaSuccess) {delete s;return nullptr;}
    for(unsigned i=0;i<s->layers;i++) {
        size_t capacity_elements=size_t(r->cfg.capacity)*s->kv_heads*s->head_dim;
        if(!encoded_kv_copy_prefix(reinterpret_cast<char*>(s->k)+i*plane,span,reinterpret_cast<char*>(r->kv_k)+i*r->kv_layer_bytes,capacity_elements,span,s->head_dim,s->format,r->stream)
            || !encoded_kv_copy_prefix(reinterpret_cast<char*>(s->v)+i*plane,span,reinterpret_cast<char*>(r->kv_v)+i*r->kv_layer_bytes,capacity_elements,span,s->head_dim,s->format,r->stream)) {
            cudaStreamSynchronize(r->stream);delete s;return nullptr;
        }
    }
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess) {delete s;return nullptr;}
    return s;
}
int rbitnet_cuda_llama_restore(void *context,const void *snapshot,unsigned length) {
    auto *r=static_cast<ResidentLlama*>(context);auto *s=static_cast<const LlamaSnapshot*>(snapshot);
    if(!r || !s || ((!r->paged || !s->paged) && s->owner!=r->identity) || !length || length>s->length || length>r->cfg.capacity
        || s->format!=r->kv_format || s->layers!=r->cfg.layers || s->kv_heads!=r->cfg.kv_heads || s->head_dim!=r->cfg.head_dim)return 1;
    NativeCallCompletion completion(r->stream);
    if(r->paged || s->paged) {
        if(!llama_paged_variant(r))return 5;
        if(!r->paged || !s->paged || !r->paged->restore(*s->paged,length,r->stream))return 4;
        r->filled=length;r->kv_poisoned=false;completion.dismiss();return 0;
    }
    size_t span=size_t(length)*s->kv_heads*s->head_dim,saved_elements=size_t(s->length)*s->kv_heads*s->head_dim;
    size_t capacity_elements=size_t(r->cfg.capacity)*s->kv_heads*s->head_dim,saved_plane=encoded_kv_plane_bytes(s->format,saved_elements,s->head_dim);
    r->kv_poisoned=r->kv_format!=0;
    for(unsigned i=0;i<s->layers;i++) {
        if(!encoded_kv_copy_prefix(reinterpret_cast<char*>(r->kv_k)+i*r->kv_layer_bytes,capacity_elements,reinterpret_cast<char*>(s->k)+i*saved_plane,saved_elements,span,s->head_dim,s->format,r->stream)
            || !encoded_kv_copy_prefix(reinterpret_cast<char*>(r->kv_v)+i*r->kv_layer_bytes,capacity_elements,reinterpret_cast<char*>(s->v)+i*saved_plane,saved_elements,span,s->head_dim,s->format,r->stream)) {
            cudaStreamSynchronize(r->stream);return 2;
        }
    }
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 3;
    r->filled=length;r->kv_poisoned=false;
    completion.dismiss();return 0;
}
int rbitnet_cuda_llama_step(void *context,const float *embedding,unsigned pos,unsigned mode,float *logits,unsigned *token) {
    auto *r=static_cast<ResidentLlama*>(context);
    if(!r || !embedding || pos>=r->cfg.capacity || mode>2 || (mode==1 && !logits) || (mode==2 && !token))return 1;
    NativeCallCompletion completion(r->stream);
    if(!llama_paged_variant(r))return 15;
    if(pos==0) {
        if(r->paged && !r->paged->reset(r->stream))return 13;
        r->filled=0;r->kv_poisoned=false;
    }
    if(pos!=r->filled)return 2;
    if(r->kv_format) {if(r->kv_poisoned)return 16;r->kv_poisoned=true;if(cudaMemsetAsync(r->kv_invalid,0,sizeof(unsigned),r->stream)!=cudaSuccess)return 16;}
    if(r->paged && !r->paged->prepare(pos,1,r->stream))return 14;
    if(cudaMemcpyAsync(r->x,embedding,r->cfg.embd*sizeof(float),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess || cudaMemcpyAsync(r->position,&pos,sizeof(pos),cudaMemcpyHostToDevice,r->stream)!=cudaSuccess)return 3;
    if(r->use_graphs) {
        if(!r->executable[mode]) {
            if(cudaStreamBeginCapture(r->stream,cudaStreamCaptureModeThreadLocal)!=cudaSuccess)return 4;
            r->enqueue(mode);
            if(cudaStreamEndCapture(r->stream,&r->graphs[mode])!=cudaSuccess)return 5;
            if(cudaGraphInstantiate(&r->executable[mode],r->graphs[mode],0)!=cudaSuccess)return 6;
        }
        if(cudaGraphLaunch(r->executable[mode],r->stream)!=cudaSuccess)return 7;
    } else r->enqueue(mode);
    if(cudaGetLastError()!=cudaSuccess)return 8;
    if(mode==1 && cudaMemcpyAsync(logits,r->logits,r->cfg.vocab*sizeof(float),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 9;
    if(mode==2 && cudaMemcpyAsync(token,r->token,sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 10;
    // Host input lifetimes and cancellation boundaries remain explicit, including prefill.
    unsigned invalid=0;
    if(r->kv_format && cudaMemcpyAsync(&invalid,r->kv_invalid,sizeof(unsigned),cudaMemcpyDeviceToHost,r->stream)!=cudaSuccess)return 16;
    if(cudaStreamSynchronize(r->stream)!=cudaSuccess)return 11;
    if(invalid)return 16;r->kv_poisoned=false;
    r->filled=pos+1;
    completion.dismiss();return 0;
}
}
