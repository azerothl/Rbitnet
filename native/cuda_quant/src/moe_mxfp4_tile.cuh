// SPDX-License-Identifier: MIT
// Included inside grouped_moe.cuh's anonymous namespace.
// Share one set of activation loads across two MXFP4 rows and eight slots.
// A short final chunk repeats the last valid input, masking stores. Preserve the half,
// coefficient and warp orders of quant_row_dots<MXFP4> for both products.
template<int N>
__device__ __forceinline__ void mx_pair_rows(const uint8_t *w, const uint8_t *z,
    const float *input, unsigned cols, unsigned used, const MoeGroupChunk &chunk,
    float (&a)[N], float (&b)[N]) {
    const unsigned lane = threadIdx.x % 32, j = (lane % 4) * 4;
    const float *xs[N];
    #pragma unroll
    for (unsigned t=0; t<N; ++t)
        xs[t] = input + size_t(chunk.item[min(t,chunk.count-1)] / used)*cols;
    for (unsigned block=lane/4; block<cols/32; block+=8) {
        const uint8_t *p=w+17*block, *q=z+17*block;
        const float dp=__uint_as_float(*p<2 ? 0x00200000u<<*p : (unsigned(*p)-1)<<23);
        const float dq=__uint_as_float(*q<2 ? 0x00200000u<<*q : (unsigned(*q)-1)<<23);
        const unsigned wp=p[j+1]|(unsigned(p[j+2])<<8)|(unsigned(p[j+3])<<16)|(unsigned(p[j+4])<<24);
        const unsigned wq=q[j+1]|(unsigned(q[j+2])<<8)|(unsigned(q[j+3])<<16)|(unsigned(q[j+4])<<24);
        #pragma unroll
        for (unsigned half=0; half<2; ++half) {
            float4 x[N];
            #pragma unroll
            for (unsigned t=0; t<N; ++t)
                x[t]=*reinterpret_cast<const float4*>(xs[t]+block*32+half*16+j);
            #pragma unroll
            for (unsigned k=0; k<4; ++k) {
                unsigned v=wp>>(8*k+4*half), u=wq>>(8*k+4*half);
                // High bytes of the exact half encodings of 0,1,2,3,4,6,8,12.
                const float f=dp*fp16_bits_to_f32((__byte_perm(0x42403c00,0x4a484644,v&7)<<8)|((v&8)<<12));
                const float g=dq*fp16_bits_to_f32((__byte_perm(0x42403c00,0x4a484644,u&7)<<8)|((u&8)<<12));
                #pragma unroll
                for (unsigned t=0; t<N; ++t) {
                    const float xi=k==0?x[t].x:k==1?x[t].y:k==2?x[t].z:x[t].w;
                    a[t]=fmaf(f,xi,a[t]);
                    b[t]=fmaf(g,xi,b[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int d=16; d>0; d/=2) {
        #pragma unroll
        for (unsigned t=0; t<N; ++t) {
            a[t]+=__shfl_down_sync(0xffffffff,a[t],d);
            b[t]+=__shfl_down_sync(0xffffffff,b[t],d);
        }
    }
}

__global__ void moe_mx_pair(RbitnetLlamaMatrix gate, RbitnetLlamaMatrix up,
    const float *input, const float *gb, const float *ub, unsigned rows, unsigned used,
    bool oai, const MoeGroupChunk *chunks, const unsigned *chunk_count, float *output) {
    if (blockIdx.y >= *chunk_count) return;
    const auto &chunk=chunks[blockIdx.y];
    const unsigned row=blockIdx.x*4+threadIdx.x/32;
    if (row>=rows) return;
    const size_t r=size_t(chunk.expert)*rows+row;
    float a[8]={}, b[8]={};
    mx_pair_rows(static_cast<const uint8_t*>(gate.weights)+r*gate.row_bytes,
        static_cast<const uint8_t*>(up.weights)+r*up.row_bytes,input,gate.cols,used,chunk,a,b);
    if ((threadIdx.x&31)==0) {
        #pragma unroll
        for (unsigned t=0; t<8; ++t) if (t<chunk.count) {
            float g=a[t]+(gb?gb[r]:0.0f), u=b[t]+(ub?ub[r]:0.0f);
            if(oai) {g=fminf(g,7.0f);u=fminf(fmaxf(u,-7.0f),7.0f)+1.0f;}
            output[size_t(chunk.item[t])*rows+row]=(g/(1.0f+expf(-(oai?1.702f:1.0f)*g)))*u;
        }
    }
}

__global__ void moe_mx_down(RbitnetLlamaMatrix m, const float *input, unsigned rows,
    const MoeGroupChunk *chunks, const unsigned *chunk_count, float *output) {
    if (blockIdx.y >= *chunk_count) return;
    const auto &chunk=chunks[blockIdx.y];
    const unsigned row=2*(blockIdx.x*4+threadIdx.x/32);
    if (row>=rows) return;
    const auto *w=static_cast<const uint8_t*>(m.weights)+(size_t(chunk.expert)*rows+row)*m.row_bytes;
    float a[8]={}, b[8]={};
    // Down has one independent activation per assignment.
    mx_pair_rows(w,w+m.row_bytes,input,m.cols,1,chunk,a,b);
    if ((threadIdx.x&31)==0) {
        #pragma unroll
        for (unsigned t=0; t<8; ++t) if (t<chunk.count) {
            float *dest=output+size_t(chunk.item[t])*rows+row;
            dest[0]=a[t];
            dest[1]=b[t];
        }
    }
}

void launch_mx_tile(ResidentMoe &m, const float *input, const MoeGroupChunk *chunks,
    const unsigned *chunk_count, unsigned limit, float *g, float *d) {
    const auto &c=m.cfg;
    moe_mx_pair<<<dim3((c.ffn+3)/4,limit),128,0,m.stream>>>(
        m.gate,m.up,input,m.gb,m.ub,c.ffn,c.used,c.oai!=0,chunks,chunk_count,g);
    moe_mx_down<<<dim3((c.embd+7)/8,limit),128,0,m.stream>>>(
        m.down,g,c.embd,chunks,chunk_count,d);
}
