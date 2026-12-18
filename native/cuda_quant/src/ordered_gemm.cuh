// Exact ordered quantized projections. Include after llama_resident.cuh,
// where quant_row_dot and resident_kind exist; retain original GGUF bytes.
namespace {
#include "mxfp4_ordered_gemm.cuh"

template<QuantKind kind>
__global__ void ordered_warp_gemm(const uint8_t *w,size_t row_bytes,const float *x,
    unsigned cols,unsigned rows,unsigned tokens,float *y) {
    unsigned row=blockIdx.x*8+threadIdx.x/32,token=blockIdx.y;
    if(row>=rows || token>=tokens)return;
    float value=quant_row_dot<kind>(w+size_t(row)*row_bytes,x+size_t(token)*cols,cols);
    if(!(threadIdx.x&31))y[size_t(token)*rows+row]=value;
}
void launch_ordered_warps(QuantKind kind,const uint8_t *w,size_t row_bytes,const float *x,
    unsigned cols,unsigned rows,unsigned tokens,float *y,cudaStream_t stream,unsigned tile=0) {
    if(kind==QuantKind::MXFP4 && tile==1) {
        dim3 grid((rows+3)/4,(tokens+3)/4);
        mxfp4_ordered_gemm<4,4><<<grid,512,0,stream>>>(w,row_bytes,x,cols,rows,tokens,y);return;
    }
    if(kind==QuantKind::MXFP4 && tile==2) {
        dim3 grid((rows+1)/2,(tokens+7)/8);
        mxfp4_ordered_gemm<2,8><<<grid,512,0,stream>>>(w,row_bytes,x,cols,rows,tokens,y);return;
    }
    // Every lane retains exactly the original format-specific dot/reduction.
    // Separate token blocks share immutable weight addresses through cache.
    dim3 grid((rows+7)/8,tokens);
#define ORDERED_GEMM(K) case QuantKind::K: ordered_warp_gemm<QuantKind::K><<<grid,256,0,stream>>>(w,row_bytes,x,cols,rows,tokens,y);break
    switch(kind) {ORDERED_GEMM(F32);ORDERED_GEMM(Q4_0);ORDERED_GEMM(Q5_0);ORDERED_GEMM(Q8_0);ORDERED_GEMM(Q4_K);ORDERED_GEMM(Q5_K);ORDERED_GEMM(Q6_K);ORDERED_GEMM(MXFP4);}
#undef ORDERED_GEMM
}

template<QuantKind Kind, unsigned Tokens, unsigned Warps>
__global__ void ordered_reused_row_gemm(const uint8_t *weights, size_t row_bytes,
    const float *input, unsigned cols, unsigned rows, unsigned tokens, float *output) {
    const unsigned row=blockIdx.x*Warps+threadIdx.x/32, first=blockIdx.y*Tokens;
    if(row>=rows) return;
    const float *inputs[Tokens];
    float sum[Tokens]={};
    #pragma unroll
    for(unsigned t=0;t<Tokens;t++) {
        const unsigned token=min(first+t,tokens-1);
        inputs[t]=input+size_t(token)*cols;
    }
    quant_row_dots<Kind,Tokens>(weights+size_t(row)*row_bytes,inputs,cols,sum);
    if(!(threadIdx.x&31)) {
        #pragma unroll
        for(unsigned t=0;t<Tokens;t++) {
            if(first+t<tokens) output[size_t(first+t)*rows+row]=sum[t];
        }
    }
}

template<unsigned Tokens, unsigned Warps = 8>
void launch_reused_row_gemm(QuantKind kind, const uint8_t *weights, size_t row_bytes,
    const float *input, unsigned cols, unsigned rows, unsigned tokens, float *output,
    cudaStream_t stream) {
    const dim3 grid((rows+Warps-1)/Warps,(tokens+Tokens-1)/Tokens);
#define REUSED_ROW(K) case QuantKind::K: ordered_reused_row_gemm<QuantKind::K,Tokens,Warps><<<grid,Warps*32,0,stream>>>(weights,row_bytes,input,cols,rows,tokens,output);break
    switch(kind) {
        REUSED_ROW(F32); REUSED_ROW(BF16); REUSED_ROW(Q4_0); REUSED_ROW(Q5_0); REUSED_ROW(Q8_0); REUSED_ROW(Q4_K); REUSED_ROW(Q5_K); REUSED_ROW(Q6_K);
        default: launch_ordered_warps(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);break;
    }
#undef REUSED_ROW
}

// Exact Q5_0 register tile. A warp keeps the same 32 accumulators per
// dot product as the scalar kernel. Each activation feeds four rows.
template<unsigned R, unsigned T>
__global__ void ordered_q5_tile(const uint8_t *weights,size_t stride,const float *input,
    unsigned cols,unsigned rows,float *output) {
    const unsigned row=(blockIdx.x*4+threadIdx.x/32)*R, token=blockIdx.y*T;
    const unsigned lane=threadIdx.x%32, j=lane%16, half=lane/16;
    float sum[R][T]={};
    #pragma unroll 2
    for (unsigned block=0;block<cols/32;++block) {
        float x[T];
        #pragma unroll
        for (unsigned t=0;t<T;++t) x[t]=input[size_t(token+t)*cols+block*32+lane];
        #pragma unroll
        for (unsigned r=0;r<R;++r) {
            const uint8_t *p=weights+size_t(row+r)*stride+block*22;
            const unsigned h=*reinterpret_cast<const uint16_t*>(p+2+2*half);
            const unsigned l=(p[6+j]>>(half*4))&15;
            const float scale=fp16_bits_to_f32(*reinterpret_cast<const uint16_t*>(p));
            const float weight=scale*float(int(l|(((h>>j)&1)<<4))-16);
            #pragma unroll
            for (unsigned t=0;t<T;++t) sum[r][t]=fmaf(weight,x[t],sum[r][t]);
        }
    }
    #pragma unroll
    for (int d=16;d>0;d/=2) {
        #pragma unroll
        for (unsigned r=0;r<R;++r) {
            #pragma unroll
            for (unsigned t=0;t<T;++t) sum[r][t]+=__shfl_down_sync(0xffffffff,sum[r][t],d);
        }
    }
    if (!lane) {
        #pragma unroll
        for (unsigned r=0;r<R;++r) {
            #pragma unroll
            for (unsigned t=0;t<T;++t) output[size_t(token+t)*rows+row+r]=sum[r][t];
        }
    }
}

// Used by fixed/segmented GPT, MLA and ordered Qwen/Llama projections.
// Keep tiny matrices and explicitly selected MXFP4 tiles on the previous path.
void launch_ordered_gemm(QuantKind kind, const uint8_t *weights, size_t row_bytes,
    const float *input, unsigned cols, unsigned rows, unsigned tokens, float *output,
    cudaStream_t stream, unsigned tile = 0) {
    if (!tile && tokens >= 4 && rows >= 512 && ordered_reuse_enabled()
        && kind != QuantKind::F32 && kind != QuantKind::MXFP4
        && row_bytes % 2 == 0 && reinterpret_cast<uintptr_t>(weights) % 2 == 0) {
        if (ordered_tile_enabled() && kind==QuantKind::Q5_0 && rows%16==0 && cols%32==0
            && tokens>=32 && tokens%4==0) {
            ordered_q5_tile<4,4><<<dim3(rows/16,tokens/4),128,0,stream>>>(
                weights,row_bytes,input,cols,rows,output);
        } else if (ordered_tile_enabled() && kind==QuantKind::Q4_K && tokens>=32) {
            launch_reused_row_gemm<8,4>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
        } else {
            launch_reused_row_gemm<4>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
        }
    } else {
        launch_ordered_warps(kind,weights,row_bytes,input,cols,rows,tokens,output,stream,tile);
    }
}

#include "qwen4_dense_mma.cuh"

void launch_qwen4_prompt_projection(QuantKind kind, const uint8_t *weights, size_t row_bytes,
    const float *input, unsigned cols, unsigned rows, unsigned tokens, float *output,
    cudaStream_t stream) {
    static const bool reuse=[] {
        const char *flag=std::getenv("RBITNET_QWEN4_CUDA_PROMPT_PROJECTION");
        return !flag || flag[0]!='0' || flag[1]!='\0';
    }();
    static const bool wide_token_tile=[] {
        const char *tile=std::getenv("RBITNET_QWEN4_CUDA_DENSE_TOKEN_TILE");
        return tile ? std::strcmp(tile,"8")==0 : !std::getenv("RBITNET_QWEN4_CUDA_GROUPED_EXPERTS");
    }();
    static const bool narrow_cta=[] {
        const char *warps=std::getenv("RBITNET_QWEN4_CUDA_DENSE_WARPS");
        return warps && std::strcmp(warps,"4")==0;
    }();
    if (reuse && qwen4_dense_storage && tokens >= 16 && cols <= qwen4_dense_cols
        && rows <= qwen4_dense_rows && cols % 256 == 0
        && ((rows % 64 == 0 && (kind == QuantKind::Q4_K || kind == QuantKind::Q6_K))
            || (kind == QuantKind::Q8_0 && qwen4_dense_mode() != Qwen4DenseMode::K))) {
        if (qwen4_dense_mode() == Qwen4DenseMode::Refine)
            launch_qwen4_dense_mma<2>(kind, weights, row_bytes, input, cols, rows, tokens, output, stream);
        else
            launch_qwen4_dense_mma<1>(kind, weights, row_bytes, input, cols, rows, tokens, output, stream);
        return;
    }
    const bool wide_hc=kind==QuantKind::Q8_0 && cols>=4096;
    if(reuse && tokens>=8 && (rows>=1024 || (wide_hc && tokens>=24))) {
        if(wide_token_tile && tokens>=16) {
            if(narrow_cta)
                launch_reused_row_gemm<8,4>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
            else
                launch_reused_row_gemm<8>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
        } else if(narrow_cta)
            launch_reused_row_gemm<4,4>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
        else
            launch_reused_row_gemm<4>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
    } else if(reuse && tokens>=8 && wide_hc)
        launch_reused_row_gemm<2>(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
    else
        launch_ordered_warps(kind,weights,row_bytes,input,cols,rows,tokens,output,stream);
}

struct OrderedGemmDiagnostic {
    cudaStream_t stream=nullptr;cudaEvent_t start=nullptr,stop=nullptr;
    uint8_t *w=nullptr;float *x=nullptr,*y=nullptr,*reference=nullptr;
    ~OrderedGemmDiagnostic() {
        if(stream)cudaStreamSynchronize(stream);
        if(start)cudaEventDestroy(start);if(stop)cudaEventDestroy(stop);
        if(w)cudaFree(w);if(x)cudaFree(x);if(y)cudaFree(y);if(reference)cudaFree(reference);
        if(stream)cudaStreamDestroy(stream);
    }
};
}

extern "C" {
// mode0=ordered warps; 1=MXFP4 4rows*4tokens; 2=MXFP4 2rows*8tokens;
// mode3=the original token GEMV launches, 4/5=two/four tokens per warp.
// Modes 6/7 use the existing SIMT/compensated Tensor Core kernels.
// Mode 8 reuses eight tokens. Modes 9/10 use four warps with eight/four tokens.
// Mode 11 exercises the production ordered dispatch, including tail fallback.
int rbitnet_cuda_ordered_gemm_check(unsigned type,const void *weights,size_t row_bytes,
    const float *input,unsigned cols,unsigned rows,unsigned tokens,unsigned mode,
    unsigned repeats,float *out,float *reference,float *elapsed_ms) {
    QuantKind kind;
    if(!weights || !input || !out || !reference || !elapsed_ms || !resident_kind(type,kind)
        || !cols || cols>32768 || !rows || rows>65536 || !tokens || tokens>128
        || size_t(rows)*tokens>2097152 || mode>11 || ((mode==1 || mode==2) && type!=39)
        || (mode==7 && !tf32_prefill_supported())
        || !repeats || repeats>1000)return 1;
    unsigned block=type==0?1:(type==12 || type==13 || type==14)?256:32;
    unsigned bytes=type==0?4:type==2?18:type==6?22:type==8?34:type==12?144:type==13?176:type==14?210:17;
    if(cols%block || row_bytes!=size_t(cols/block)*bytes || size_t(rows)*row_bytes>256u*1024u*1024u)return 1;
    OrderedGemmDiagnostic d;
    const size_t weight_bytes=size_t(rows)*row_bytes,input_bytes=size_t(tokens)*cols*sizeof(float),output_bytes=size_t(tokens)*rows*sizeof(float);
    if(cudaStreamCreateWithFlags(&d.stream,cudaStreamNonBlocking)!=cudaSuccess
        || cudaEventCreate(&d.start)!=cudaSuccess || cudaEventCreate(&d.stop)!=cudaSuccess)return 2;
    {MemoryCategoryScope category(MemoryWeights);if(cudaMalloc(reinterpret_cast<void**>(&d.w),weight_bytes)!=cudaSuccess)return 2;}
    if(cudaMalloc(reinterpret_cast<void**>(&d.x),input_bytes)!=cudaSuccess
        || cudaMalloc(reinterpret_cast<void**>(&d.y),output_bytes)!=cudaSuccess
        || cudaMalloc(reinterpret_cast<void**>(&d.reference),output_bytes)!=cudaSuccess
        || cudaMemcpyAsync(d.w,weights,weight_bytes,cudaMemcpyHostToDevice,d.stream)!=cudaSuccess
        || cudaMemcpyAsync(d.x,input,input_bytes,cudaMemcpyHostToDevice,d.stream)!=cudaSuccess)return 2;
    auto launch=[&] {
        if(mode==3)for(unsigned t=0;t<tokens;t++)launch_quant_kernel(kind,d.w,row_bytes,d.x+size_t(t)*cols,cols,rows,rows,d.y+size_t(t)*rows,d.stream);
        else if(mode==4)launch_reused_row_gemm<2>(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==5)launch_reused_row_gemm<4>(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==6)launch_prefill_gemm(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==7) {
            dim3 grid((rows+31)/32,(tokens+31)/32);
#define DIAG_TF32(K) case QuantKind::K: quant_prefill_tf32x3<QuantKind::K><<<grid,128,0,d.stream>>>(d.w,row_bytes,d.x,cols,rows,tokens,d.y);break
            switch(kind) {
                DIAG_TF32(F32); DIAG_TF32(Q4_0); DIAG_TF32(Q5_0); DIAG_TF32(Q8_0);
                DIAG_TF32(Q4_K); DIAG_TF32(Q5_K); DIAG_TF32(Q6_K); DIAG_TF32(MXFP4);
            }
#undef DIAG_TF32
        }
        else if(mode==11)launch_ordered_gemm(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==8)launch_reused_row_gemm<8>(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==9)launch_reused_row_gemm<8,4>(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else if(mode==10)launch_reused_row_gemm<4,4>(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream);
        else launch_ordered_warps(kind,d.w,row_bytes,d.x,cols,rows,tokens,d.y,d.stream,mode);
    };
    launch(); // One warmup, excluded from the CUDA event interval.
    if(cudaGetLastError()!=cudaSuccess || cudaEventRecord(d.start,d.stream)!=cudaSuccess)return 3;
    for(unsigned i=0;i<repeats;i++)launch();
    if(cudaGetLastError()!=cudaSuccess || cudaEventRecord(d.stop,d.stream)!=cudaSuccess
        || cudaEventSynchronize(d.stop)!=cudaSuccess || cudaEventElapsedTime(elapsed_ms,d.start,d.stop)!=cudaSuccess)return 3;
    *elapsed_ms/=float(repeats);
    for(unsigned t=0;t<tokens;t++)launch_quant_kernel(kind,d.w,row_bytes,d.x+size_t(t)*cols,cols,rows,rows,d.reference+size_t(t)*rows,d.stream,false);
    if(cudaGetLastError()!=cudaSuccess
        || cudaMemcpyAsync(out,d.y,output_bytes,cudaMemcpyDeviceToHost,d.stream)!=cudaSuccess
        || cudaMemcpyAsync(reference,d.reference,output_bytes,cudaMemcpyDeviceToHost,d.stream)!=cudaSuccess
        || cudaStreamSynchronize(d.stream)!=cudaSuccess)return 3;
    return 0;
}
}
