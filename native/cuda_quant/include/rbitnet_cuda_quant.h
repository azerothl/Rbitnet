/* SPDX-License-Identifier: MIT
 * Optional native ABI for Rbitnet quantized matvec (#22 Gate E).
 *
 * Host entrypoints take host pointers for W/x/y.
 * *_matvec_device entrypoints take device-resident W and host x/y (upload x, download y).
 *
 * Return 0 on success, non-zero on failure.
 */
#ifndef RBITNET_CUDA_QUANT_H
#define RBITNET_CUDA_QUANT_H

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define RBITNET_CUDA_API __declspec(dllexport)
#else
#define RBITNET_CUDA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Package ABI. Bump when bundled server and library must be upgraded together. */
RBITNET_CUDA_API unsigned rbitnet_cuda_quant_abi_version(void);

/* Optional unified model-managed allocation ledger. The limit covers Rust-owned
 * weights and every native KV/activation/snapshot/scratch allocation. It excludes
 * CUDA driver/module/graph internals. Configure only a single current device;
 * margin is left free on the device and existing live allocations are counted.
 * Categories: weights=0, KV/state=1, activations=2, prefix=3, expert slots=4,
 * scratch=5, other=6. Views/leases share their owner's one allocation. */
typedef struct {
    uint64_t version, limit, live, peak, allocations, refusals;
    uint64_t categories[7];
} RbitnetCudaMemoryStats;
RBITNET_CUDA_API int rbitnet_cuda_memory_configure(uint64_t limit, uint64_t margin);
RBITNET_CUDA_API int rbitnet_cuda_memory_stats(RbitnetCudaMemoryStats *stats);
RBITNET_CUDA_API int rbitnet_cuda_memory_alloc(void **pointer, size_t bytes, unsigned category);
RBITNET_CUDA_API int rbitnet_cuda_memory_free(void *pointer);

// Shared-weight SIMT quantized GEMM. All three pointers are device addresses;
// input is [tokens, columns], output [tokens, rows]. Synchronizes on return.
RBITNET_CUDA_API int rbitnet_cuda_quant_gemm_device(unsigned type, const void *weights,
    size_t row_bytes, const float *input, unsigned columns, unsigned rows, unsigned tokens, float *output);
RBITNET_CUDA_API int rbitnet_cuda_gqa_prefill(const float *k, const float *v, const float *q,
    unsigned base_pos, unsigned n_tokens, unsigned n_kv, unsigned n_head, unsigned head_dim,
    float scale, float *y);
typedef struct RbitnetQwen3Layer {
    const void *q, *k, *v, *o, *gate, *up, *down;
    size_t q_bytes, k_bytes, v_bytes, o_bytes, gate_bytes, up_bytes, down_bytes;
    unsigned q_type, k_type, v_type, o_type, gate_type, up_type, down_type;
    const float *attn_norm, *q_norm, *k_norm, *ffn_norm;
    float *k_cache, *v_cache;
} RbitnetQwen3Layer;
RBITNET_CUDA_API int rbitnet_cuda_qwen3_chunk(float *xs, RbitnetQwen3Layer *layers, unsigned n_layers,
    unsigned n_tokens, unsigned base_pos, unsigned hidden, unsigned n_head, unsigned n_kv_head,
    unsigned head_dim, unsigned n_ff, float eps, float rope_theta);

RBITNET_CUDA_API int rbitnet_cuda_q4_0_matvec(
    const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q8_0_matvec(
    const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q4_k_matvec(
    const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q6_k_matvec(
    const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);

RBITNET_CUDA_API int rbitnet_cuda_q4_0_matvec_device(
    const void *d_w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q8_0_matvec_device(
    const void *d_w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q4_k_matvec_device(
    const void *d_w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q6_k_matvec_device(
    const void *d_w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);

RBITNET_CUDA_API int rbitnet_cuda_f32_matvec(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_f32_matvec_device(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q5_0_matvec(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q5_0_matvec_device(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q5_k_matvec(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_q5_k_matvec_device(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_mxfp4_matvec(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_mxfp4_matvec_device(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_tq2_0_matvec(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
RBITNET_CUDA_API int rbitnet_cuda_tq2_0_matvec_device(const void *w, size_t row_bytes, const float *x, size_t x_len, size_t ne1, float *y);
// I2_S codes are already resident. Activations use the CPU i8 quantizer so
// CPU/CUDA agree on rounding, activation sum and weight scale.
RBITNET_CUDA_API int rbitnet_cuda_i2_s_matvec_device(const void *w, size_t row_bytes,
    const int8_t *x, size_t cols, size_t rows, int32_t activation_sum,
    float activation_scale, float weight_scale, float *y);
typedef struct RbitnetI2sActivationScale {
    int32_t sum;
    float scale;
} RbitnetI2sActivationScale;
RBITNET_CUDA_API int rbitnet_cuda_i2_s_batch_device(const void *w, size_t row_bytes,
    const int8_t *x, size_t cols, size_t rows, size_t tokens,
    const RbitnetI2sActivationScale *scales, float weight_scale, float *y);

RBITNET_CUDA_API int rbitnet_cuda_quant_matvec_batch_device(unsigned ty, const void *w, size_t row_bytes,
    const float *x, size_t cols, size_t rows, size_t batches, float *y);

RBITNET_CUDA_API void *rbitnet_cuda_attention_create(size_t capacity,size_t kv_heads,size_t key_dim,size_t value_dim,size_t heads);
RBITNET_CUDA_API void rbitnet_cuda_attention_destroy(void *context);
RBITNET_CUDA_API void rbitnet_cuda_attention_reset(void *context);
RBITNET_CUDA_API int rbitnet_cuda_attention_step(void *context,const float *q,const float *k,const float *v,size_t pos,size_t first,float scale,const float *sinks,float *y);

/* Fully resident dense Llama token graph. Weight pointers are device pointers;
 * normalization/frequency/input/output pointers are host pointers. The caller
 * retains the weights until the context is destroyed. */
typedef struct {
    const void *weights;
    size_t row_bytes;
    unsigned type, cols, rows;
} RbitnetLlamaMatrix;
typedef struct {
    RbitnetLlamaMatrix q, k, v, out, gate, up, down;
    const float *attn_norm, *ffn_norm;
} RbitnetLlamaLayer;
typedef struct {
    unsigned embd, ffn, vocab, layers, heads, kv_heads, head_dim, rotary, capacity, window, graphs;
    float epsilon;
} RbitnetLlamaConfig;
RBITNET_CUDA_API void *rbitnet_cuda_llama_create(const RbitnetLlamaConfig*, const RbitnetLlamaLayer*, const RbitnetLlamaMatrix*, const float *output_norm, const float *rope_frequency);
RBITNET_CUDA_API void rbitnet_cuda_llama_destroy(void*);
// Optional SIMT quantized GEMM prefill, 1..128 tokens, causal attention.
RBITNET_CUDA_API int rbitnet_cuda_llama_prefill(void *context, const float *embeddings,
    unsigned position, unsigned count, unsigned mode, float *logits, unsigned *token);
/* Optional per-position verification, 1..16 tokens. Mode 1 downloads
 * count*vocab logits; mode 2 downloads count argmax IDs. Reject mode 0.
 * truncate only adjusts valid dense KV length after a synchronized verification. */
RBITNET_CUDA_API int rbitnet_cuda_llama_verify(void*,const float*,unsigned,unsigned,unsigned,float*,unsigned*);
RBITNET_CUDA_API int rbitnet_cuda_llama_truncate(void*,unsigned length);
/* mode: 0=transform only; 1=download F32 logits; 2=download greedy token only.
 * pos=0 starts a fresh sequence; only sequential positions are accepted. */
RBITNET_CUDA_API int rbitnet_cuda_llama_step(void*, const float *embedding, unsigned pos, unsigned mode, float *logits, unsigned *token);
/* Immutable device snapshots contain the first length tokens, not unused capacity.
 * Restore may truncate an attention snapshot. The caller owns/destroys the snapshot
 * independently of its source context and keeps it scoped to the same model. */
RBITNET_CUDA_API void *rbitnet_cuda_llama_snapshot(void*, unsigned length);
RBITNET_CUDA_API void rbitnet_cuda_llama_snapshot_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_llama_restore(void*, const void *snapshot, unsigned length);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif
typedef struct { unsigned embd, ffn, experts, used, oai; } RbitnetMoeConfig;
RBITNET_CUDA_API void *rbitnet_cuda_moe_create(const RbitnetMoeConfig *cfg,
    const RbitnetLlamaMatrix *gate, const RbitnetLlamaMatrix *up, const RbitnetLlamaMatrix *down,
    const float *gate_bias, const float *up_bias, const float *down_bias);
RBITNET_CUDA_API void rbitnet_cuda_moe_destroy(void *context);
// Optional expert-cache API. Descriptors retain full-bank shapes, but weight
// addresses are supplied per selected expert to each synchronous step.
RBITNET_CUDA_API void *rbitnet_cuda_moe_dynamic_create(const RbitnetMoeConfig *cfg,
    const RbitnetLlamaMatrix *gate, const RbitnetLlamaMatrix *up, const RbitnetLlamaMatrix *down,
    const float *gate_bias, const float *up_bias, const float *down_bias);
RBITNET_CUDA_API int rbitnet_cuda_moe_dynamic_step(void *context, const float *input,
    const unsigned *experts, const float *probabilities, float *output, const void *const *selected);
RBITNET_CUDA_API int rbitnet_cuda_moe_step(void *context,const float *input,
    const unsigned *experts,const float *probabilities,float *output);

/* Optional fully resident GPT-OSS token graph. Expert contexts and matrix
 * weights are borrowed, exclusive to this runtime, and must outlive it. Host
 * norm/bias/frequency arrays are copied during creation. Fixed expert banks only.
 * Top-k uses Rust total_cmp order and the lower expert ID wins ties. */
typedef struct {
    unsigned embd,vocab,layers,heads,kv_heads,head_dim,rotary,capacity,window,experts,used,graphs,split,ordered;
    float epsilon,rope_magnitude,weight_scale;
} RbitnetGptConfig;
typedef struct {
    RbitnetLlamaMatrix q,k,v,out,router;
    const float *attn_norm,*ffn_norm,*q_bias,*k_bias,*v_bias,*out_bias,*router_bias,*selection_bias,*sinks;
    void *moe;
} RbitnetGptLayer;
RBITNET_CUDA_API void *rbitnet_cuda_gpt_full_create(const RbitnetGptConfig*,const RbitnetGptLayer*,
    const RbitnetLlamaMatrix *head,const float *output_norm,const float *frequency);
RBITNET_CUDA_API void rbitnet_cuda_gpt_full_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_full_step(void*,const float*,unsigned position,unsigned mode,float*,unsigned*);
/* Host-admitted GPT segments retain attention/KV/backbone on device. Each
 * token is begin, then prepare/finish in increasing layer order, then end.
 * Finish accepts a dynamic selected pointer table or a host routed FFN output.
 * The caller retains every selected owner through synchronous finish completion.
 * Begin at zero abandons an interrupted token; a position beyond filled fails. */
RBITNET_CUDA_API void *rbitnet_cuda_gpt_segmented_create(const RbitnetGptConfig*,const RbitnetGptLayer*,const RbitnetLlamaMatrix*,const float*,const float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_begin(void*,const float*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_prepare(void*,unsigned,unsigned*,float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_ffn_input(void*,float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_finish(void*,unsigned,const void *const*,const float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_end(void*,unsigned,float*,unsigned*);
/* Compact immutable GPT K/V prefixes, valid only in the creating context's
 * generation. Restore may truncate and safely abandons an interrupted token. */
RBITNET_CUDA_API void *rbitnet_cuda_gpt_snapshot(void*,unsigned);
RBITNET_CUDA_API void rbitnet_cuda_gpt_snapshot_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_restore(void*,const void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_hidden_check(void*,float*);

/* Diagnostic host-array APIs share the production enqueue/router kernels. */
RBITNET_CUDA_API int rbitnet_cuda_gpt_full_hidden_check(void*,const float*,unsigned position,float*);
/* Output per layer: embd hidden values, experts raw router logits, used IDs as F32. */
RBITNET_CUDA_API int rbitnet_cuda_gpt_full_layers_check(void*,const float*,unsigned position,float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_router_check(const float*,const float*,unsigned,unsigned,float,unsigned*,float*);

/* A complete dense Qwen3.5 recurrent block, including both residuals and FFN.
 * Matrices, in order: qkv, z, beta, alpha, ssm_out, ffn_gate, ffn_up, ffn_down.
 * Matrix weights are device pointers retained by the caller. All other pointers
 * are host arrays copied during creation; ssm_norm has head*num_v entries. */
typedef struct {
    unsigned embd, ffn, head, num_k, num_v, conv, graphs;
    float epsilon;
} RbitnetQwenRecurrentConfig;
RBITNET_CUDA_API void *rbitnet_cuda_qwen_recurrent_create(const RbitnetQwenRecurrentConfig*,
    const RbitnetLlamaMatrix *matrices,const float *attn_norm,const float *ffn_norm,
    const float *conv_weights,const float *dt_bias,const float *a,const float *ssm_norm);
RBITNET_CUDA_API void rbitnet_cuda_qwen_recurrent_destroy(void *context);
RBITNET_CUDA_API void *rbitnet_cuda_qwen_recurrent_snapshot(void *context);
RBITNET_CUDA_API void rbitnet_cuda_qwen_recurrent_snapshot_destroy(void *snapshot);
RBITNET_CUDA_API int rbitnet_cuda_qwen_recurrent_restore(void *context, const void *snapshot, unsigned length);
/* pos=0 clears convolution history and recurrent state. Other positions must
 * be sequential. Failures are reported, never silently restarted on CPU. */
RBITNET_CUDA_API int rbitnet_cuda_qwen_recurrent_step(void *context,const float *input,
    unsigned pos,float *output);

/* Optional dense Qwen full-attention block and whole-token pipeline. Matrix
 * order: q, k, v, out, gate, up, down. Norms/frequency are host arrays.
 * A pipeline borrows its ordered layer contexts (0=recurrent, 1=attention).
 * The caller retains contexts and weights until after pipeline destruction. */
typedef struct {
    unsigned embd, ffn, heads, kv_heads, head_dim, rotary, capacity, gated, graphs;
    float epsilon, scale;
} RbitnetQwenAttentionConfig;
typedef struct { unsigned kind; void *context; } RbitnetQwenFullLayer;
RBITNET_CUDA_API void *rbitnet_cuda_qwen_full_attention_create(const RbitnetQwenAttentionConfig*,
    const RbitnetLlamaMatrix*,const float *attn_norm,const float *ffn_norm,
    const float *q_norm,const float *k_norm,const float *frequency);
RBITNET_CUDA_API void rbitnet_cuda_qwen_full_attention_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_full_attention_step(void*,const float*,unsigned,float*);
RBITNET_CUDA_API void *rbitnet_cuda_qwen_full_attention_snapshot(void*);
RBITNET_CUDA_API void rbitnet_cuda_qwen_full_attention_snapshot_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_full_attention_restore(void*,const void*,unsigned);
RBITNET_CUDA_API void *rbitnet_cuda_qwen_full_create(unsigned embd,unsigned vocab,unsigned capacity,
    unsigned layers,unsigned graphs,const RbitnetQwenFullLayer*,const RbitnetLlamaMatrix *head,
    const float *norm,float epsilon);
RBITNET_CUDA_API void rbitnet_cuda_qwen_full_destroy(void*);
/* mode=0 no output; 1 logits; 2 argmax. One synchronization per token. */
RBITNET_CUDA_API int rbitnet_cuda_qwen_full_step(void*,const float*,unsigned,unsigned,float*,unsigned*);
/* Optional causal dense Qwen block prefill. Configure once before inference.
 * A failed workspace allocation leaves the serial pipeline usable. The last
 * token alone produces logits/argmax; recurrent state is advanced exactly count. */
RBITNET_CUDA_API int rbitnet_cuda_qwen_configure_prefill(void*,unsigned enabled,unsigned tensor);
RBITNET_CUDA_API unsigned rbitnet_cuda_qwen_prefill_capacity(void*);
RBITNET_CUDA_API unsigned rbitnet_cuda_qwen_tensor_gemm_calls(void*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_full_prefill(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);
/* Diagnostic host-array layer block runner, sharing production enqueue kernels.
 * Temporary workspace allocation is for numerical oracles, not a hot path. */
RBITNET_CUDA_API int rbitnet_cuda_qwen_recurrent_prefill_check(void*,const float*,unsigned,unsigned,float*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_attention_prefill_check(void*,const float*,unsigned,unsigned,float*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_full_restored(void*,unsigned length);
/* Number of layers actually configured with the optional split-KV kernels. */
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_split_attention_layers(void*);
/* Number of Tensor Core GEMM launches in the last successful block operation. */
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_tensor_gemm_calls(void*);
/* Configure before first block/capture. Explicit ABI avoids a DLL CRT getenv
 * snapshot diverging from Rust SetEnvironmentVariable on Windows. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_tensor_prefill(void*,unsigned enabled);
/* Select ordered layer projections for speculative verification before the first block. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_ordered_verify(void*,unsigned enabled);
/* Optional dense block capacity, selected before the first prefill or verification. */
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_prefill_256(void *context);
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_tiled_attention(void *context);
/* Scoped diagnostic over consecutive FFN layers. Timed runs use one gate.
 * Optional timings are TF32, packing, and packing plus GEMM, in ms. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_ffn(void *context, unsigned first_layer,
    unsigned layers, unsigned passes, unsigned repeats, unsigned up_layers);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_q8_probe_results(void *context, float *timings);
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_q4k_q8_tile32(void *context);
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_shared(void *context, unsigned groups);
/* Select a 64-token gate/up tile. Mode 1 reads directly, mode 2 or 4 stages that many groups. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_tile64(void *context, unsigned mode);
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_attention(void *context, unsigned passes);
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_attention_shared(void *context, unsigned groups);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_q8_attention_calls(void *context);
/* Single Q4_K down projection diagnostic on full prefill blocks. Timings
 * report TF32x3, packing, and packing plus the tiled product and reduction. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_down(void *context, unsigned layer,
    unsigned repeats);
/* Apply the tiled kernel to eligible Q4_K down projections in the layer mask. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_q8_down_scope(void *context, uint64_t layers);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_q8_down_results(void *context, float *timings);
/* Replace one already enabled three-pass Q4_K down projection with shared-memory MMQ. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_mmq_down(void *context, unsigned layer, unsigned tile);
/* Use the 64-token MMQ tile for every eligible three-pass Q4_K down projection. */
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_q4k_mmq_down_all(void *context);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_mmq_down_calls(void *context);
/* Scoped Q6_K diagnostic. Projection 0 selects down and 1 selects value.
 * Optional timings are the incumbent, Q8 packing, and packing plus GEMM, in ms. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q6k_q8_probe(void *context, unsigned layer,
    unsigned projection, unsigned repeats);
/* Apply Q8 to compatible Q6_K projections selected by the layer masks. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q6k_q8_scope(void *context,
    uint64_t down_layers, uint64_t value_layers);
/* Select the experimental 32-token down tile with direct or shared activations. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q6k_q8_tile32(void *context, unsigned shared);
/* Stage weights and both activation passes for eligible Q6_K down layers. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q6k_mmq_down(void *context, unsigned tile);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q6k_mmq_down_calls(void *context);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q6k_q8_probe_results(void *context, float *timings);
/* Native two-pass Q4_K MMQ for the selected layer's Q, K, output, gate and up projections. */
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_mmq(void *context, unsigned layer, unsigned tile);
RBITNET_CUDA_API uint64_t rbitnet_cuda_llama_q4k_mmq_eligible_layers(void *context);
RBITNET_CUDA_API int rbitnet_cuda_llama_configure_q4k_mmq_scope(void *context, uint64_t layers, unsigned tile);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_mmq_calls(void *context);
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_q4k_mmq_fused(void *context);
RBITNET_CUDA_API int rbitnet_cuda_llama_enable_q4k_mmq_fused_tile(void *context, unsigned tile);
/* Extend only the fused FFN on wide prefill blocks. UINT64_MAX selects all eligible layers. */
RBITNET_CUDA_API int rbitnet_cuda_llama_extend_q4k_mmq_fused(void *context, unsigned tile, uint64_t layers);
RBITNET_CUDA_API unsigned rbitnet_cuda_llama_q4k_mmq_fused_calls(void *context);
RBITNET_CUDA_API unsigned rbitnet_cuda_qwen_split_attention_layers(void*);

/* Diagnostic split-KV oracle runner, using host arrays. The same captured
 * kernels replay each device position; outputs are [step, token, head, dim].
 * Hot model paths use resident scratch and never call this helper. */
RBITNET_CUDA_API int rbitnet_cuda_split_attention_check(const float *k,const float *v,const float *q,
    unsigned capacity,unsigned kv_heads,unsigned heads,unsigned dim,unsigned window,float scale,
    unsigned count,const unsigned *positions,unsigned steps,unsigned graphs,float *out);

/* Diagnostic host-array GGUF GEMM, with same hot kernels and CUDA-event timing.
 * tf32x3=1 requires compute capability >=8.0; unsupported returns 2. */
RBITNET_CUDA_API int rbitnet_cuda_quant_gemm_check(unsigned type,const void *weights,size_t row_bytes,
    const float *input,unsigned columns,unsigned rows,unsigned tokens,unsigned tf32x3,
    unsigned repeats,float *output,float *elapsed_ms);

/* Shared resident output RMSNorm, quantized head and optional greedy reduction.
 * mode=0 downloads logits, mode=1 downloads only the chosen token. */
RBITNET_CUDA_API void *rbitnet_cuda_head_create(const RbitnetLlamaMatrix*,const float *norm,float epsilon);
RBITNET_CUDA_API void rbitnet_cuda_head_destroy(void *context);
RBITNET_CUDA_API int rbitnet_cuda_head_step(void *context,const float *input,unsigned mode,float *logits,unsigned *token);
/* Segmented compressed MLA. All host norm/phase arrays are copied at create;
 * weights and MoE contexts remain borrowed until after destruction. Expert
 * buffers in selected must remain leased through synchronous finish. */
typedef struct {
    unsigned embd,vocab,layers,heads,head_dim,value_dim,rotary,rank,capacity;
    unsigned experts,used,groups,groups_used,sigmoid,weight_norm,ordered,graphs,split,dense_layers;
    float epsilon,rope_magnitude,weight_scale;
} RbitnetMlaConfig;
typedef struct {
    RbitnetLlamaMatrix qa,qb,kva,kb,vb,out,router,shared_gate,shared_up,shared_down;
    const float *attn_norm,*qa_norm,*kv_norm,*ffn_norm,*selection_bias;
    void *moe;
} RbitnetMlaLayer;

RBITNET_CUDA_API void *rbitnet_cuda_mla_full_create(const RbitnetMlaConfig*,const RbitnetMlaLayer*,const RbitnetLlamaMatrix*,const float*,const float*);
RBITNET_CUDA_API void rbitnet_cuda_mla_full_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_begin(void*,const float*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_prepare(void*,unsigned,unsigned*,float*);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_ffn_input(void*,float*);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_finish(void*,unsigned,const void *const*,const float*);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_end(void*,unsigned,float*,unsigned*);
RBITNET_CUDA_API void *rbitnet_cuda_mla_snapshot(void*,unsigned);
RBITNET_CUDA_API void rbitnet_cuda_mla_snapshot_destroy(void*);
RBITNET_CUDA_API int rbitnet_cuda_mla_restore(void*,const void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_mla_hidden_check(void*,float*);
RBITNET_CUDA_API int rbitnet_cuda_mla_router_check(const float*,const float*,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,float,unsigned*,float*);
RBITNET_CUDA_API int rbitnet_cuda_mla_attention_check(const float*,const float*,unsigned,unsigned,unsigned,unsigned,float,unsigned,unsigned,float*);
/* Opt-in fixed-bank MLA block prefill (1..32 tokens). Segmented admission and
 * CPU-routed fallback keep the serial prepare/finish path. */
RBITNET_CUDA_API int rbitnet_cuda_mla_configure_prefill(void*,unsigned capacity);
RBITNET_CUDA_API unsigned rbitnet_cuda_mla_prefill_capacity(void*);
RBITNET_CUDA_API int rbitnet_cuda_mla_full_prefill(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);

/* Diagnostic completion guard; mode1 returns after queueing device work and
 * mode2 abandons a capture. Cleanup waits without inducing a hardware fault. */
RBITNET_CUDA_API int rbitnet_cuda_native_completion_check(unsigned,float*);

/* Opt-in fixed-bank GPT block prefill, configured once before the first token.
 * Capacity 1..512; ordered projections and per-expert grouped FFNs. tile=0 uses
 * ordered warps, tile=1 additionally shares original MXFP4 bytes across tokens.
 * Above 32 the optional per-position verify output is allocated on first use
 * and can fail independently of ordinary last-token prefill.
 * Configure refuses unsupported/over-budget workspaces and leaves serial usable. */
RBITNET_CUDA_API int rbitnet_cuda_gpt_configure_prefill(void*,unsigned capacity,unsigned tile);
RBITNET_CUDA_API unsigned rbitnet_cuda_gpt_prefill_capacity(void*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_full_prefill(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_full_verify(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);
/* Segmented/cache GPT block prefill: batched attention/router, host-admitted FFN.
 * Capacity 1..32; configure once before inference. tile is reserved (0 only). */
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_configure_prefill(void*,unsigned capacity,unsigned tile);
RBITNET_CUDA_API unsigned rbitnet_cuda_gpt_segmented_prefill_capacity(void*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_block_begin(void*,const float*,unsigned pos,unsigned count);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_block_prepare(void*,unsigned layer,unsigned*,float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_block_ffn_input(void*,unsigned token,float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_block_finish(void*,unsigned layer,unsigned token,const void *const*,const float*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_block_end(void*,unsigned mode,float*,unsigned*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_prefill(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);
RBITNET_CUDA_API int rbitnet_cuda_gpt_segmented_verify(void*,const float*,unsigned position,unsigned count,unsigned mode,float*,unsigned*);
/* Numerical/isolated kernel diagnostics take HOST weight/input/output arrays.
 * Not serving paths; their temporary allocations are included in the ledger. */
RBITNET_CUDA_API int rbitnet_cuda_ordered_gemm_check(unsigned,const void*,size_t,const float*,unsigned,unsigned,unsigned,unsigned,unsigned,float*,float*,float*);
RBITNET_CUDA_API int rbitnet_cuda_moe_group_check(const RbitnetMoeConfig*,const RbitnetLlamaMatrix*,const float*,const float*,const float*,const float*,const unsigned*,const float*,unsigned,unsigned,unsigned,unsigned,float*,float*,float*);

RBITNET_CUDA_API int rbitnet_cuda_moe_configure_fused(void*,unsigned enabled);
/* Optional F32 Llama pages. Old dense ABI/config remains unchanged. A peer
 * shares a pool only for exactly matching weight descriptors, norms and RoPE.
 * The caller retains the shared quantized weight buffers through each context. */
typedef struct {
    uint64_t allocated_pages,peak_pages,limit_pages,bytes_per_page,referenced_pages,references;
    uint64_t active_pages,tokens,allocations,reuses,cow_pages,refusals;
} RbitnetPagedKvStats;
RBITNET_CUDA_API void *rbitnet_cuda_llama_create_paged(const RbitnetLlamaConfig*,const RbitnetLlamaLayer*,const RbitnetLlamaMatrix*,const float*,const float*,unsigned,const void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_llama_paged_stats(const void*,RbitnetPagedKvStats*);
RBITNET_CUDA_API int rbitnet_cuda_llama_paged_trim(void*);
RBITNET_CUDA_API void *rbitnet_cuda_llama_create_kv(const RbitnetLlamaConfig*,const RbitnetLlamaLayer*,const RbitnetLlamaMatrix*,const float*,const float*,unsigned,const void*,unsigned,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_qwen_configure_ordered_prefill(void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_configure(void*,unsigned);
RBITNET_CUDA_API uint64_t rbitnet_cuda_qwen_spec_bytes(void*);
RBITNET_CUDA_API size_t rbitnet_cuda_qwen_spec_state_elements(void*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_state_read(void*,float*,size_t);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_save(void*,uint64_t*);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_restore(void*,uint64_t);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_discard(void*,uint64_t);
RBITNET_CUDA_API int rbitnet_cuda_qwen_spec_verify(void*,const float*,size_t,unsigned,unsigned,unsigned,float*,size_t,unsigned*,size_t);

/* F32 host checkpoint transport: caller validates model identity and sealed files. */
RBITNET_CUDA_API int rbitnet_cuda_portable_device_key(unsigned char*,size_t);
RBITNET_CUDA_API size_t rbitnet_cuda_llama_portable_bytes(void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_llama_portable_export(void*,unsigned,float*,size_t);
RBITNET_CUDA_API int rbitnet_cuda_llama_portable_import(void*,unsigned,const float*,size_t);
RBITNET_CUDA_API size_t rbitnet_cuda_qwen_portable_bytes(void*,unsigned);
RBITNET_CUDA_API int rbitnet_cuda_qwen_portable_export(void*,unsigned,float*,size_t);
RBITNET_CUDA_API int rbitnet_cuda_qwen_portable_import(void*,unsigned,const float*,size_t);
#ifdef __cplusplus
}
#endif

#endif /* RBITNET_CUDA_QUANT_H */
