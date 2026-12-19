// SPDX-License-Identifier: MIT
// Shared by the resident prefill stack and decode graph dispatch.
namespace {
bool qwen4_auto_enabled() {
    static const bool enabled = [] {
        const auto *v = std::getenv("RBITNET_QWEN4_CUDA_AUTO");
        return !v || !std::strcmp(v, "1");
    }();
    return enabled;
}

size_t qwen4_free_mib() {
    size_t available = 0, total = 0;
    if (cudaMemGetInfo(&available, &total) != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return available >> 20;
}

// Fixed for one synchronous Rust prompt, including short tails. Never
// change quantization based on allocations made by an earlier chunk.
thread_local bool qwen4_auto_mma = false;
}

constexpr unsigned qwen4_auto_tokens(size_t mib) {
    return mib >= 960 ? 512 : mib >= 768 ? 256 : mib >= 640 ? 128 : 0;
}
static_assert(qwen4_auto_tokens(639) == 0 && qwen4_auto_tokens(640) == 128
    && qwen4_auto_tokens(767) == 128 && qwen4_auto_tokens(768) == 256
    && qwen4_auto_tokens(959) == 256 && qwen4_auto_tokens(960) == 512);

extern "C" RBITNET_CUDA_API unsigned rbitnet_cuda_qwen4_auto_prefill(unsigned begin) {
    qwen4_auto_mma = false;
    if (!begin || !qwen4_auto_enabled() || !tf32_prefill_supported()) return 0;
    const auto mib = qwen4_free_mib();
    const unsigned tokens = qwen4_auto_tokens(mib);
    qwen4_auto_mma = tokens != 0;
    if (std::getenv("RBITNET_QWEN4_TRACE_CHUNKS"))
        std::fprintf(stderr, "QWEN4_AUTO free_mib=%zu mma_chunk=%u\n", mib, tokens);
    return tokens;
}
