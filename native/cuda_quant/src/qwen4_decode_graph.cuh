// SPDX-License-Identifier: MIT
// Only the kernel chain is captured. Uploads (including the current position)
// and downloads retain the synchronous stack API and its host lifetimes.
namespace {
struct Qwen4Graph {
    cudaGraphExec_t exec = nullptr;
    std::vector<uint64_t> key;
    ~Qwen4Graph() { if (exec) cudaGraphExecDestroy(exec); }
};

void qwen4_graph_experts(std::vector<uint64_t> &key, const RbitnetQwen4FfnDescriptor &f) {
    const auto &c = f.config;
    uint32_t bits;
    std::memcpy(&bits, &c.expert_scale, sizeof(bits));
    key.insert(key.end(), {c.width, c.routed_hidden, c.shared_hidden, c.experts, c.selected, bits});
    for (const auto &m : f.matrices)
        key.insert(key.end(), {reinterpret_cast<uintptr_t>(m.weights), m.row_bytes, m.type, m.cols, m.rows});
    key.push_back(reinterpret_cast<uintptr_t>(f.codebooks));
    key.push_back(reinterpret_cast<uintptr_t>(f.router_bias));
}

template<class Enqueue>
bool qwen4_launch_graph(Qwen4Graph &graph, const std::vector<uint64_t> &key,
    cudaStream_t stream, Enqueue enqueue, const char *label, unsigned position, bool greedy) {
    static const bool trace = std::getenv("RBITNET_QWEN4_TRACE_GRAPHS") != nullptr;
    if (graph.key != key) {
        if (graph.exec) cudaGraphExecDestroy(graph.exec);
        graph.exec = nullptr;
        graph.key = key;
        cudaGraph_t captured = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            const bool ok = enqueue();
            const auto end = cudaStreamEndCapture(stream, &captured);
            if (ok && end == cudaSuccess &&
                cudaGraphInstantiate(&graph.exec, captured, 0) != cudaSuccess)
                graph.exec = nullptr;
            if (captured) cudaGraphDestroy(captured);
        }
        if (trace) std::fprintf(stderr, "%s %s pos=%u greedy=%d\n",
            label, graph.exec ? "capture" : "fallback", position, int(greedy));
        if (!graph.exec) (void)cudaGetLastError();
    } else if (trace && graph.exec) {
        std::fprintf(stderr, "%s replay pos=%u\n", label, position);
    }
    // Never retry a failed launch, which could apply a recurrent step twice.
    if (!graph.exec) return enqueue();
    return cudaGraphLaunch(graph.exec, stream) == cudaSuccess;
}

template<class Enqueue>
bool qwen4_decode_graph(const RbitnetQwen4StackLayer *layers, unsigned count,
    unsigned position, const Qwen4LayerScratch &scratch, const Qwen4HeadPlan &head,
    const Qwen4HeadBuffers &buffers, cudaStream_t stream, Enqueue enqueue, bool automatic) {
    // At most two adjacent KV grids per worker, including the last prompt
    // token when generation begins on a tile boundary.
    static thread_local Qwen4Graph cache[2];
    static thread_local std::vector<uint64_t> key;
    const unsigned grid = position / attention_tile;
    auto &graph = cache[grid % 2];
    key.clear();
    auto ptr = [&](const void *p) { key.push_back(reinterpret_cast<uintptr_t>(p)); };
    auto scalar = [&](float f) {
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof(bits));
        key.push_back(bits);
    };
    auto matrix = [&](const RbitnetLlamaMatrix &m) {
        ptr(m.weights);
        key.insert(key.end(), {m.row_bytes, m.type, m.cols, m.rows});
    };
    auto hyper = [&](const RbitnetQwen4HyperDescriptor &h) {
        for (const auto &m : h.matrices) matrix(m);
        ptr(h.norm);
        key.insert(key.end(), {h.width, h.streams});
        scalar(h.epsilon);
    };
    key.insert(key.end(), {count, grid, unsigned(head.greedy)});
    ptr(scratch.residual);
    ptr(buffers.normalized);
    hyper(*head.hyper);
    matrix(*head.matrix);
    // Compare descriptor fields, never padding or borrowed host addresses.
    // The contexts own immutable projections and state. Attention scratch
    // can grow independently when another API processes a larger chunk.
    for (unsigned i = 0; i < count; ++i) {
        const auto &l = layers[i];
        key.push_back(l.kind);
        if (l.kind) {
            auto *a = static_cast<ResidentQwen4Attention *>(l.context);
            key.push_back(a->graph_id);
            ptr(a->scratch);
        } else {
            key.push_back(static_cast<ResidentQwen4Delta *>(l.context)->graph_id);
        }
        for (const auto &h : l.mixers) hyper(h);
        qwen4_graph_experts(key, l.experts);
    }
    // Check once per new graph, never on the hot replay path. Remember
    // refusals for this key so a low-memory worker uses direct launches.
    if (automatic && graph.key != key
        && (!tf32_prefill_supported() || qwen4_free_mib() < 512)) {
        if (graph.exec) cudaGraphExecDestroy(graph.exec);
        graph.exec = nullptr;
        graph.key = key;
        return enqueue();
    }
    return qwen4_launch_graph(graph, key, stream, enqueue, "QWEN4_GRAPH", position, head.greedy);
}
}
