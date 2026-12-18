// SPDX-License-Identifier: MIT
// Grouping of the routed FFN's actual token/slot assignments.
#include "iquant_reused_gate_up.cuh"

namespace {
constexpr unsigned grouped_token_limit = qwen4_resident_tokens;
constexpr unsigned grouped_max_grid_blocks = 1024;
constexpr unsigned grouped_expert_limit = 256;
constexpr unsigned grouped_tile_count_mask = 0xffffu;
constexpr unsigned grouped_fused_gate_up_flag = 1u << 17;

struct Qwen4GroupedMode {
    unsigned tile;
    bool gate, down, automatic;
};

Qwen4GroupedMode qwen4_configured_grouped_mode() {
    static const Qwen4GroupedMode configured = [] {
        const char *enabled = std::getenv("RBITNET_QWEN4_CUDA_GROUPED_EXPERTS");
        if (enabled && std::strcmp(enabled, "1") != 0) return Qwen4GroupedMode{};
        const char *tile = std::getenv("RBITNET_QWEN4_CUDA_GROUPED_EXPERT_TILE");
        const char *stage = std::getenv("RBITNET_QWEN4_CUDA_GROUPED_EXPERT_STAGE");
        const char *fused = std::getenv("RBITNET_QWEN4_CUDA_GROUPED_FUSED_GATE_UP");
        unsigned tile_mode = !enabled && !tile ? 8 : 4;
        if (tile && std::strcmp(tile, "2") == 0) tile_mode = 2;
        if (tile && std::strcmp(tile, "8") == 0) tile_mode = 8;
        if (fused && std::strcmp(fused, "1") == 0) tile_mode |= grouped_fused_gate_up_flag;
        return Qwen4GroupedMode{
            tile_mode,
            !stage || std::strcmp(stage, "down") != 0,
            !stage || std::strcmp(stage, "gate") != 0,
            !enabled,
        };
    }();
    return configured;
}

Qwen4GroupedMode qwen4_grouped_mode(const RbitnetQwen4JointFfnConfig &config, unsigned tokens) {
    const auto mode = qwen4_configured_grouped_mode();
    // Only auto-select the measured 35B-A3B layout. Tiny tails rarely
    // reuse an expert enough to pay for scheduling and a second reduction.
    if (mode.automatic && (tokens < 16 || config.width != 2048 || config.routed_hidden != 512
        || config.shared_hidden != 512 || config.experts != 256 || config.selected != 8))
        return {};
    return tokens >= 2 && tokens <= grouped_token_limit && config.width <= 32768
        && config.routed_hidden <= 65536 ? mode : Qwen4GroupedMode{};
}

unsigned qwen4_grouped_grid_blocks(unsigned rows, unsigned tokens) {
    const unsigned row_tiles = (rows + joint_batch_slots - 1) / joint_batch_slots;
    const unsigned possible = row_tiles * tokens * joint_batch_slots;
    return possible < grouped_max_grid_blocks ? possible : grouped_max_grid_blocks;
}

template<unsigned Capacity, typename Index = unsigned>
struct Qwen4ExpertTileStorage {
    unsigned expert, count;
    Index assignments[Capacity]; // Token-major index in the original top-k slots.
};
using Qwen4ExpertTile = Qwen4ExpertTileStorage<4>;
using Qwen4WideExpertTile = Qwen4ExpertTileStorage<8>;

// Even at 512 tokens each top-k assignment fits in 12 bits. Keep the
// existing schedule allocation and Q8 scratch offset for double-width tiles.
using Qwen4MmqTile = Qwen4ExpertTileStorage<16, uint16_t>;
using Qwen4Mma32Tile = Qwen4ExpertTileStorage<32, uint16_t>;
// One short tail per expert. The other tiles each consume at least
// 17 assignments. Both schedules fit the existing 8-wide allocation.
constexpr unsigned mma32_min_tokens = 256;
static_assert(sizeof(unsigned) + grouped_expert_limit * sizeof(Qwen4MmqTile)
    + (grouped_token_limit * joint_batch_slots / 17) * sizeof(Qwen4Mma32Tile)
    <= mma32_min_tokens * joint_batch_slots * sizeof(Qwen4WideExpertTile));

__host__ __device__ inline Qwen4Mma32Tile *qwen4_long_tiles(Qwen4ExpertTile *tiles) {
    return reinterpret_cast<Qwen4Mma32Tile *>(
        reinterpret_cast<Qwen4MmqTile *>(tiles) + grouped_expert_limit);
}
static_assert(sizeof(Qwen4MmqTile) == sizeof(Qwen4WideExpertTile));
static_assert(grouped_token_limit * joint_batch_slots <= 65536);

size_t qwen4_grouped_schedule_cells(unsigned tokens) {
    static_assert(sizeof(unsigned) == sizeof(float));
    static_assert(sizeof(Qwen4ExpertTile) % sizeof(float) == 0);
    static_assert(sizeof(Qwen4WideExpertTile) % sizeof(float) == 0);
    const unsigned tile_size = qwen4_configured_grouped_mode().tile & grouped_tile_count_mask;
    const size_t tile_bytes = tile_size == 8 ? sizeof(Qwen4WideExpertTile) : sizeof(Qwen4ExpertTile);
    // With no repeated expert, each assignment can require its own tile.
    return 1 + size_t(tokens) * joint_batch_slots * (tile_bytes / sizeof(float));
}

template<unsigned Capacity, typename Index>
__device__ __forceinline__ void qwen4_grouped_write_member(Qwen4ExpertTileStorage<Capacity, Index> *tiles,
    unsigned index, unsigned capacity, unsigned expert, unsigned rank, unsigned expert_count,
    unsigned assignment) {
    const unsigned member = rank % capacity;
    auto &tile = tiles[index];
    tile.assignments[member] = assignment;
    if (member == 0) {
        tile.expert = expert;
        tile.count = min(capacity, expert_count - rank);
        // Missing members duplicate a valid input for warp-wide loads. They never write outputs.
        for (unsigned j = tile.count; j < Capacity; ++j) tile.assignments[j] = assignment;
    }
}

__global__ void qwen4_grouped_schedule(JointBatchWorkspace workspace, unsigned tokens,
    unsigned experts, unsigned tile_mode, unsigned *tile_count, Qwen4ExpertTile *tiles) {
    static_assert(joint_threads == grouped_expert_limit);
    static_assert(grouped_token_limit * joint_batch_slots <= grouped_tile_count_mask);
    constexpr unsigned assignments_per_lane =
        (grouped_token_limit * joint_batch_slots + joint_threads - 1) / joint_threads;
    __shared__ unsigned counts[grouped_expert_limit], offsets[grouped_expert_limit];
    __shared__ unsigned tails[grouped_expert_limit];
    const unsigned tile_size = tile_mode & grouped_tile_count_mask;
    const unsigned lane = threadIdx.x;
    const unsigned total = tokens * joint_batch_slots;
    counts[lane] = 0;
    __syncthreads();

    unsigned ids[assignments_per_lane]{}, ranks[assignments_per_lane]{};
    #pragma unroll
    for (unsigned i = 0; i < assignments_per_lane; ++i) {
        const unsigned assignment = lane + i * joint_threads;
        if (assignment < total) {
            const unsigned expert = workspace.ids(assignment / joint_batch_slots)[assignment % joint_batch_slots];
            ids[i] = expert;
            ranks[i] = atomicAdd(counts + expert, 1u);
        }
    }
    __syncthreads();
    if (lane == 0) {
        unsigned offset = 0, tail = 0;
        for (unsigned expert = 0; expert < experts; ++expert) {
            offsets[expert] = offset;
            if (tile_size == 32) {
                tails[expert] = tail;
                const unsigned rem = counts[expert] % 32;
                tail += rem && rem <= 16;
                offset += counts[expert] / 32 + (rem > 16);
            } else {
                offset += (counts[expert] + tile_size - 1) / tile_size;
            }
        }
        if (tile_size == 32) {
            tile_count[0] = tail;
            tile_count[1] = offset;
        } else *tile_count = offset;
    }
    __syncthreads();

    #pragma unroll
    for (unsigned i = 0; i < assignments_per_lane; ++i) {
        const unsigned assignment = lane + i * joint_threads;
        if (assignment < total) {
            const unsigned expert = ids[i], rank = ranks[i];
            const unsigned index = offsets[expert] + rank / tile_size;
            if (tile_size == 32) {
                if (counts[expert] - (rank / 32) * 32 <= 16)
                    qwen4_grouped_write_member(reinterpret_cast<Qwen4MmqTile *>(tiles),
                        tails[expert], 16, expert, rank, counts[expert], assignment);
                else
                    qwen4_grouped_write_member(qwen4_long_tiles(tiles),
                        index, 32, expert, rank, counts[expert], assignment);
            } else if (tile_size == 16) {
                qwen4_grouped_write_member(reinterpret_cast<Qwen4MmqTile *>(tiles),
                    index, tile_size, expert, rank, counts[expert], assignment);
            } else if (tile_size == 8) {
                qwen4_grouped_write_member(reinterpret_cast<Qwen4WideExpertTile *>(tiles),
                    index, tile_size, expert, rank, counts[expert], assignment);
            } else {
                qwen4_grouped_write_member(tiles, index, tile_size, expert, rank, counts[expert], assignment);
            }
        }
    }
}

template<unsigned Type, unsigned Tokens>
__device__ __forceinline__ void qwen4_grouped_row_dots(const RbitnetIqCodebooks &tables,
    const uint8_t *row, const float *const (&inputs)[Tokens], unsigned columns,
    float (&values)[Tokens]) {
    if constexpr (Tokens == 1) {
        values[0] = iq_row_dot<Type>(tables, row, inputs[0], columns);
    } else {
        iq_reused_row_dots<Type, Tokens>(tables, row, inputs, columns, values);
    }
}

template<unsigned Type, unsigned Tokens, bool Paired, unsigned Capacity>
__device__ __forceinline__ void qwen4_grouped_gate_up_row(const RbitnetIqCodebooks &tables,
    const uint8_t *gate, const uint8_t *up, unsigned width, unsigned hidden, unsigned row,
    const float *inputs, const Qwen4ExpertTileStorage<Capacity> &tile, JointBatchWorkspace workspace) {
    const float *rows[Tokens];
    #pragma unroll
    for (unsigned i = 0; i < Tokens; ++i) {
        rows[i] = inputs + size_t(tile.assignments[i] / joint_batch_slots) * width;
    }
    float g[Tokens], u[Tokens];
    if constexpr (Paired && Tokens <= 4) {
        iq_reused_gate_up_dots<Type, Tokens>(tables, gate, up, rows, width, g, u);
    } else {
        qwen4_grouped_row_dots<Type, Tokens>(tables, gate, rows, width, g);
        qwen4_grouped_row_dots<Type, Tokens>(tables, up, rows, width, u);
    }
    if (threadIdx.x % joint_warp != 0) return;
    #pragma unroll
    for (unsigned i = 0; i < Tokens; ++i) {
        if (i < tile.count) {
            const unsigned token = tile.assignments[i] / joint_batch_slots;
            const unsigned slot = tile.assignments[i] % joint_batch_slots;
            workspace.activation(token)[size_t(slot) * hidden + row] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
        }
    }
}

template<unsigned Type, unsigned Capacity, bool Paired>
__global__ void qwen4_grouped_gate_up(const RbitnetIqCodebooks *codebooks,
    const uint8_t *gate, const uint8_t *up, size_t row_bytes, unsigned width, unsigned hidden,
    const float *inputs, JointBatchWorkspace workspace, const unsigned *tile_count,
    const Qwen4ExpertTileStorage<Capacity> *tiles) {
    const unsigned row_tiles = (hidden + joint_batch_slots - 1) / joint_batch_slots;
    const unsigned work_tiles = *tile_count * row_tiles;
    for (unsigned work = blockIdx.x; work < work_tiles; work += gridDim.x) {
        const unsigned row = (work % row_tiles) * joint_batch_slots + threadIdx.x / joint_warp;
        if (row >= hidden) continue;
        const auto tile = tiles[work / row_tiles];
        const size_t offset = (size_t(tile.expert) * hidden + row) * row_bytes;
        const auto *g = gate + offset, *u = up + offset;
        if (tile.count == 1) {
            qwen4_grouped_gate_up_row<Type, 1, Paired>(*codebooks, g, u,
                width, hidden, row, inputs, tile, workspace);
        } else if (tile.count == 2) {
            qwen4_grouped_gate_up_row<Type, 2, Paired>(*codebooks, g, u,
                width, hidden, row, inputs, tile, workspace);
        } else {
            if constexpr (Capacity == 8) {
                if (tile.count > 4) {
                    qwen4_grouped_gate_up_row<Type, 8, Paired>(*codebooks, g, u,
                        width, hidden, row, inputs, tile, workspace);
                    continue;
                }
            }
            qwen4_grouped_gate_up_row<Type, 4, Paired>(*codebooks, g, u,
                width, hidden, row, inputs, tile, workspace);
        }
    }
}

template<unsigned Type, unsigned Tokens, unsigned Capacity>
__device__ __forceinline__ void qwen4_grouped_down_row(const RbitnetIqCodebooks &tables,
    const uint8_t *down, unsigned width, unsigned hidden, unsigned row,
    const Qwen4ExpertTileStorage<Capacity> &tile, JointBatchWorkspace workspace) {
    const float *rows[Tokens];
    #pragma unroll
    for (unsigned i = 0; i < Tokens; ++i) {
        const unsigned token = tile.assignments[i] / joint_batch_slots;
        const unsigned slot = tile.assignments[i] % joint_batch_slots;
        rows[i] = workspace.activation(token) + size_t(slot) * hidden;
    }
    float values[Tokens];
    qwen4_grouped_row_dots<Type, Tokens>(tables, down, rows, hidden, values);
    if (threadIdx.x % joint_warp != 0) return;
    #pragma unroll
    for (unsigned i = 0; i < Tokens; ++i) {
        if (i < tile.count) {
            const unsigned token = tile.assignments[i] / joint_batch_slots;
            const unsigned slot = tile.assignments[i] % joint_batch_slots;
            float *contributions = workspace.activation(token) + size_t(joint_batch_slots) * hidden;
            contributions[size_t(slot) * width + row] =
                __fmul_rn(workspace.probabilities(token)[slot], values[i]);
        }
    }
}

template<unsigned Type, unsigned RowsPerCta, unsigned Capacity>
__global__ void qwen4_grouped_down(const RbitnetIqCodebooks *codebooks,
    const uint8_t *down, size_t row_bytes, unsigned width, unsigned hidden,
    JointBatchWorkspace workspace, const unsigned *tile_count, const Qwen4ExpertTileStorage<Capacity> *tiles) {
    const unsigned row_tiles = (width + RowsPerCta - 1) / RowsPerCta;
    const unsigned work_tiles = *tile_count * row_tiles;
    for (unsigned work = blockIdx.x; work < work_tiles; work += gridDim.x) {
        const unsigned row = (work % row_tiles) * RowsPerCta + threadIdx.x / joint_warp;
        if (row >= width) continue;
        const auto tile = tiles[work / row_tiles];
        const auto *weights = down + (size_t(tile.expert) * width + row) * row_bytes;
        if (tile.count == 1) {
            qwen4_grouped_down_row<Type, 1>(*codebooks, weights, width, hidden, row, tile, workspace);
        } else if (tile.count == 2) {
            qwen4_grouped_down_row<Type, 2>(*codebooks, weights, width, hidden, row, tile, workspace);
        } else {
            if constexpr (Capacity == 8) {
                if (tile.count > 4) {
                    qwen4_grouped_down_row<Type, 8>(*codebooks, weights, width, hidden, row, tile, workspace);
                    continue;
                }
            }
            qwen4_grouped_down_row<Type, 4>(*codebooks, weights, width, hidden, row, tile, workspace);
        }
    }
}

__global__ void qwen4_grouped_reduce(JointBatchWorkspace workspace, unsigned width, unsigned hidden) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= width) return;
    const unsigned token = blockIdx.y;
    const float *contributions = workspace.activation(token) + size_t(joint_batch_slots) * hidden;
    float sum = 0.0f;
    // Sum in original top-k slot order, regardless of the order of the expert tiles.
    for (unsigned slot = 0; slot < joint_batch_slots; ++slot) {
        sum = __fadd_rn(sum, contributions[size_t(slot) * width + row]);
    }
    workspace.routed(token)[row] = sum;
}
}
