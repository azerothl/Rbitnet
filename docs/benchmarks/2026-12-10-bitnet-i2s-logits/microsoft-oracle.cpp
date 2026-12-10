// Dump one float32 logit row for each chosen or forced continuation token.
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int context_size = 4096;
constexpr int batch_size = 2048;
constexpr int micro_batch_size = 512;
constexpr int thread_count = 4;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

int parse_integer(std::string_view text) {
    int value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end) {
        throw std::runtime_error("invalid integer argument or token ID");
    }
    return value;
}

std::vector<llama_token> read_ids(const char * path) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("could not open token ID file");
    }
    std::vector<llama_token> ids;
    for (std::string value; input >> value;) {
        const int id = parse_integer(value);
        if (id < 0 || ids.size() == context_size) {
            throw std::runtime_error("token ID file is negative or exceeds the context size");
        }
        ids.push_back(id);
    }
    if (!input.eof()) {
        throw std::runtime_error("token ID read failed");
    }
    return ids;
}

void ensure_valid_ids(const std::vector<llama_token> & ids, int vocab_size) {
    if (std::any_of(ids.begin(), ids.end(), [vocab_size](llama_token id) {
        return id >= vocab_size;
    })) {
        throw std::runtime_error("token ID is outside vocabulary");
    }
}

void print_ids(const std::vector<llama_token> & ids) {
    std::cout << '[';
    for (std::size_t n = 0; n < ids.size(); ++n) {
        if (n != 0) {
            std::cout << ',';
        }
        std::cout << ids[n];
    }
    std::cout << ']';
}

void eval(llama_context * ctx, llama_token * ids, int count) {
    if (llama_decode(ctx, llama_batch_get_one(ids, count)) != 0) {
        throw std::runtime_error("llama_decode failed");
    }
}

struct trace_row {
    std::string op;
    std::size_t position;
    std::vector<float> values;
};

struct trace_capture {
    bool active = false;
    std::size_t tokens = 0;
    std::map<std::string, trace_row> rows;
    std::string error;
};

bool is_trace_name(std::string_view name) {
    constexpr std::string_view names[] = {
        "inp_embd", "attn_norm-0", "Qcur-0", "Kcur-0", "Vcur-0", "kqv_out-0",
        "attn_sub_norm-0", "attn_out-0", "ffn_inp-0", "ffn_norm-0",
        "ffn_up-0", "ffn_gate-0", "ffn_swiglu-0", "ffn_sub_out-0", "ffn_sub_norm-0",
        "ffn_down-0", "l_out-0", "l_out-1", "l_out-5", "l_out-29", "result_norm",
    };
    return std::find(std::begin(names), std::end(names), name) != std::end(names);
}

trace_row capture_last_position(const ggml_tensor * tensor, std::size_t prompt_tokens) {
    if (tensor->type != GGML_TYPE_F32 || tensor->nb[0] != sizeof(float) || tensor->ne[3] != 1) {
        throw std::runtime_error("unsupported trace tensor layout");
    }

    const std::string_view name = tensor->name;
    const bool qkv = name == "Qcur-0" || name == "Kcur-0" || name == "Vcur-0";
    const std::size_t width = static_cast<std::size_t>(tensor->ne[0]);
    const bool has_head_axis = qkv && tensor->ne[2] == prompt_tokens;
    const std::size_t heads = has_head_axis ? static_cast<std::size_t>(tensor->ne[1]) : 1;
    const std::size_t positions = static_cast<std::size_t>(tensor->ne[has_head_axis ? 2 : 1]);
    if (positions != 1 && positions != prompt_tokens) {
        throw std::runtime_error("unexpected trace token axis");
    }

    trace_row row{ggml_op_name(tensor->op), prompt_tokens - 1, std::vector<float>(width * heads)};
    const std::size_t start = (positions - 1) * tensor->nb[has_head_axis ? 2 : 1];
    for (std::size_t head = 0; head < heads; ++head) {
        ggml_backend_tensor_get(tensor, row.values.data() + head * width,
                                start + head * tensor->nb[1], width * sizeof(float));
    }
    return row;
}

bool trace_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & trace = *static_cast<trace_capture *>(user_data);
    if (ask) {
        return trace.active && is_trace_name(tensor->name);
    }
    try {
        std::string name = tensor->name;
        if ((name == "Qcur-0" || name == "Kcur-0") && tensor->op != GGML_OP_ROPE) {
            name.insert(4, "_pre");
        }
        trace.rows.insert_or_assign(std::move(name), capture_last_position(tensor, trace.tokens));
        return true;
    } catch (const std::exception & error) {
        trace.error = std::string(tensor->name) + ": " + error.what();
        return false;
    }
}

void write_trace(const std::filesystem::path & directory, const trace_capture & trace) {
    std::filesystem::create_directories(directory);
    std::ofstream manifest(directory / "trace.json");
    manifest << "{\n  \"prompt_tokens\":" << trace.tokens << ",\n  \"rows\":[\n";
    const char * separator = "";
    for (const auto & [name, row] : trace.rows) {
        std::ofstream output(directory / (name + ".bin"), std::ios::binary);
        output.write(reinterpret_cast<const char *>(row.values.data()), row.values.size() * sizeof(float));
        output.close();
        if (!output) {
            throw std::runtime_error("trace row write failed");
        }
        manifest << separator << "    {\"name\":\"" << name << "\",\"op\":\"" << row.op
                 << "\",\"position\":" << row.position << ",\"values\":" << row.values.size() << '}';
        separator = ",\n";
    }
    manifest << "\n  ]\n}\n";
    manifest.close();
    if (!manifest || trace.rows.empty()) {
        throw std::runtime_error("trace capture was empty or could not be written");
    }
}

void capture(const char * model_path, const char * ids_path, const char * output_path,
             int steps, const char * forced_path, bool kv_f32, bool no_flash, const char * trace_path) {
    auto input_ids = read_ids(ids_path);
    const auto forced_ids = forced_path == nullptr ? std::vector<llama_token>{} : read_ids(forced_path);
    if (steps < 1 || steps > context_size || input_ids.empty() ||
        input_ids.size() + static_cast<std::size_t>(steps) - 1 > context_size) {
        throw std::runtime_error("prompt and capture steps must fit the 4096-token context");
    }
    if (forced_ids.size() > static_cast<std::size_t>(steps)) {
        throw std::runtime_error("more forced IDs than capture steps");
    }

    if (trace_path != nullptr && (input_ids.size() > micro_batch_size || steps != 1)) {
        throw std::runtime_error("trace requires a single prefill micro-batch and one capture step");
    }

    trace_capture trace;
    trace.tokens = input_ids.size();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("llama model initialization failed");
    }
    const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (vocab_size <= 0) {
        throw std::runtime_error("model has no vocabulary");
    }
    ensure_valid_ids(input_ids, vocab_size);
    ensure_valid_ids(forced_ids, vocab_size);

    auto params = llama_context_default_params();
    params.n_ctx = context_size;
    params.n_batch = batch_size;
    params.n_ubatch = micro_batch_size;
    params.n_threads = thread_count;
    params.n_threads_batch = thread_count;
    params.offload_kqv = false;
    params.op_offload = false;
    if (trace_path != nullptr) {
        params.cb_eval = trace_callback;
        params.cb_eval_user_data = &trace;
    }
    if (no_flash) {
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    if (kv_f32) {
        params.type_k = GGML_TYPE_F32;
        params.type_v = GGML_TYPE_F32;
    }
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) {
        throw std::runtime_error("llama context initialization failed");
    }

    std::ofstream output(output_path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("could not open logits output file");
    }
    trace.active = trace_path != nullptr;
    for (std::size_t offset = 0; offset < input_ids.size(); offset += batch_size) {
        const auto count = std::min<std::size_t>(batch_size, input_ids.size() - offset);
        eval(ctx.get(), input_ids.data() + offset, static_cast<int>(count));
    }

    trace.active = false;
    if (!trace.error.empty()) {
        throw std::runtime_error(trace.error);
    }
    if (trace_path != nullptr) {
        write_trace(trace_path, trace);
    }

    std::vector<llama_token> argmax_ids;
    std::vector<llama_token> selected_ids;
    for (int step = 0; step < steps; ++step) {
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        if (logits == nullptr || !std::all_of(logits, logits + vocab_size, [](float value) {
            return std::isfinite(value);
        })) {
            throw std::runtime_error("missing or non-finite logits");
        }
        output.write(reinterpret_cast<const char *>(logits), sizeof(float) * vocab_size);
        if (!output) {
            throw std::runtime_error("logit row write failed");
        }
        const llama_token best = static_cast<llama_token>(
            std::max_element(logits, logits + vocab_size) - logits);
        llama_token selected = static_cast<std::size_t>(step) < forced_ids.size() ? forced_ids[step] : best;
        argmax_ids.push_back(best);
        selected_ids.push_back(selected);
        if (step + 1 < steps) {
            eval(ctx.get(), &selected, 1);
        }
    }
    output.close();
    if (!output) {
        throw std::runtime_error("closing logits file failed");
    }

    std::cout << "{\"vocab\":" << vocab_size
              << ",\"prompt_tokens\":" << input_ids.size()
              << ",\"steps\":" << steps
              << ",\"kv_type\":\"" << (kv_f32 ? "f32" : "f16")
              << "\",\"flash_attention\":\"" << (no_flash ? "disabled" : "auto")
              << "\",\"selected_ids\":";
    print_ids(selected_ids);
    std::cout << ",\"argmax_ids\":";
    print_ids(argmax_ids);
    std::cout << "}\n";
}
} // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::cerr << "usage: microsoft-oracle MODEL IDS OUTPUT STEPS [FORCED_IDS] [--kv-f32] [--no-flash] [--trace DIRECTORY]\n";
        return 2;
    }
    bool kv_f32 = false;
    bool no_flash = false;
    const char * forced_path = nullptr;
    const char * trace_path = nullptr;
    for (int i = 5; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--kv-f32" && !kv_f32) {
            kv_f32 = true;
        } else if (arg == "--no-flash" && !no_flash) {
            no_flash = true;
        } else if (arg == "--trace" && trace_path == nullptr && i + 1 < argc) {
            trace_path = argv[++i];
        } else if (forced_path == nullptr && !arg.empty() && arg.front() != '-') {
            forced_path = argv[i];
        } else {
            std::cerr << "invalid extra argument\n";
            return 2;
        }
    }
    llama_backend_init();
    int status = 0;
    try {
        capture(argv[1], argv[2], argv[3], parse_integer(argv[4]), forced_path, kv_f32, no_flash, trace_path);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
