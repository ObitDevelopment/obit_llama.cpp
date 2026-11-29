// llama-mallard-logits: run a token sequence through a model in fixed-size chunks and write every position's logits.
//
//   llama-mallard-logits -m model.gguf -i tokens.i32 -o logits.f32 [-c chunk] [-ctk type] [-ctv type] [-t threads] [-ngl n]
//
// tokens.i32 is raw int32 token ids; logits.f32 is raw float32 [n_tokens, n_vocab]. -c 1 is token-by-token decode,
// -c n_tokens a one-shot prefill. Used by tools/mallard/parity_tiny.py; works for any model.

#include "llama.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static ggml_type parse_type(const char * s) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * name = ggml_type_name((ggml_type) t);
        if (name && strcmp(name, s) == 0) {
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "unknown type %s\n", s);
    exit(1);
}

int main(int argc, char ** argv) {
    std::string model_path, in_path, out_path;
    int chunk = 0;
    int threads = 4;
    int n_gpu_layers = 0;
    ggml_type type_k = GGML_TYPE_F16;
    ggml_type type_v = GGML_TYPE_F16;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(1); }
            return argv[++i];
        };
        if      (a == "-m")   { model_path = next(); }
        else if (a == "-i")   { in_path    = next(); }
        else if (a == "-o")   { out_path   = next(); }
        else if (a == "-c")   { chunk      = atoi(next()); }
        else if (a == "-t")   { threads    = atoi(next()); }
        else if (a == "-ngl") { n_gpu_layers = atoi(next()); }
        else if (a == "-ctk") { type_k     = parse_type(next()); }
        else if (a == "-ctv") { type_v     = parse_type(next()); }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (model_path.empty() || in_path.empty() || out_path.empty()) {
        fprintf(stderr, "usage: %s -m model.gguf -i tokens.i32 -o logits.f32 [-c chunk] [-ctk t] [-ctv t] [-t n] [-ngl n]\n", argv[0]);
        return 1;
    }

    std::vector<llama_token> tokens;
    {
        FILE * f = fopen(in_path.c_str(), "rb");
        if (!f) { fprintf(stderr, "cannot open %s\n", in_path.c_str()); return 1; }
        int32_t v;
        while (fread(&v, sizeof(v), 1, f) == 1) { tokens.push_back(v); }
        fclose(f);
    }
    const int n_tokens = (int) tokens.size();
    if (n_tokens == 0) { fprintf(stderr, "no tokens\n"); return 1; }
    if (chunk <= 0 || chunk > n_tokens) { chunk = n_tokens; }

    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "failed to load %s\n", model_path.c_str()); return 1; }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_tokens;
    cparams.n_batch         = chunk;
    cparams.n_ubatch        = chunk;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = threads;
    cparams.n_threads_batch = threads;
    cparams.type_k          = type_k;
    cparams.type_v          = type_v;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf         = true;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "failed to create the context\n"); return 1; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    FILE * fo = fopen(out_path.c_str(), "wb");
    if (!fo) { fprintf(stderr, "cannot open %s\n", out_path.c_str()); return 1; }

    llama_batch batch = llama_batch_init(chunk, 0, 1);
    for (int lo = 0; lo < n_tokens; lo += chunk) {
        const int hi = std::min(n_tokens, lo + chunk);
        batch.n_tokens = hi - lo;
        for (int j = 0; j < batch.n_tokens; ++j) {
            batch.token[j]     = tokens[lo + j];
            batch.pos[j]       = lo + j;
            batch.n_seq_id[j]  = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j]    = 1;
        }
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "llama_decode failed at %d\n", lo);
            return 1;
        }
        for (int j = 0; j < batch.n_tokens; ++j) {
            fwrite(llama_get_logits_ith(ctx, j), sizeof(float), n_vocab, fo);
        }
    }
    fclose(fo);

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    fprintf(stderr, "wrote %d x %d logits to %s\n", n_tokens, n_vocab, out_path.c_str());
    return 0;
}
