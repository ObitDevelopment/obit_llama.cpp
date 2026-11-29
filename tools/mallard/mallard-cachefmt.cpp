// llama-mallard-cachefmt: run the Obit Mallard cache quantisers on given rows, on one ggml backend, and write what they
// produce, for tools/mallard/test_cachefmt.py to compare with release/mallard/modeling_mallard.py's packers.
//
//   llama-mallard-cachefmt -i x.f32 -n row_len [-dev cpu|gpu] [-oq q4.bin] [-oqd q4_deq.f32] [-of fp8.f32] [-ob bf16.f32]
//
// x.f32: raw float32 [rows, row_len]. Outputs (any subset):
//   -oq   the q4_1 cache bytes as llama.cpp writes them (ggml_set_rows into a q4_1 tensor: the KV-cache write path),
//         rows * row_len / 32 blocks of 20 bytes                         (FORMAT.md 5.1; row_len % 32 == 0)
//   -oqd  those blocks read back as the graph reads them (ggml_cast q4_1 -> f32)
//   -of   the fp8emu values (mallard_fp8emu, one FP8 E4M3 + fp16 scale record per row: FORMAT.md 5.2), float32
//   -ob   the rows rounded to bf16 (mallard_bf16), float32
// Every graph node must run on the chosen device (no CPU fallback): exit 2 names an unsupported op.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "../../src/models/mallard-fmt.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<float> read_f32(const std::string & path) {
    std::vector<float> out;
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path.c_str());
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    out.resize(n / sizeof(float));
    if (fread(out.data(), sizeof(float), out.size(), f) != out.size()) {
        fprintf(stderr, "short read %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
    return out;
}

static void write_bytes(const std::string & path, const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f || fwrite(data, 1, n, f) != n) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        exit(1);
    }
    fclose(f);
}

int main(int argc, char ** argv) {
    std::string in, oq, oqd, of, ob, dev_name = "cpu";
    int64_t n = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if      (a == "-i")   in = next();
        else if (a == "-n")   n = atoll(next().c_str());
        else if (a == "-dev") dev_name = next();
        else if (a == "-oq")  oq = next();
        else if (a == "-oqd") oqd = next();
        else if (a == "-of")  of = next();
        else if (a == "-ob")  ob = next();
        else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 1;
        }
    }
    if (in.empty() || n <= 0) {
        fprintf(stderr, "usage: %s -i x.f32 -n row_len [-dev cpu|gpu] [-oq q4.bin] [-oqd q4_deq.f32] [-of fp8.f32] [-ob bf16.f32]\n", argv[0]);
        return 1;
    }
    const bool want_q4 = !oq.empty() || !oqd.empty();
    if (want_q4 && n % 32 != 0) {
        fprintf(stderr, "q4_1 needs row_len %% 32 == 0 (got %lld)\n", (long long) n);
        return 1;
    }

    const std::vector<float> x = read_f32(in);
    if (x.size() % n != 0) {
        fprintf(stderr, "%zu values is not a multiple of row_len %lld\n", x.size(), (long long) n);
        return 1;
    }
    const int64_t rows = x.size() / n;

    ggml_backend_dev_t dev = ggml_backend_dev_by_type(dev_name == "gpu" ? GGML_BACKEND_DEVICE_TYPE_GPU : GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!dev) {
        fprintf(stderr, "no %s device\n", dev_name.c_str());
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    fprintf(stderr, "device %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    ggml_init_params ip = { /*mem_size*/ 256 * ggml_tensor_overhead() + ggml_graph_overhead(), /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    ggml_set_input(tx);
    ggml_tensor * tq = nullptr, * tidx = nullptr, * r_q4 = nullptr, * r_deq = nullptr, * r_fp8 = nullptr, * r_bf = nullptr;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    if (want_q4) {
        tq   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_1, n, rows);
        tidx = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows);
        ggml_set_input(tq);
        ggml_set_input(tidx);
        r_q4 = ggml_set_rows(ctx, tq, tx, tidx);
        ggml_set_output(r_q4);
        ggml_build_forward_expand(gf, r_q4);
        if (!oqd.empty()) {
            r_deq = ggml_cast(ctx, r_q4, GGML_TYPE_F32);
            ggml_set_output(r_deq);
            ggml_build_forward_expand(gf, r_deq);
        }
    }
    if (!of.empty()) {
        r_fp8 = mallard_fp8emu(ctx, tx);
        ggml_set_output(r_fp8);
        ggml_build_forward_expand(gf, r_fp8);
    }
    if (!ob.empty()) {
        r_bf = mallard_bf16(ctx, tx);
        ggml_set_output(r_bf);
        ggml_build_forward_expand(gf, r_bf);
    }

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (!ggml_backend_supports_op(backend, t)) {
            fprintf(stderr, "op %s (%s, %s) is not supported on %s\n", ggml_op_desc(t), t->name, ggml_type_name(t->type),
                    ggml_backend_dev_name(dev));
            return 2;
        }
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "graph allocation failed\n");
        return 1;
    }
    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    if (want_q4) {
        std::vector<int64_t> idx(rows);
        for (int64_t r = 0; r < rows; ++r) {
            idx[r] = r;
        }
        ggml_backend_tensor_set(tidx, idx.data(), 0, ggml_nbytes(tidx));
        std::vector<uint8_t> zero(ggml_nbytes(tq), 0);
        ggml_backend_tensor_set(tq, zero.data(), 0, zero.size());
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        return 1;
    }

    auto dump = [&](ggml_tensor * t, const std::string & path) {
        std::vector<uint8_t> buf(ggml_nbytes(t));
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size());
        write_bytes(path, buf.data(), buf.size());
    };
    if (!oq.empty())  dump(tq, oq);
    if (r_deq)        dump(r_deq, oqd);
    if (r_fp8)        dump(r_fp8, of);
    if (r_bf)         dump(r_bf, ob);
    fprintf(stderr, "rows %lld x %lld on %s: %d nodes\n", (long long) rows, (long long) n, ggml_backend_dev_name(dev),
            ggml_graph_n_nodes(gf));

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
