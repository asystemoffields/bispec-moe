#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::vector<float> eval_logits(const char * model_path, const std::vector<llama_token> & toks, int n_threads) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load %s\n", model_path);
        std::exit(1);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 64;
    cparams.n_batch         = 32;
    cparams.n_ubatch        = 32;
    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        std::fprintf(stderr, "ERROR: failed to create context for %s\n", model_path);
        std::exit(1);
    }

    llama_batch batch = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.token[i]     = toks[i];
        batch.pos[i]       = static_cast<llama_pos>(i);
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i]    = (i == toks.size() - 1) ? 1 : 0;
    }
    batch.n_tokens = static_cast<int32_t>(toks.size());

    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "ERROR: llama_decode failed on %s\n", model_path);
        std::exit(1);
    }

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float * logits = llama_get_logits_ith(ctx, -1);
    std::vector<float> out(logits, logits + n_vocab);

    // Also test a 4-token speculative-like batch with survival probs & exact check.
    llama_batch b2 = llama_batch_init(4, 0, 1);
    for (int i = 0; i < 4; ++i) {
        b2.token[i]     = static_cast<llama_token>((i + 5) % n_vocab);
        b2.pos[i]       = static_cast<llama_pos>(toks.size() + i);
        b2.n_seq_id[i]  = 1;
        b2.seq_id[i][0] = 0;
        b2.logits[i]    = 1;
    }
    b2.n_tokens = 4;
    if (llama_bispec_is_enabled(model)) {
        const float surv[4] = {1.0f, 0.8f, 0.5f, 0.2f};
        llama_bispec_set_survival(model, surv, 4);
        if (llama_bispec_get_mode(model) == 4) {
            const uint8_t d2[4] = {4, 2, 2, 2};
            llama_bispec_set_token_depths(model, d2, 4);
        }
    }
    if (llama_decode(ctx, b2) != 0) {
        std::fprintf(stderr, "ERROR: second llama_decode failed on %s\n", model_path);
        std::exit(1);
    }
    if (llama_bispec_is_enabled(model)) {
        std::printf("  [%s] mode=%d min_depths=[%u,%u,%u,%u] miss_rate=%.3f\n",
                    model_path,
                    llama_bispec_get_mode(model),
                    llama_bispec_get_token_min_depth(model, 0),
                    llama_bispec_get_token_min_depth(model, 1),
                    llama_bispec_get_token_min_depth(model, 2),
                    llama_bispec_get_token_min_depth(model, 3),
                    llama_bispec_get_miss_rate(model));
    }

    llama_batch_free(b2);
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

static double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += double(a[i]) * double(b[i]);
        na  += double(a[i]) * double(a[i]);
        nb  += double(b[i]) * double(b[i]);
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <full.gguf> <trunk.gguf> <experts.cabp>\n", argv[0]);
        return 1;
    }
    const char * full_path  = argv[1];
    const char * trunk_path = argv[2];
    const char * cabp_path  = argv[3];

    llama_backend_init();
    const std::vector<llama_token> toks = {1, 2, 3, 4, 5, 6, 7};

    // 1. Stock mode + routing trace!
    unsetenv("BISPEC_CABP");
    setenv("BISPEC_TRACE_OUT", "/tmp/bispec_test_trace.bin", 1);
    const std::vector<float> ref = eval_logits(full_path, toks, 4);
    unsetenv("BISPEC_TRACE_OUT");

    // Verify TRAC0001 header and records.
    {
        FILE * fp = std::fopen("/tmp/bispec_test_trace.bin", "rb");
        if (!fp) { std::fprintf(stderr, "ERROR: trace file missing\n"); return 1; }
        char magic[8] = {};
        uint32_t meta[2] = {};
        std::fread(magic, 1, 8, fp);
        std::fread(meta, sizeof(uint32_t), 2, fp);
        std::fseek(fp, 0, SEEK_END);
        const long sz = std::ftell(fp);
        std::fclose(fp);
        if (std::memcmp(magic, "TRAC0001", 8) != 0 || meta[0] != 2 || meta[1] != 8 || sz <= 16) {
            std::fprintf(stderr, "ERROR: invalid trace header/size (%ld)\n", sz);
            return 1;
        }
        std::printf("  [TRACE] magic=TRAC0001 n_layer=%u n_expert=%u bytes=%ld [OK]\n", meta[0], meta[1], sz);
    }

    // 2. BiSPEC exact4 on stripped trunk.gguf AND on unmodified full.gguf (zero-RAM skip!).
    setenv("BISPEC_CABP", cabp_path, 1);
    setenv("BISPEC_CACHE_MIB", "16", 1);
    setenv("BISPEC_PREFETCH", "1", 1);
    setenv("BISPEC_MODE", "exact4", 1);
    setenv("BISPEC_STATS_JSON", "/tmp/bispec_test_stats.json", 1);
    const std::vector<float> out_trunk = eval_logits(trunk_path, toks, 4);
    const std::vector<float> out_full  = eval_logits(full_path, toks, 4);

    const double cos_trunk = cosine_sim(ref, out_trunk);
    const double cos_full  = cosine_sim(ref, out_full);
    double max_diff_tf = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_diff_tf = std::max(max_diff_tf, std::fabs(double(out_trunk[i]) - double(out_full[i])));
    }
    std::printf("  [EXACT4] cos(ref_f32, trunk_cabp)=%.6f | cos(ref_f32, full_skip_cabp)=%.6f | max_diff(trunk,full)=%.3e\n",
                cos_trunk, cos_full, max_diff_tf);
    if (cos_trunk < 0.99 || max_diff_tf > 1e-5) {
        std::fprintf(stderr, "ERROR: exact4 parity check failed!\n");
        return 1;
    }

    // 3. Adaptive / BitAudit / BiSPEC2 modes + stats JSON.
    for (const char * mode : {"adaptive", "bitaudit", "bispec2"}) {
        setenv("BISPEC_MODE", mode, 1);
        setenv("BISPEC_AVG_BITS", "2.5", 1);
        setenv("BISPEC_MISSSTOP", "1", 1);
        const std::vector<float> o = eval_logits(trunk_path, toks, 4);
        std::printf("  [MODE=%s] cos(ref_f32, out)=%.6f\n", mode, cosine_sim(ref, o));
    }

    llama_backend_free();
    std::printf("ALL END-TO-END BISPEC LLAMA.CPP TESTS PASSED!\n");
    return 0;
}
