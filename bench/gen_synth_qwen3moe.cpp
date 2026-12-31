#include "cabp_format.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

static void add_tensor_f32(
        struct gguf_context * ctx,
        std::vector<std::vector<uint8_t>> & bufs,
        const std::string & name,
        const std::vector<int64_t> & ne,
        const std::vector<float> & data) {
    struct ggml_init_params gp = { ggml_tensor_overhead() * 2, nullptr, true };
    struct ggml_context * tctx = ggml_init(gp);
    struct ggml_tensor * t = ggml_new_tensor(tctx, GGML_TYPE_F32, static_cast<int>(ne.size()), ne.data());
    ggml_set_name(t, name.c_str());
    const size_t nbytes = data.size() * sizeof(float);
    bufs.emplace_back(nbytes);
    std::memcpy(bufs.back().data(), data.data(), nbytes);
    t->data = bufs.back().data();
    gguf_add_tensor(ctx, t);
    ggml_free(tctx);
}

static void init_common_meta(struct gguf_context * ctx, uint32_t n_layer, uint32_t n_expert,
                             uint32_t n_used, uint32_t n_embd, uint32_t n_ff,
                             uint32_t n_vocab, uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim) {
    gguf_set_val_str(ctx, "general.architecture", "qwen3moe");
    gguf_set_val_str(ctx, "general.name", "bispec-synth-qwen3moe");
    gguf_set_val_u32(ctx, "qwen3moe.block_count", n_layer);
    gguf_set_val_u32(ctx, "qwen3moe.context_length", 128);
    gguf_set_val_u32(ctx, "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(ctx, "qwen3moe.feed_forward_length", n_ff);
    gguf_set_val_u32(ctx, "qwen3moe.expert_feed_forward_length", n_ff);
    gguf_set_val_u32(ctx, "qwen3moe.expert_count", n_expert);
    gguf_set_val_u32(ctx, "qwen3moe.expert_used_count", n_used);
    gguf_set_val_u32(ctx, "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(ctx, "qwen3moe.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(ctx, "qwen3moe.attention.key_length", head_dim);
    gguf_set_val_u32(ctx, "qwen3moe.attention.value_length", head_dim);
    gguf_set_val_f32(ctx, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(ctx, "qwen3moe.rope.freq_base", 10000.0f);

    // Minimal GPT2-style tokenizer with n_vocab entries.
    std::vector<std::string> tokens(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<int32_t> tok_types(n_vocab, 1);
    for (uint32_t i = 0; i < n_vocab; ++i) {
        if (i == 0) { tokens[i] = "<|endoftext|>"; tok_types[i] = 3; }
        else if (i == 1) { tokens[i] = "<|bos|>"; tok_types[i] = 3; }
        else { tokens[i] = "t" + std::to_string(i); }
        tok_ptrs[i] = tokens[i].c_str();
    }
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "qwen2");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    const char * merges[1] = {"t2 t3"};
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), n_vocab);
    gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 0);
}

int main(int argc, char ** argv) {
    const std::string out_dir = (argc > 1) ? argv[1] : "/tmp";
    const uint32_t n_layer   = 2;
    const uint32_t n_expert  = 8;
    const uint32_t n_used    = 2;
    const uint32_t n_embd    = 64;
    const uint32_t n_ff      = 64;
    const uint32_t n_vocab   = 64;
    const uint32_t n_head    = 4;
    const uint32_t n_head_kv = 2;
    const uint32_t head_dim  = 16;

    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.05f);
    auto rand_vec = [&](size_t n) {
        std::vector<float> v(n);
        for (auto & x : v) x = dist(rng);
        return v;
    };

    const std::string full_path  = out_dir + "/bispec_synth_full.gguf";
    const std::string trunk_path = out_dir + "/bispec_synth_trunk.gguf";
    const std::string cabp_path  = out_dir + "/bispec_synth_experts.cabp";

    struct gguf_context * gf_full  = gguf_init_empty();
    struct gguf_context * gf_trunk = gguf_init_empty();
    init_common_meta(gf_full,  n_layer, n_expert, n_used, n_embd, n_ff, n_vocab, n_head, n_head_kv, head_dim);
    init_common_meta(gf_trunk, n_layer, n_expert, n_used, n_embd, n_ff, n_vocab, n_head, n_head_kv, head_dim);

    std::vector<std::vector<uint8_t>> full_bufs, trunk_bufs;

    auto add_both = [&](const std::string & name, const std::vector<int64_t> & ne, const std::vector<float> & d) {
        add_tensor_f32(gf_full,  full_bufs,  name, ne, d);
        add_tensor_f32(gf_trunk, trunk_bufs, name, ne, d);
    };

    add_both("token_embd.weight",  {n_embd, n_vocab}, rand_vec(size_t(n_embd) * n_vocab));
    add_both("output_norm.weight", {n_embd},          std::vector<float>(n_embd, 1.0f));
    add_both("output.weight",      {n_embd, n_vocab}, rand_vec(size_t(n_embd) * n_vocab));

    // Prepare CABP v1 file.
    const bispec::CabpHeader hdr = bispec::CabpHeader::make(n_layer, n_expert, n_embd, n_ff);
    const bispec::CabpExpertLayout l = bispec::CabpExpertLayout::compute(n_embd, n_ff);
    int cfd = ::open(cabp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (cfd < 0) { std::perror("open cabp"); return 1; }
    std::vector<uint8_t> hbuf(bispec::CABP_ALIGN, 0);
    std::memcpy(hbuf.data(), &hdr, sizeof(hdr));
    if (::write(cfd, hbuf.data(), bispec::CABP_ALIGN) != (ssize_t) bispec::CABP_ALIGN) return 1;
    const size_t meta_bytes = static_cast<size_t>(hdr.base_section_offset - hdr.meta_offset);
    std::vector<uint8_t> mbuf(meta_bytes, 0);
    std::vector<int32_t> l2d(n_layer * n_expert);
    for (uint32_t il = 0; il < n_layer; ++il)
        for (uint32_t e = 0; e < n_expert; ++e)
            l2d[il * n_expert + e] = static_cast<int32_t>(e);
    std::memcpy(mbuf.data(), l2d.data(), l2d.size() * sizeof(int32_t));
    std::vector<float> err_prof(n_layer * n_expert * 4u, 0.0f);
    if (::ftruncate(cfd, static_cast<off_t>(hdr.total_file_bytes)) != 0) return 1;

    std::vector<uint8_t> base_seg(l.base_bytes), p3_seg(l.plane_bytes), p4_seg(l.plane_bytes);

    for (uint32_t il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_both(p + "attn_norm.weight",   {n_embd}, std::vector<float>(n_embd, 1.0f));
        add_both(p + "attn_q.weight",      {n_embd, n_head * head_dim}, rand_vec(size_t(n_embd) * n_head * head_dim));
        add_both(p + "attn_k.weight",      {n_embd, n_head_kv * head_dim}, rand_vec(size_t(n_embd) * n_head_kv * head_dim));
        add_both(p + "attn_v.weight",      {n_embd, n_head_kv * head_dim}, rand_vec(size_t(n_embd) * n_head_kv * head_dim));
        add_both(p + "attn_output.weight", {n_head * head_dim, n_embd}, rand_vec(size_t(n_head) * head_dim * n_embd));
        add_both(p + "attn_k_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));
        add_both(p + "attn_q_norm.weight", {head_dim}, std::vector<float>(head_dim, 1.0f));
        add_both(p + "ffn_norm.weight",    {n_embd}, std::vector<float>(n_embd, 1.0f));
        add_both(p + "ffn_gate_inp.weight",{n_embd, n_expert}, rand_vec(size_t(n_embd) * n_expert));

        auto gate_all = rand_vec(size_t(n_expert) * n_ff * n_embd);
        auto up_all   = rand_vec(size_t(n_expert) * n_ff * n_embd);
        auto down_all = rand_vec(size_t(n_expert) * n_embd * n_ff);

        add_tensor_f32(gf_full, full_bufs, p + "ffn_gate_exps.weight", {n_embd, n_ff, n_expert}, gate_all);
        add_tensor_f32(gf_full, full_bufs, p + "ffn_up_exps.weight",   {n_embd, n_ff, n_expert}, up_all);
        add_tensor_f32(gf_full, full_bufs, p + "ffn_down_exps.weight", {n_ff, n_embd, n_expert}, down_all);

        for (uint32_t e = 0; e < n_expert; ++e) {
            float ep[4]{};
            bispec::cabp_quantize_expert(
                gate_all.data() + size_t(e) * n_ff * n_embd,
                up_all.data()   + size_t(e) * n_ff * n_embd,
                down_all.data() + size_t(e) * n_embd * n_ff,
                n_embd, n_ff, base_seg.data(), p3_seg.data(), p4_seg.data(), ep);
            std::memcpy(err_prof.data() + (size_t(il) * n_expert + e) * 4u, ep, 4 * sizeof(float));
            if (::pwrite(cfd, base_seg.data(), l.base_bytes, static_cast<off_t>(hdr.base_file_offset(il, e))) != (ssize_t) l.base_bytes) return 1;
            if (::pwrite(cfd, p3_seg.data(),   l.plane_bytes, static_cast<off_t>(hdr.p3_file_offset(il, e))) != (ssize_t) l.plane_bytes) return 1;
            if (::pwrite(cfd, p4_seg.data(),   l.plane_bytes, static_cast<off_t>(hdr.p4_file_offset(il, e))) != (ssize_t) l.plane_bytes) return 1;
        }
    }

    std::memcpy(mbuf.data() + (hdr.error_profile_offset - hdr.meta_offset), err_prof.data(), err_prof.size() * sizeof(float));
    if (::pwrite(cfd, mbuf.data(), meta_bytes, static_cast<off_t>(hdr.meta_offset)) != (ssize_t) meta_bytes) return 1;
    ::close(cfd);

    gguf_write_to_file(gf_full,  full_path.c_str(),  false);
    gguf_write_to_file(gf_trunk, trunk_path.c_str(), false);
    gguf_free(gf_full);
    gguf_free(gf_trunk);

    std::printf("Wrote:\n  %s\n  %s\n  %s\n", full_path.c_str(), trunk_path.c_str(), cabp_path.c_str());
    return 0;
}
