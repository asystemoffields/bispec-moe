// BiSPEC-MoE GGUF-to-CABP streaming converter.
//
// Splits a MoE GGUF file into:
//   1. trunk.gguf   : verbatim KV metadata + all non-routed-expert tensors
//   2. experts.cabp : 4 KiB-aligned progressive bitplane archive (Section A Base,
//                     Section B Suffix P3/P4) ordered by optional clique map.
//
// Strictly low-RAM streaming: never mmap-loads the source GGUF. Uses
// gguf_init_from_file(..., {no_alloc=true}) for metadata (~2 MiB RAM) and
// bounded pread() batches with POSIX_FADV_DONTNEED.

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "bispec_engine.h"
#include "cabp_format.h"
#include "ggml.h"
#include "gguf.h"

#include <omp.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#ifndef FALLOC_FL_KEEP_SIZE
#define FALLOC_FL_KEEP_SIZE 0x01
#endif
#ifndef FALLOC_FL_PUNCH_HOLE
#define FALLOC_FL_PUNCH_HOLE 0x02
#endif

namespace {

using SteadyClock = std::chrono::steady_clock;

constexpr char     CLIQ_MAGIC[8]         = {'C', 'L', 'I', 'Q', '0', '0', '0', '1'};
constexpr uint64_t MAX_RAW_BATCH_BYTES   = 800ull * 1024ull * 1024ull; // ~800 MiB ceiling per layer/batch
constexpr uint64_t TRUNK_COPY_CHUNK      = 64ull * 1024ull * 1024ull;  // 64 MiB streaming copy buffer
constexpr uint64_t PAGE_ALIGN            = 4096ull;

static inline uint64_t align_up_u64(uint64_t n, uint64_t align) {
    return (n + align - 1u) & ~(align - 1u);
}

static inline uint64_t align_down_u64(uint64_t n, uint64_t align) {
    return n & ~(align - 1u);
}

static inline double elapsed_s(SteadyClock::time_point t0, SteadyClock::time_point t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

static bool pread_all(int fd, void* buf, size_t nbytes, uint64_t offset, std::string& err) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            err = std::string("pread failed at offset ") + std::to_string(offset + done) +
                  ": " + std::strerror(errno);
            return false;
        }
        if (r == 0) {
            err = "pread hit unexpected EOF at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<size_t>(r);
    }
    return true;
}

static bool pwrite_all(int fd, const void* buf, size_t nbytes, uint64_t offset, std::string& err) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < nbytes) {
        const ssize_t w = ::pwrite(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            err = std::string("pwrite failed at offset ") + std::to_string(offset + done) +
                  ": " + std::strerror(errno);
            return false;
        }
        done += static_cast<size_t>(w);
    }
    return true;
}

static void fadvise_dontneed_inward(int fd, uint64_t start, uint64_t length) {
    if (length == 0) return;
    const uint64_t a_start = align_up_u64(start, PAGE_ALIGN);
    const uint64_t a_end   = align_down_u64(start + length, PAGE_ALIGN);
    if (a_end > a_start) {
        ::posix_fadvise(fd, static_cast<off_t>(a_start), static_cast<off_t>(a_end - a_start), POSIX_FADV_DONTNEED);
    }
}

static bool punch_hole_interior(int fd, uint64_t start, uint64_t length, uint64_t& punched_bytes, std::string& err) {
    punched_bytes = 0;
    if (length == 0) return true;
    const uint64_t p_start = align_up_u64(start, PAGE_ALIGN);
    const uint64_t p_end   = align_down_u64(start + length, PAGE_ALIGN);
    if (p_end <= p_start) return true;
    if (::fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                    static_cast<off_t>(p_start), static_cast<off_t>(p_end - p_start)) != 0) {
        err = std::string("fallocate(PUNCH_HOLE) failed at [") + std::to_string(p_start) +
              ", " + std::to_string(p_end) + "): " + std::strerror(errno);
        return false;
    }
    punched_bytes = p_end - p_start;
    return true;
}

// Raw GGUF metadata scanner (reads only header + KV + tensor info region, never tensor data).
struct RawTensorInfo {
    int64_t       src_tid = -1;
    std::string   name;
    uint32_t      n_dims = 0;
    int64_t       ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    enum ggml_type type = GGML_TYPE_F32;
    uint64_t      src_rel_offset = 0;
    uint64_t      src_file_offset = 0;
    uint64_t      nbytes = 0;
    uint64_t      dst_rel_offset = 0;
};

struct RawGgufHeader {
    uint32_t                   version = 0;
    int64_t                    n_tensors = 0;
    int64_t                    n_kv = 0;
    uint64_t                   alignment = GGUF_DEFAULT_ALIGNMENT;
    uint64_t                   data_offset = 0;
    std::vector<uint8_t>       raw_kv_bytes; // exact bytes [24, kv_end)
    std::vector<RawTensorInfo> tensors;
};

struct BufReader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool read_bytes(void* out, size_t n) {
        if (n > size || pos > size - n) return false;
        if (n > 0) std::memcpy(out, data + pos, n);
        pos += n;
        return true;
    }
    template <typename T>
    bool read(T& out) {
        return read_bytes(&out, sizeof(T));
    }
    bool skip(size_t n) {
        if (n > size || pos > size - n) return false;
        pos += n;
        return true;
    }
    bool read_str(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (len > size || pos > size - static_cast<size_t>(len)) return false;
        out.assign(reinterpret_cast<const char*>(data + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }
    bool skip_str() {
        uint64_t len = 0;
        if (!read(len)) return false;
        return skip(static_cast<size_t>(len));
    }
};

static size_t gguf_scalar_size(uint32_t t) {
    switch (static_cast<enum gguf_type>(t)) {
        case GGUF_TYPE_UINT8:
        case GGUF_TYPE_INT8:
        case GGUF_TYPE_BOOL:    return 1;
        case GGUF_TYPE_UINT16:
        case GGUF_TYPE_INT16:   return 2;
        case GGUF_TYPE_UINT32:
        case GGUF_TYPE_INT32:
        case GGUF_TYPE_FLOAT32: return 4;
        case GGUF_TYPE_UINT64:
        case GGUF_TYPE_INT64:
        case GGUF_TYPE_FLOAT64: return 8;
        default:                return 0;
    }
}

static bool scan_raw_gguf_header(
    int src_fd,
    const struct gguf_context* src_ctx,
    RawGgufHeader& out,
    std::string& err
) {
    const uint64_t data_offset = static_cast<uint64_t>(gguf_get_data_offset(src_ctx));
    const uint64_t alignment   = static_cast<uint64_t>(gguf_get_alignment(src_ctx));
    const uint32_t version     = gguf_get_version(src_ctx);
    const int64_t  n_tensors   = gguf_get_n_tensors(src_ctx);
    const int64_t  n_kv        = gguf_get_n_kv(src_ctx);

    if (version != 2 && version != 3) {
        err = "Unsupported GGUF version: " + std::to_string(version) + " (expected 2 or 3)";
        return false;
    }
    if (alignment == 0 || (alignment & (alignment - 1u)) != 0) {
        err = "Invalid GGUF alignment: " + std::to_string(alignment);
        return false;
    }

    std::vector<uint8_t> meta_buf(static_cast<size_t>(data_offset));
    if (!pread_all(src_fd, meta_buf.data(), meta_buf.size(), 0, err)) {
        return false;
    }

    BufReader r{meta_buf.data(), meta_buf.size(), 0};
    char magic[4] = {};
    uint32_t f_ver = 0;
    int64_t f_nt = 0, f_nkv = 0;
    if (!r.read_bytes(magic, 4) || std::memcmp(magic, GGUF_MAGIC, 4) != 0 ||
        !r.read(f_ver) || !r.read(f_nt) || !r.read(f_nkv)) {
        err = "Failed to parse raw GGUF header preamble";
        return false;
    }
    if (f_ver != version || f_nt != n_tensors || f_nkv != n_kv) {
        err = "Raw GGUF header mismatch against gguf_init_from_file";
        return false;
    }

    const size_t kv_start = r.pos; // 24
    for (int64_t i = 0; i < n_kv; ++i) {
        if (!r.skip_str()) {
            err = "Failed to skip KV key " + std::to_string(i);
            return false;
        }
        uint32_t kv_type = 0;
        if (!r.read(kv_type)) {
            err = "Failed to read KV type for key " + std::to_string(i);
            return false;
        }
        if (kv_type == GGUF_TYPE_STRING) {
            if (!r.skip_str()) {
                err = "Failed to skip string KV value " + std::to_string(i);
                return false;
            }
        } else if (kv_type == GGUF_TYPE_ARRAY) {
            uint32_t arr_type = 0;
            uint64_t arr_n = 0;
            if (!r.read(arr_type) || !r.read(arr_n)) {
                err = "Failed to read array header for KV " + std::to_string(i);
                return false;
            }
            if (arr_type == GGUF_TYPE_STRING) {
                for (uint64_t j = 0; j < arr_n; ++j) {
                    if (!r.skip_str()) {
                        err = "Failed to skip string array element in KV " + std::to_string(i);
                        return false;
                    }
                }
            } else {
                const size_t elem_sz = gguf_scalar_size(arr_type);
                if (elem_sz == 0) {
                    err = "Unsupported GGUF array element type " + std::to_string(arr_type);
                    return false;
                }
                if (arr_n > (std::numeric_limits<size_t>::max() / elem_sz) || !r.skip(static_cast<size_t>(arr_n) * elem_sz)) {
                    err = "Failed to skip array data in KV " + std::to_string(i);
                    return false;
                }
            }
        } else {
            const size_t sz = gguf_scalar_size(kv_type);
            if (sz == 0 || !r.skip(sz)) {
                err = "Failed to skip scalar KV " + std::to_string(i);
                return false;
            }
        }
    }
    const size_t kv_end = r.pos;

    out.version = version;
    out.n_tensors = n_tensors;
    out.n_kv = n_kv;
    out.alignment = alignment;
    out.data_offset = data_offset;
    out.raw_kv_bytes.assign(meta_buf.begin() + static_cast<ptrdiff_t>(kv_start),
                            meta_buf.begin() + static_cast<ptrdiff_t>(kv_end));
    out.tensors.resize(static_cast<size_t>(n_tensors));

    for (int64_t tid = 0; tid < n_tensors; ++tid) {
        RawTensorInfo ti;
        ti.src_tid = tid;
        if (!r.read_str(ti.name) || !r.read(ti.n_dims)) {
            err = "Failed to parse raw tensor info " + std::to_string(tid);
            return false;
        }
        if (ti.n_dims > GGML_MAX_DIMS) {
            err = "Invalid n_dims in tensor " + ti.name;
            return false;
        }
        for (uint32_t d = 0; d < ti.n_dims; ++d) {
            if (!r.read(ti.ne[d])) {
                err = "Failed to read tensor ne[] for " + ti.name;
                return false;
            }
        }
        int32_t raw_type = 0;
        if (!r.read(raw_type) || !r.read(ti.src_rel_offset)) {
            err = "Failed to read tensor type/offset for " + ti.name;
            return false;
        }
        ti.type = static_cast<enum ggml_type>(raw_type);
        ti.src_file_offset = data_offset + ti.src_rel_offset;
        ti.nbytes = static_cast<uint64_t>(gguf_get_tensor_size(src_ctx, tid));

        const char* g_name = gguf_get_tensor_name(src_ctx, tid);
        const uint64_t g_off = static_cast<uint64_t>(gguf_get_tensor_offset(src_ctx, tid));
        const enum ggml_type g_type = gguf_get_tensor_type(src_ctx, tid);
        if (ti.name != g_name || ti.src_rel_offset != g_off || ti.type != g_type) {
            err = "Raw tensor info mismatch for tensor " + ti.name;
            return false;
        }
        out.tensors[static_cast<size_t>(tid)] = std::move(ti);
    }

    const size_t ti_end = r.pos;
    if (n_tensors > 0) {
        const uint64_t expected_data_off = align_up_u64(ti_end, alignment);
        if (expected_data_off != data_offset) {
            err = "Unexpected GGUF padding before tensor data: computed " +
                  std::to_string(expected_data_off) + " vs gguf_get_data_offset " +
                  std::to_string(data_offset);
            return false;
        }
    } else if (ti_end != data_offset) {
        err = "Unexpected GGUF metadata size with 0 tensors";
        return false;
    }

    return true;
}

enum class ExpertRole {
    None = 0,
    Gate,
    Up,
    Down,
    GateUp,
};

static bool parse_routed_expert_name(const std::string& name, uint32_t& out_il, ExpertRole& out_role) {
    out_role = ExpertRole::None;
    constexpr const char* kPrefix = "blk.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    size_t pos = 4;
    const size_t dot = name.find('.', pos);
    if (dot == std::string::npos || dot == pos) return false;
    uint64_t il = 0;
    for (size_t i = pos; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
        il = il * 10u + static_cast<uint64_t>(name[i] - '0');
        if (il > 1000000u) return false;
    }
    const std::string suffix = name.substr(dot + 1);
    if (suffix == "ffn_gate_exps.weight") {
        out_role = ExpertRole::Gate;
    } else if (suffix == "ffn_up_exps.weight") {
        out_role = ExpertRole::Up;
    } else if (suffix == "ffn_down_exps.weight") {
        out_role = ExpertRole::Down;
    } else if (suffix == "ffn_gate_up_exps.weight") {
        out_role = ExpertRole::GateUp;
    } else {
        return false;
    }
    out_il = static_cast<uint32_t>(il);
    return true;
}

struct LayerExpertTensors {
    const RawTensorInfo* gate    = nullptr;
    const RawTensorInfo* up      = nullptr;
    const RawTensorInfo* gate_up = nullptr;
    const RawTensorInfo* down    = nullptr;

    bool is_fused() const { return gate_up != nullptr; }
};

static bool validate_dequant_type(const RawTensorInfo& t, uint64_t& out_row_bytes, uint64_t& out_expert_bytes, std::string& err) {
    const struct ggml_type_traits* traits = ggml_get_type_traits(t.type);
    if (!traits || traits->blck_size <= 0 || traits->type_size == 0) {
        err = "Unsupported ggml type id " + std::to_string(static_cast<int>(t.type)) + " for tensor " + t.name;
        return false;
    }
    if (t.type != GGML_TYPE_F32 && traits->to_float == nullptr) {
        err = std::string("ggml type ") + (traits->type_name ? traits->type_name : "?") +
              " has no to_float dequantizer for tensor " + t.name;
        return false;
    }
    if (t.ne[0] <= 0 || t.ne[1] <= 0 || t.ne[2] <= 0 || t.ne[3] != 1) {
        err = "Unexpected expert tensor rank/shape for " + t.name;
        return false;
    }
    if ((t.ne[0] % traits->blck_size) != 0) {
        err = "Tensor " + t.name + " ne[0]=" + std::to_string(t.ne[0]) +
              " not divisible by block size " + std::to_string(traits->blck_size);
        return false;
    }
    out_row_bytes = static_cast<uint64_t>(ggml_row_size(t.type, t.ne[0]));
    out_expert_bytes = out_row_bytes * static_cast<uint64_t>(t.ne[1]);
    const uint64_t expected_total = out_expert_bytes * static_cast<uint64_t>(t.ne[2]);
    if (expected_total != t.nbytes) {
        err = "Tensor " + t.name + " size mismatch: expected " + std::to_string(expected_total) +
              " vs gguf " + std::to_string(t.nbytes);
        return false;
    }
    return true;
}

static void dequantize_matrix_rows(
    enum ggml_type type,
    const uint8_t* raw,
    uint64_t row_bytes,
    uint32_t n_rows,
    uint32_t n_cols,
    float* out
) {
    if (type == GGML_TYPE_F32) {
        std::memcpy(out, raw, static_cast<size_t>(n_rows) * static_cast<size_t>(n_cols) * sizeof(float));
        return;
    }
    const struct ggml_type_traits* traits = ggml_get_type_traits(type);
    const ggml_to_float_t fn = traits->to_float;
    for (uint32_t r = 0; r < n_rows; ++r) {
        fn(raw + static_cast<size_t>(r) * static_cast<size_t>(row_bytes),
           out + static_cast<size_t>(r) * static_cast<size_t>(n_cols),
           static_cast<int64_t>(n_cols));
    }
}

static bool write_trunk_gguf(
    int src_fd,
    const RawGgufHeader& hdr,
    const std::vector<RawTensorInfo*>& trunk_tensors,
    const std::string& out_trunk_path,
    uint64_t& out_file_bytes,
    std::string& err
) {
    const uint64_t align = hdr.alignment;
    uint64_t rel_off = 0;
    for (RawTensorInfo* t : trunk_tensors) {
        t->dst_rel_offset = rel_off;
        rel_off += align_up_u64(t->nbytes, align);
    }

    int dst_fd = ::open(out_trunk_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (dst_fd < 0) {
        err = "Failed to open out-trunk (" + out_trunk_path + "): " + std::strerror(errno);
        return false;
    }

    // Build complete metadata header in memory (~a few MiB) and write once.
    std::vector<uint8_t> out_meta;
    out_meta.reserve(24 + hdr.raw_kv_bytes.size() + trunk_tensors.size() * 96 + align);
    auto append = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out_meta.insert(out_meta.end(), b, b + n);
    };
    auto append_u32 = [&](uint32_t v) { append(&v, sizeof(v)); };
    auto append_i64 = [&](int64_t v) { append(&v, sizeof(v)); };
    auto append_u64 = [&](uint64_t v) { append(&v, sizeof(v)); };

    append(GGUF_MAGIC, 4);
    append_u32(hdr.version);
    append_i64(static_cast<int64_t>(trunk_tensors.size()));
    append_i64(hdr.n_kv);
    if (!hdr.raw_kv_bytes.empty()) {
        append(hdr.raw_kv_bytes.data(), hdr.raw_kv_bytes.size());
    }
    for (const RawTensorInfo* t : trunk_tensors) {
        append_u64(static_cast<uint64_t>(t->name.size()));
        append(t->name.data(), t->name.size());
        append_u32(t->n_dims);
        for (uint32_t d = 0; d < t->n_dims; ++d) {
            append_i64(t->ne[d]);
        }
        append_u32(static_cast<uint32_t>(t->type));
        append_u64(t->dst_rel_offset);
    }
    if (!trunk_tensors.empty()) {
        const uint64_t padded = align_up_u64(out_meta.size(), align);
        out_meta.resize(static_cast<size_t>(padded), 0);
    }

    uint64_t dst_pos = 0;
    if (!pwrite_all(dst_fd, out_meta.data(), out_meta.size(), dst_pos, err)) {
        ::close(dst_fd);
        return false;
    }
    dst_pos += out_meta.size();

    const uint64_t data_start = dst_pos;
    std::vector<uint8_t> copy_buf(static_cast<size_t>(TRUNK_COPY_CHUNK));
    std::vector<uint8_t> zero_pad(static_cast<size_t>(std::max<uint64_t>(align, 4096)), 0);

    for (const RawTensorInfo* t : trunk_tensors) {
        if (dst_pos - data_start != t->dst_rel_offset) {
            err = "Internal error: trunk tensor offset mismatch for " + t->name;
            ::close(dst_fd);
            return false;
        }
        uint64_t rem = t->nbytes;
        uint64_t src_off = t->src_file_offset;
        while (rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, TRUNK_COPY_CHUNK));
            if (!pread_all(src_fd, copy_buf.data(), chunk, src_off, err)) {
                ::close(dst_fd);
                return false;
            }
            if (!pwrite_all(dst_fd, copy_buf.data(), chunk, dst_pos, err)) {
                ::close(dst_fd);
                return false;
            }
            if (chunk >= 1024u * 1024u) {
                fadvise_dontneed_inward(src_fd, src_off, chunk);
            }
            src_off += chunk;
            dst_pos += chunk;
            rem -= chunk;
        }
        const uint64_t pad_bytes = align_up_u64(t->nbytes, align) - t->nbytes;
        uint64_t p_rem = pad_bytes;
        while (p_rem > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(p_rem, zero_pad.size()));
            if (!pwrite_all(dst_fd, zero_pad.data(), chunk, dst_pos, err)) {
                ::close(dst_fd);
                return false;
            }
            dst_pos += chunk;
            p_rem -= chunk;
        }
    }

    if (::fsync(dst_fd) != 0) {
        err = std::string("fsync failed on trunk.gguf: ") + std::strerror(errno);
        ::close(dst_fd);
        return false;
    }
    ::close(dst_fd);
    out_file_bytes = dst_pos;

    // Validate written trunk.gguf cleanly via gguf_init_from_file.
    struct gguf_init_params params{ /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context* check_ctx = gguf_init_from_file(out_trunk_path.c_str(), params);
    if (!check_ctx) {
        err = "Validation failed: gguf_init_from_file could not parse written trunk.gguf";
        return false;
    }
    bool ok = true;
    if (gguf_get_n_kv(check_ctx) != hdr.n_kv ||
        gguf_get_n_tensors(check_ctx) != static_cast<int64_t>(trunk_tensors.size()) ||
        gguf_get_alignment(check_ctx) != hdr.alignment) {
        err = "Validation failed: trunk.gguf header counts/alignment mismatch";
        ok = false;
    }
    if (ok) {
        for (size_t i = 0; i < trunk_tensors.size(); ++i) {
            const RawTensorInfo* t = trunk_tensors[i];
            const int64_t tid = static_cast<int64_t>(i);
            const int64_t* ne = gguf_get_tensor_ne(check_ctx, tid);
            if (t->name != gguf_get_tensor_name(check_ctx, tid) ||
                t->type != gguf_get_tensor_type(check_ctx, tid) ||
                t->dst_rel_offset != gguf_get_tensor_offset(check_ctx, tid) ||
                t->nbytes != gguf_get_tensor_size(check_ctx, tid) ||
                t->ne[0] != ne[0] || t->ne[1] != ne[1] || t->ne[2] != ne[2] || t->ne[3] != ne[3]) {
                err = "Validation failed: trunk.gguf tensor mismatch for " + t->name;
                ok = false;
                break;
            }
        }
    }
    gguf_free(check_ctx);
    return ok;
}

static bool load_cliques_or_identity(
    const std::string& path,
    uint32_t n_layer,
    uint32_t n_expert,
    std::vector<int32_t>& out_l2d,
    std::string& err
) {
    const size_t total = static_cast<size_t>(n_layer) * n_expert;
    out_l2d.resize(total);
    if (path.empty()) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                out_l2d[static_cast<size_t>(il) * n_expert + e] = static_cast<int32_t>(e);
            }
        }
        return true;
    }

    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open cliques file (" + path + "): " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        err = std::string("fstat failed on cliques file: ") + std::strerror(errno);
        ::close(fd);
        return false;
    }
    const uint64_t expected_sz = 16ull + static_cast<uint64_t>(total) * sizeof(int32_t);
    if (static_cast<uint64_t>(st.st_size) != expected_sz) {
        err = "cliques.bin size mismatch: got " + std::to_string(st.st_size) +
              ", expected " + std::to_string(expected_sz);
        ::close(fd);
        return false;
    }

    uint8_t hdr16[16] = {};
    if (!pread_all(fd, hdr16, sizeof(hdr16), 0, err)) {
        ::close(fd);
        return false;
    }
    if (std::memcmp(hdr16, CLIQ_MAGIC, 8) != 0) {
        err = "Invalid cliques.bin magic (expected CLIQ0001)";
        ::close(fd);
        return false;
    }
    uint32_t c_nl = 0, c_ne = 0;
    std::memcpy(&c_nl, hdr16 + 8, 4);
    std::memcpy(&c_ne, hdr16 + 12, 4);
    if (c_nl != n_layer || c_ne != n_expert) {
        err = "cliques.bin shape mismatch: got (" + std::to_string(c_nl) + ", " + std::to_string(c_ne) +
              "), expected (" + std::to_string(n_layer) + ", " + std::to_string(n_expert) + ")";
        ::close(fd);
        return false;
    }
    if (!pread_all(fd, out_l2d.data(), total * sizeof(int32_t), 16, err)) {
        ::close(fd);
        return false;
    }
    ::close(fd);

    // Verify bijection per layer.
    std::vector<uint8_t> seen(n_expert, 0);
    for (uint32_t il = 0; il < n_layer; ++il) {
        std::fill(seen.begin(), seen.end(), 0);
        for (uint32_t e = 0; e < n_expert; ++e) {
            const int32_t d = out_l2d[static_cast<size_t>(il) * n_expert + e];
            if (d < 0 || static_cast<uint32_t>(d) >= n_expert) {
                err = "cliques.bin out-of-range disk index at layer " + std::to_string(il) +
                      ", logical expert " + std::to_string(e) + ": " + std::to_string(d);
                return false;
            }
            if (seen[static_cast<size_t>(d)]) {
                err = "cliques.bin duplicate disk index " + std::to_string(d) +
                      " at layer " + std::to_string(il) + " (not a bijection)";
                return false;
            }
            seen[static_cast<size_t>(d)] = 1;
        }
    }
    return true;
}

static void ref_swiglu_fp32(
    uint32_t H,
    uint32_t F,
    const float* x,
    const float* gate_w,
    const float* up_w,
    const float* down_w,
    float* out
) {
    std::vector<float> h(F, 0.0f);
    for (uint32_t r = 0; r < F; ++r) {
        double gs = 0.0, us = 0.0;
        const float* gr = gate_w + static_cast<size_t>(r) * H;
        const float* ur = up_w   + static_cast<size_t>(r) * H;
        for (uint32_t c = 0; c < H; ++c) {
            gs += static_cast<double>(gr[c]) * static_cast<double>(x[c]);
            us += static_cast<double>(ur[c]) * static_cast<double>(x[c]);
        }
        const double gv = gs;
        const double silu = gv / (1.0 + std::exp(-gv));
        h[r] = static_cast<float>(silu * us);
    }
    for (uint32_t r = 0; r < H; ++r) {
        double ds = 0.0;
        const float* dr = down_w + static_cast<size_t>(r) * F;
        for (uint32_t c = 0; c < F; ++c) {
            ds += static_cast<double>(dr[c]) * static_cast<double>(h[c]);
        }
        out[r] = static_cast<float>(ds);
    }
}

static bool verify_cabp_archive(
    const std::string& cabp_path,
    int src_fd,
    bool source_was_punched,
    const bispec::CabpHeader& expected_hdr,
    const std::vector<LayerExpertTensors>& layers,
    const std::vector<int32_t>& expected_l2d,
    const std::vector<float>& expected_err_prof,
    int threads,
    std::string& err
) {
    const uint64_t budget = std::max<uint64_t>(
        2u * expected_hdr.base_bytes + 4u * expected_hdr.plane_bytes,
        std::min<uint64_t>(64ull * 1024ull * 1024ull,
                           expected_hdr.layer_base_stride + expected_hdr.layer_suffix_stride)
    );

    bispec::BispecEngine eng;
    bispec_config_t cfg{};
    cfg.cabp_path = cabp_path.c_str();
    cfg.cache_budget_bytes = budget;
    cfg.base_pool_fraction = 0.63f;
    cfg.num_threads = threads;
    cfg.max_batch_tokens = 4;
    cfg.allow_opportunistic_upgrade = 1;
    cfg.nta_hint_for_m1 = 1;

    if (!eng.init(cfg, &err)) {
        err = "verify: BispecEngine::init failed: " + err;
        return false;
    }

    const bispec::CabpHeader& h = eng.cache().header();
    if (!h.validate() ||
        h.n_layer != expected_hdr.n_layer ||
        h.n_expert != expected_hdr.n_expert ||
        h.n_embd != expected_hdr.n_embd ||
        h.n_ff != expected_hdr.n_ff ||
        h.total_file_bytes != expected_hdr.total_file_bytes) {
        err = "verify: CABP header mismatch";
        return false;
    }

    const size_t total_exp = static_cast<size_t>(h.n_layer) * h.n_expert;
    if (std::memcmp(eng.cache().logical_to_disk_table(), expected_l2d.data(), total_exp * sizeof(int32_t)) != 0) {
        err = "verify: logical_to_disk table mismatch on O_DIRECT readback";
        return false;
    }
    for (uint32_t il = 0; il < h.n_layer; ++il) {
        for (uint32_t e = 0; e < h.n_expert; ++e) {
            const float* ep = eng.cache().error_profile(il, e);
            for (int b = 0; b < 4; ++b) {
                if (!std::isfinite(ep[b]) || ep[b] < 0.0f) {
                    err = "verify: invalid error_profile value";
                    return false;
                }
                const float exp_v = expected_err_prof[(static_cast<size_t>(il) * h.n_expert + e) * 4u + b];
                if (std::memcmp(&ep[b], &exp_v, sizeof(float)) != 0) {
                    err = "verify: error_profile mismatch on O_DIRECT readback";
                    return false;
                }
            }
        }
    }

    // Build sample list across layers & experts.
    struct Sample { uint32_t il; uint32_t e; };
    std::vector<Sample> samples;
    std::vector<uint32_t> cand_l = {0};
    if (h.n_layer > 2) cand_l.push_back(h.n_layer / 2);
    if (h.n_layer > 1) cand_l.push_back(h.n_layer - 1);
    std::vector<uint32_t> cand_e = {0};
    if (h.n_expert > 1) cand_e.push_back(h.n_expert - 1);
    if (h.n_expert > 2) cand_e.push_back(h.n_expert / 2);
    for (uint32_t il : cand_l) {
        for (uint32_t e : cand_e) {
            samples.push_back({il, e});
        }
    }

    const uint32_t H = h.n_embd;
    const uint32_t F = h.n_ff;
    const bispec::CabpExpertLayout el = bispec::CabpExpertLayout::compute(H, F);

    std::vector<float> x_in(H);
    for (uint32_t i = 0; i < H; ++i) {
        x_in[i] = 0.5f * std::sin(0.137f * static_cast<float>(i + 1)) +
                  0.3f * std::cos(0.071f * static_cast<float>(i + 3));
    }

    double max_rel_l2_deq = 0.0;
    double max_rel_l2_src = 0.0;
    for (const Sample& s : samples) {
        bispec::BispecExpertRequest req{};
        req.expert_id = static_cast<int32_t>(s.e);
        req.req_depth = 4;
        req.gate_weight = 1.0f;
        req.user_idx = 0;

        bool saw_cb = false;
        std::vector<uint8_t> read_base(el.base_bytes), read_p3(el.plane_bytes), read_p4(el.plane_bytes);
        const bool ok_io = eng.cache().execute_layer_overlapped(
            s.il, &req, 1,
            [&](int32_t eid, uint8_t depth, const uint8_t* bp, const uint8_t* p3, const uint8_t* p4, size_t) {
                if (eid != static_cast<int32_t>(s.e) || depth != 4 || !bp || !p3 || !p4) return;
                std::memcpy(read_base.data(), bp, el.base_bytes);
                std::memcpy(read_p3.data(),   p3, el.plane_bytes);
                std::memcpy(read_p4.data(),   p4, el.plane_bytes);
                saw_cb = true;
            },
            true, 1, &err
        );
        if (!ok_io || !saw_cb) {
            err = "verify: O_DIRECT readback failed for layer " + std::to_string(s.il) +
                  " expert " + std::to_string(s.e) + ": " + err;
            return false;
        }

        // Check scales are finite.
        const size_t n_scales = el.scales_raw_bytes / sizeof(uint16_t);
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(read_base.data());
        for (size_t i = 0; i < n_scales; ++i) {
            const float v = bispec::cabp_fp16_to_fp32(sc[i]);
            if (!std::isfinite(v)) {
                err = "verify: non-finite FP16 scale read back via O_DIRECT";
                return false;
            }
        }

        // Run forward_layer via BispecEngine.
        const int32_t sel_e = static_cast<int32_t>(s.e);
        const float gw = 1.0f;
        std::vector<float> y_cabp(H, 0.0f);
        if (!eng.forward_layer(s.il, 1, 1, x_in.data(), &sel_e, &gw, nullptr, 0, 4, 4, 4, false, y_cabp.data(), &err)) {
            err = "verify: forward_layer failed: " + err;
            return false;
        }
        for (uint32_t i = 0; i < H; ++i) {
            if (!std::isfinite(y_cabp[i])) {
                err = "verify: non-finite SwiGLU output at layer " + std::to_string(s.il) +
                      " expert " + std::to_string(s.e);
                return false;
            }
        }

        if (!source_was_punched) {
            const LayerExpertTensors& lt = layers[s.il];
            uint64_t rb_g = 0, eb_g = 0, rb_u = 0, eb_u = 0, rb_d = 0, eb_d = 0;
            std::vector<float> gate_w(static_cast<size_t>(F) * H);
            std::vector<float> up_w(static_cast<size_t>(F) * H);
            std::vector<float> down_w(static_cast<size_t>(H) * F);

            if (lt.is_fused()) {
                rb_g = static_cast<uint64_t>(ggml_row_size(lt.gate_up->type, H));
                eb_g = rb_g * (2ull * F);
                std::vector<uint8_t> raw_gu(eb_g);
                if (!pread_all(src_fd, raw_gu.data(), raw_gu.size(),
                               lt.gate_up->src_file_offset + static_cast<uint64_t>(s.e) * eb_g, err)) {
                    return false;
                }
                dequantize_matrix_rows(lt.gate_up->type, raw_gu.data(), rb_g, F, H, gate_w.data());
                dequantize_matrix_rows(lt.gate_up->type, raw_gu.data() + static_cast<size_t>(F) * rb_g, rb_g, F, H, up_w.data());
            } else {
                rb_g = static_cast<uint64_t>(ggml_row_size(lt.gate->type, H));
                eb_g = rb_g * F;
                rb_u = static_cast<uint64_t>(ggml_row_size(lt.up->type, H));
                eb_u = rb_u * F;
                std::vector<uint8_t> raw_g(eb_g), raw_u(eb_u);
                if (!pread_all(src_fd, raw_g.data(), raw_g.size(),
                               lt.gate->src_file_offset + static_cast<uint64_t>(s.e) * eb_g, err)) {
                    return false;
                }
                if (!pread_all(src_fd, raw_u.data(), raw_u.size(),
                               lt.up->src_file_offset + static_cast<uint64_t>(s.e) * eb_u, err)) {
                    return false;
                }
                dequantize_matrix_rows(lt.gate->type, raw_g.data(), rb_g, F, H, gate_w.data());
                dequantize_matrix_rows(lt.up->type,   raw_u.data(), rb_u, F, H, up_w.data());
            }
            rb_d = static_cast<uint64_t>(ggml_row_size(lt.down->type, F));
            eb_d = rb_d * H;
            std::vector<uint8_t> raw_d(eb_d);
            if (!pread_all(src_fd, raw_d.data(), raw_d.size(),
                           lt.down->src_file_offset + static_cast<uint64_t>(s.e) * eb_d, err)) {
                return false;
            }
            dequantize_matrix_rows(lt.down->type, raw_d.data(), rb_d, H, F, down_w.data());

            std::vector<uint8_t> ref_base(el.base_bytes), ref_p3(el.plane_bytes), ref_p4(el.plane_bytes);
            float ref_ep[4] = {};
            bispec::cabp_quantize_expert(gate_w.data(), up_w.data(), down_w.data(), H, F,
                                         ref_base.data(), ref_p3.data(), ref_p4.data(), ref_ep);

            if (std::memcmp(read_base.data(), ref_base.data(), el.base_bytes) != 0 ||
                std::memcmp(read_p3.data(),   ref_p3.data(),   el.plane_bytes) != 0 ||
                std::memcmp(read_p4.data(),   ref_p4.data(),   el.plane_bytes) != 0) {
                err = "verify: O_DIRECT bitplane bytes mismatch freshly encoded source at layer " +
                      std::to_string(s.il) + " expert " + std::to_string(s.e);
                return false;
            }
            const float* ep = eng.cache().error_profile(s.il, s.e);
            if (std::memcmp(ep, ref_ep, sizeof(ref_ep)) != 0) {
                err = "verify: error_profile mismatch vs freshly encoded source";
                return false;
            }

            std::vector<float> g_deq(static_cast<size_t>(F) * H);
            std::vector<float> u_deq(static_cast<size_t>(F) * H);
            std::vector<float> d_deq(static_cast<size_t>(H) * F);
            const uint16_t* g_sc = reinterpret_cast<const uint16_t*>(read_base.data() + el.gate_scale_off());
            const uint16_t* u_sc = reinterpret_cast<const uint16_t*>(read_base.data() + el.up_scale_off());
            const uint16_t* d_sc = reinterpret_cast<const uint16_t*>(read_base.data() + el.down_scale_off());
            const uint8_t* p1_base = read_base.data() + el.p1_offset;
            const uint8_t* p2_base = read_base.data() + el.p2_offset;
            bispec::cabp_dequantize_matrix(F, H, 4, g_sc,
                reinterpret_cast<const uint64_t*>(p1_base + el.gate_plane_off()),
                reinterpret_cast<const uint64_t*>(p2_base + el.gate_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p3.data() + el.gate_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p4.data() + el.gate_plane_off()),
                g_deq.data());
            bispec::cabp_dequantize_matrix(F, H, 4, u_sc,
                reinterpret_cast<const uint64_t*>(p1_base + el.up_plane_off()),
                reinterpret_cast<const uint64_t*>(p2_base + el.up_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p3.data() + el.up_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p4.data() + el.up_plane_off()),
                u_deq.data());
            bispec::cabp_dequantize_matrix(H, F, 4, d_sc,
                reinterpret_cast<const uint64_t*>(p1_base + el.down_plane_off()),
                reinterpret_cast<const uint64_t*>(p2_base + el.down_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p3.data() + el.down_plane_off()),
                reinterpret_cast<const uint64_t*>(read_p4.data() + el.down_plane_off()),
                d_deq.data());

            auto calc_rel_l2 = [&](const std::vector<float>& ref) {
                double num = 0.0, den = 0.0;
                for (uint32_t i = 0; i < H; ++i) {
                    const double diff = static_cast<double>(y_cabp[i]) - static_cast<double>(ref[i]);
                    num += diff * diff;
                    den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
                }
                return (den > 1e-20) ? std::sqrt(num / den) : std::sqrt(num);
            };

            std::vector<float> y_cabp_ref(H, 0.0f);
            ref_swiglu_fp32(H, F, x_in.data(), g_deq.data(), u_deq.data(), d_deq.data(), y_cabp_ref.data());
            const double rel_l2_deq = calc_rel_l2(y_cabp_ref);
            if (rel_l2_deq >= 0.015) {
                err = "verify: SwiGLU rel L2 vs CABP-dequant FP32 exceeded 1.5%: " +
                      std::to_string(rel_l2_deq * 100.0) + "%";
                return false;
            }
            max_rel_l2_deq = std::max(max_rel_l2_deq, rel_l2_deq);

            std::vector<float> y_src_ref(H, 0.0f);
            ref_swiglu_fp32(H, F, x_in.data(), gate_w.data(), up_w.data(), down_w.data(), y_src_ref.data());
            max_rel_l2_src = std::max(max_rel_l2_src, calc_rel_l2(y_src_ref));
        }

        if (!eng.cache().check_invariants(&err)) {
            err = "verify: cache invariants failed: " + err;
            return false;
        }
    }

    if (!source_was_punched) {
        std::printf("[verify] PASSED (%zu sample experts bit-exact via O_DIRECT, max SwiGLU rel L2 vs CABP-deq=%.3f%% [<1.5%%], vs src-FP32=%.2f%%, invariants OK)\n",
                    samples.size(), max_rel_l2_deq * 100.0, max_rel_l2_src * 100.0);
    } else {
        std::printf("[verify] PASSED (%zu sample experts read via O_DIRECT, header/profile/outputs finite, invariants OK; source was punched)\n",
                    samples.size());
    }
    return true;
}

static void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s \\\n"
        "  --input <model.gguf> \\\n"
        "  --out-trunk <trunk.gguf> \\\n"
        "  --out-cabp <experts.cabp> \\\n"
        "  [--cliques <cliques.bin>] \\\n"
        "  [--punch-source] \\\n"
        "  [--verify] \\\n"
        "  [--threads 4]\n",
        prog);
}

static bool same_existing_file(const std::string& a, const std::string& b) {
    struct stat sa{}, sb{};
    if (::stat(a.c_str(), &sa) != 0 || ::stat(b.c_str(), &sb) != 0) return false;
    return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}

} // namespace

int main(int argc, char** argv) {
    std::string input_path;
    std::string out_trunk_path;
    std::string out_cabp_path;
    std::string cliques_path;
    bool punch_source = false;
    bool do_verify = false;
    int threads = 4;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--out-trunk" && i + 1 < argc) {
            out_trunk_path = argv[++i];
        } else if (arg == "--out-cabp" && i + 1 < argc) {
            out_cabp_path = argv[++i];
        } else if (arg == "--cliques" && i + 1 < argc) {
            cliques_path = argv[++i];
        } else if (arg == "--punch-source") {
            punch_source = true;
        } else if (arg == "--verify") {
            do_verify = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty() || out_trunk_path.empty() || out_cabp_path.empty()) {
        std::fprintf(stderr, "Error: --input, --out-trunk, and --out-cabp are required.\n");
        print_usage(argv[0]);
        return 1;
    }
    if (threads < 1) {
        std::fprintf(stderr, "Error: --threads must be >= 1\n");
        return 1;
    }
    if (same_existing_file(input_path, out_trunk_path) || same_existing_file(input_path, out_cabp_path)) {
        std::fprintf(stderr, "Error: output paths must not alias --input\n");
        return 1;
    }

    omp_set_num_threads(threads);
    const auto t_start = SteadyClock::now();

    // 1. Metadata-only GGUF open (~2 MiB RAM, NO mmap).
    struct gguf_init_params params{ /*no_alloc=*/true, /*ctx=*/nullptr };
    struct gguf_context* src_ctx = gguf_init_from_file(input_path.c_str(), params);
    if (!src_ctx) {
        std::fprintf(stderr, "Error: gguf_init_from_file failed for '%s'\n", input_path.c_str());
        return 1;
    }

    int src_fd = ::open(input_path.c_str(), punch_source ? O_RDWR : O_RDONLY);
    if (src_fd < 0) {
        std::fprintf(stderr, "Error: failed to open '%s': %s\n", input_path.c_str(), std::strerror(errno));
        gguf_free(src_ctx);
        return 1;
    }

    struct stat src_st{};
    if (::fstat(src_fd, &src_st) != 0) {
        std::fprintf(stderr, "Error: fstat failed on '%s': %s\n", input_path.c_str(), std::strerror(errno));
        ::close(src_fd);
        gguf_free(src_ctx);
        return 1;
    }

    std::string err;
    RawGgufHeader raw_hdr;
    if (!scan_raw_gguf_header(src_fd, src_ctx, raw_hdr, err)) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        ::close(src_fd);
        gguf_free(src_ctx);
        return 1;
    }
    gguf_free(src_ctx);
    src_ctx = nullptr;

    // 2. Partition tensors into trunk vs routed experts.
    std::vector<RawTensorInfo*> trunk_tensors;
    std::map<uint32_t, LayerExpertTensors> layer_map;

    for (RawTensorInfo& t : raw_hdr.tensors) {
        uint32_t il = 0;
        ExpertRole role = ExpertRole::None;
        if (!parse_routed_expert_name(t.name, il, role)) {
            trunk_tensors.push_back(&t);
            continue;
        }
        LayerExpertTensors& lt = layer_map[il];
        switch (role) {
            case ExpertRole::Gate:
                if (lt.gate) { std::fprintf(stderr, "Duplicate gate tensor for layer %u\n", il); return 1; }
                lt.gate = &t;
                break;
            case ExpertRole::Up:
                if (lt.up) { std::fprintf(stderr, "Duplicate up tensor for layer %u\n", il); return 1; }
                lt.up = &t;
                break;
            case ExpertRole::GateUp:
                if (lt.gate_up) { std::fprintf(stderr, "Duplicate gate_up tensor for layer %u\n", il); return 1; }
                lt.gate_up = &t;
                break;
            case ExpertRole::Down:
                if (lt.down) { std::fprintf(stderr, "Duplicate down tensor for layer %u\n", il); return 1; }
                lt.down = &t;
                break;
            default:
                break;
        }
    }

    if (layer_map.empty()) {
        std::fprintf(stderr, "Error: no routed expert tensors (blk.*.ffn_*_exps.weight) found in '%s'\n",
                     input_path.c_str());
        ::close(src_fd);
        return 1;
    }

    const uint32_t n_layer = layer_map.rbegin()->first + 1u;
    std::vector<LayerExpertTensors> layers(n_layer);
    uint32_t n_embd = 0, n_ff = 0, n_expert = 0;

    for (uint32_t il = 0; il < n_layer; ++il) {
        auto it = layer_map.find(il);
        if (it == layer_map.end()) {
            std::fprintf(stderr, "Error: missing routed expert tensors for layer %u (non-contiguous MoE layers not supported)\n", il);
            ::close(src_fd);
            return 1;
        }
        const LayerExpertTensors& lt = it->second;
        if (lt.gate_up && (lt.gate || lt.up)) {
            std::fprintf(stderr, "Error: layer %u has both fused gate_up_exps and separate gate/up_exps\n", il);
            ::close(src_fd);
            return 1;
        }
        if (!lt.down || (!lt.gate_up && (!lt.gate || !lt.up))) {
            std::fprintf(stderr, "Error: incomplete routed expert tensors in layer %u\n", il);
            ::close(src_fd);
            return 1;
        }

        uint64_t rb = 0, eb = 0;
        if (!validate_dequant_type(*lt.down, rb, eb, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            ::close(src_fd);
            return 1;
        }
        const uint32_t l_ff     = static_cast<uint32_t>(lt.down->ne[0]);
        const uint32_t l_embd   = static_cast<uint32_t>(lt.down->ne[1]);
        const uint32_t l_expert = static_cast<uint32_t>(lt.down->ne[2]);

        if (lt.is_fused()) {
            if (!validate_dequant_type(*lt.gate_up, rb, eb, err)) {
                std::fprintf(stderr, "Error: %s\n", err.c_str());
                ::close(src_fd);
                return 1;
            }
            if (lt.gate_up->ne[0] != l_embd || lt.gate_up->ne[1] != static_cast<int64_t>(l_ff) * 2 ||
                lt.gate_up->ne[2] != l_expert) {
                std::fprintf(stderr, "Error: shape mismatch between gate_up_exps and down_exps in layer %u\n", il);
                ::close(src_fd);
                return 1;
            }
        } else {
            if (!validate_dequant_type(*lt.gate, rb, eb, err) ||
                !validate_dequant_type(*lt.up, rb, eb, err)) {
                std::fprintf(stderr, "Error: %s\n", err.c_str());
                ::close(src_fd);
                return 1;
            }
            if (lt.gate->ne[0] != l_embd || lt.gate->ne[1] != l_ff || lt.gate->ne[2] != l_expert ||
                lt.up->ne[0] != l_embd   || lt.up->ne[1] != l_ff   || lt.up->ne[2] != l_expert) {
                std::fprintf(stderr, "Error: shape mismatch among gate/up/down_exps in layer %u\n", il);
                ::close(src_fd);
                return 1;
            }
        }

        if (il == 0) {
            n_embd = l_embd;
            n_ff = l_ff;
            n_expert = l_expert;
        } else if (l_embd != n_embd || l_ff != n_ff || l_expert != n_expert) {
            std::fprintf(stderr, "Error: heterogeneous expert shapes across layers (layer %u)\n", il);
            ::close(src_fd);
            return 1;
        }
        layers[il] = lt;
    }

    if ((n_embd % 32u) != 0 || (n_ff % 32u) != 0) {
        std::fprintf(stderr, "Error: n_embd=%u and n_ff=%u must be divisible by 32\n", n_embd, n_ff);
        ::close(src_fd);
        return 1;
    }

    std::vector<int32_t> logical_to_disk;
    if (!load_cliques_or_identity(cliques_path, n_layer, n_expert, logical_to_disk, err)) {
        std::fprintf(stderr, "Error: %s\n", err.c_str());
        ::close(src_fd);
        return 1;
    }

    const bispec::CabpHeader cabp_hdr = bispec::CabpHeader::make(n_layer, n_expert, n_embd, n_ff, 0);
    if (!cabp_hdr.validate()) {
        std::fprintf(stderr, "Error: computed CabpHeader failed validation\n");
        ::close(src_fd);
        return 1;
    }

    std::printf("[cabp_convert] Source: %s (GGUF v%u, align=%lu, %zu trunk tensors, %u MoE layers x %u experts, H=%u, F=%u, %s)\n",
                input_path.c_str(), raw_hdr.version, static_cast<unsigned long>(raw_hdr.alignment),
                trunk_tensors.size(), n_layer, n_expert, n_embd, n_ff,
                layers[0].is_fused() ? "fused gate_up" : "separate gate/up");
    std::printf("[cabp_convert] CABP geometry: base=%lu KiB, plane=%lu KiB, layer_base=%.2f MiB, layer_suf=%.2f MiB, total=%.2f MiB, threads=%d\n",
                static_cast<unsigned long>(cabp_hdr.base_bytes / 1024),
                static_cast<unsigned long>(cabp_hdr.plane_bytes / 1024),
                static_cast<double>(cabp_hdr.layer_base_stride) / (1024.0 * 1024.0),
                static_cast<double>(cabp_hdr.layer_suffix_stride) / (1024.0 * 1024.0),
                static_cast<double>(cabp_hdr.total_file_bytes) / (1024.0 * 1024.0),
                threads);

    // 3. Write and validate trunk.gguf FIRST (mandatory before any --punch-source!).
    const auto t_trunk0 = SteadyClock::now();
    uint64_t trunk_bytes = 0;
    if (!write_trunk_gguf(src_fd, raw_hdr, trunk_tensors, out_trunk_path, trunk_bytes, err)) {
        std::fprintf(stderr, "Error writing trunk.gguf: %s\n", err.c_str());
        ::close(src_fd);
        return 1;
    }
    std::printf("[cabp_convert] Wrote & validated trunk.gguf: %s (%.2f MiB, %.2fs)\n",
                out_trunk_path.c_str(), static_cast<double>(trunk_bytes) / (1024.0 * 1024.0),
                elapsed_s(t_trunk0, SteadyClock::now()));

    // 4. Create experts.cabp and write initial 4 KiB-aligned header + metadata table.
    int out_fd = ::open(out_cabp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        std::fprintf(stderr, "Error: failed to open out-cabp '%s': %s\n", out_cabp_path.c_str(), std::strerror(errno));
        ::close(src_fd);
        return 1;
    }
    if (::ftruncate(out_fd, static_cast<off_t>(cabp_hdr.total_file_bytes)) != 0) {
        std::fprintf(stderr, "Error: ftruncate failed on out-cabp: %s\n", std::strerror(errno));
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }

    const size_t total_experts = static_cast<size_t>(n_layer) * n_expert;
    std::vector<float> error_profile(total_experts * 4u, 0.0f);

    const size_t meta_bytes = static_cast<size_t>(cabp_hdr.base_section_offset - cabp_hdr.meta_offset);
    uint8_t* meta_buf = static_cast<uint8_t*>(std::aligned_alloc(bispec::CABP_ALIGN, meta_bytes));
    if (!meta_buf) {
        std::fprintf(stderr, "Error: aligned_alloc failed for metadata (%zu bytes)\n", meta_bytes);
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }
    std::memset(meta_buf, 0, meta_bytes);
    std::memcpy(meta_buf, logical_to_disk.data(), total_experts * sizeof(int32_t));
    if (!pwrite_all(out_fd, &cabp_hdr, sizeof(cabp_hdr), 0, err) ||
        !pwrite_all(out_fd, meta_buf, meta_bytes, cabp_hdr.meta_offset, err)) {
        std::fprintf(stderr, "Error writing initial CABP header/metadata: %s\n", err.c_str());
        std::free(meta_buf);
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }

    // 5. Allocate reusable layer Base & Suffix buffers (4 KiB aligned).
    const size_t base_layer_sz = static_cast<size_t>(cabp_hdr.layer_base_stride);
    const size_t suf_layer_sz  = static_cast<size_t>(cabp_hdr.layer_suffix_stride);
    uint8_t* layer_base_buf = static_cast<uint8_t*>(std::aligned_alloc(bispec::CABP_ALIGN, base_layer_sz));
    uint8_t* layer_suf_buf  = static_cast<uint8_t*>(std::aligned_alloc(bispec::CABP_ALIGN, suf_layer_sz));
    if (!layer_base_buf || !layer_suf_buf) {
        std::fprintf(stderr, "Error: aligned_alloc failed for layer buffers (%zu + %zu bytes)\n",
                     base_layer_sz, suf_layer_sz);
        std::free(layer_base_buf);
        std::free(layer_suf_buf);
        std::free(meta_buf);
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }

    // Per-thread FP32 dequant scratch buffers (reused across all experts & layers).
    const int max_t = std::max(threads, omp_get_max_threads());
    std::vector<std::vector<float>> tl_gate(static_cast<size_t>(max_t), std::vector<float>(static_cast<size_t>(n_ff) * n_embd));
    std::vector<std::vector<float>> tl_up(static_cast<size_t>(max_t),   std::vector<float>(static_cast<size_t>(n_ff) * n_embd));
    std::vector<std::vector<float>> tl_down(static_cast<size_t>(max_t), std::vector<float>(static_cast<size_t>(n_embd) * n_ff));

    uint64_t total_punched_bytes = 0;

    // 6. Stream, dequantize, encode, write, fdatasync, and optionally punch layer by layer.
    for (uint32_t il = 0; il < n_layer; ++il) {
        const auto t_l0 = SteadyClock::now();
        const LayerExpertTensors& lt = layers[il];
        const bool fused = lt.is_fused();

        uint64_t rb_g = 0, eb_g = 0, rb_u = 0, eb_u = 0, rb_d = 0, eb_d = 0;
        if (fused) {
            rb_g = static_cast<uint64_t>(ggml_row_size(lt.gate_up->type, n_embd));
            eb_g = rb_g * (2ull * n_ff);
        } else {
            rb_g = static_cast<uint64_t>(ggml_row_size(lt.gate->type, n_embd));
            eb_g = rb_g * n_ff;
            rb_u = static_cast<uint64_t>(ggml_row_size(lt.up->type, n_embd));
            eb_u = rb_u * n_ff;
        }
        rb_d = static_cast<uint64_t>(ggml_row_size(lt.down->type, n_ff));
        eb_d = rb_d * n_embd;

        const uint64_t raw_per_expert = eb_g + eb_u + eb_d;
        const uint32_t batch_cap = static_cast<uint32_t>(
            std::clamp<uint64_t>(MAX_RAW_BATCH_BYTES / std::max<uint64_t>(raw_per_expert, 1), 1, n_expert)
        );

        std::vector<uint8_t> raw_g_buf, raw_u_buf, raw_d_buf;
        for (uint32_t e0 = 0; e0 < n_expert; e0 += batch_cap) {
            const uint32_t e1 = std::min<uint32_t>(n_expert, e0 + batch_cap);
            const uint32_t cnt = e1 - e0;

            raw_g_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(eb_g));
            raw_d_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(eb_d));
            if (fused) {
                const uint64_t off_gu = lt.gate_up->src_file_offset + static_cast<uint64_t>(e0) * eb_g;
                if (!pread_all(src_fd, raw_g_buf.data(), raw_g_buf.size(), off_gu, err)) {
                    std::fprintf(stderr, "Error reading layer %u gate_up_exps: %s\n", il, err.c_str());
                    return 1;
                }
                fadvise_dontneed_inward(src_fd, off_gu, raw_g_buf.size());
            } else {
                raw_u_buf.resize(static_cast<size_t>(cnt) * static_cast<size_t>(eb_u));
                const uint64_t off_g = lt.gate->src_file_offset + static_cast<uint64_t>(e0) * eb_g;
                const uint64_t off_u = lt.up->src_file_offset   + static_cast<uint64_t>(e0) * eb_u;
                if (!pread_all(src_fd, raw_g_buf.data(), raw_g_buf.size(), off_g, err) ||
                    !pread_all(src_fd, raw_u_buf.data(), raw_u_buf.size(), off_u, err)) {
                    std::fprintf(stderr, "Error reading layer %u gate/up_exps: %s\n", il, err.c_str());
                    return 1;
                }
                fadvise_dontneed_inward(src_fd, off_g, raw_g_buf.size());
                fadvise_dontneed_inward(src_fd, off_u, raw_u_buf.size());
            }
            const uint64_t off_d = lt.down->src_file_offset + static_cast<uint64_t>(e0) * eb_d;
            if (!pread_all(src_fd, raw_d_buf.data(), raw_d_buf.size(), off_d, err)) {
                std::fprintf(stderr, "Error reading layer %u down_exps: %s\n", il, err.c_str());
                return 1;
            }
            fadvise_dontneed_inward(src_fd, off_d, raw_d_buf.size());

            #pragma omp parallel for schedule(dynamic) num_threads(threads)
            for (uint32_t e = e0; e < e1; ++e) {
                const int tid = omp_get_thread_num();
                const uint32_t local_idx = e - e0;
                float* gate_w = tl_gate[static_cast<size_t>(tid)].data();
                float* up_w   = tl_up[static_cast<size_t>(tid)].data();
                float* down_w = tl_down[static_cast<size_t>(tid)].data();

                if (fused) {
                    const uint8_t* ptr = raw_g_buf.data() + static_cast<size_t>(local_idx) * static_cast<size_t>(eb_g);
                    dequantize_matrix_rows(lt.gate_up->type, ptr, rb_g, n_ff, n_embd, gate_w);
                    dequantize_matrix_rows(lt.gate_up->type, ptr + static_cast<size_t>(n_ff) * static_cast<size_t>(rb_g),
                                           rb_g, n_ff, n_embd, up_w);
                } else {
                    const uint8_t* pg = raw_g_buf.data() + static_cast<size_t>(local_idx) * static_cast<size_t>(eb_g);
                    const uint8_t* pu = raw_u_buf.data() + static_cast<size_t>(local_idx) * static_cast<size_t>(eb_u);
                    dequantize_matrix_rows(lt.gate->type, pg, rb_g, n_ff, n_embd, gate_w);
                    dequantize_matrix_rows(lt.up->type,   pu, rb_u, n_ff, n_embd, up_w);
                }
                const uint8_t* pd = raw_d_buf.data() + static_cast<size_t>(local_idx) * static_cast<size_t>(eb_d);
                dequantize_matrix_rows(lt.down->type, pd, rb_d, n_embd, n_ff, down_w);

                const uint32_t disk_e = static_cast<uint32_t>(
                    logical_to_disk[static_cast<size_t>(il) * n_expert + e]);
                uint8_t* base_dst = layer_base_buf + static_cast<size_t>(disk_e) * cabp_hdr.base_bytes;
                uint8_t* p3_dst   = layer_suf_buf  + static_cast<size_t>(disk_e) * (2u * cabp_hdr.plane_bytes);
                uint8_t* p4_dst   = p3_dst + cabp_hdr.plane_bytes;
                float* ep_dst     = error_profile.data() + (static_cast<size_t>(il) * n_expert + e) * 4u;

                bispec::cabp_quantize_expert(
                    gate_w, up_w, down_w, n_embd, n_ff,
                    base_dst, p3_dst, p4_dst, ep_dst
                );
            }
        }

        const uint64_t base_off = cabp_hdr.base_section_offset + static_cast<uint64_t>(il) * cabp_hdr.layer_base_stride;
        const uint64_t suf_off  = cabp_hdr.suffix_section_offset + static_cast<uint64_t>(il) * cabp_hdr.layer_suffix_stride;

        if (!pwrite_all(out_fd, layer_base_buf, base_layer_sz, base_off, err) ||
            !pwrite_all(out_fd, layer_suf_buf,  suf_layer_sz,  suf_off,  err)) {
            std::fprintf(stderr, "Error writing layer %u to experts.cabp: %s\n", il, err.c_str());
            return 1;
        }
        if (::fdatasync(out_fd) != 0) {
            std::fprintf(stderr, "Error: fdatasync failed on experts.cabp at layer %u: %s\n",
                         il, std::strerror(errno));
            return 1;
        }
        ::posix_fadvise(out_fd, static_cast<off_t>(base_off), static_cast<off_t>(base_layer_sz), POSIX_FADV_DONTNEED);
        ::posix_fadvise(out_fd, static_cast<off_t>(suf_off),  static_cast<off_t>(suf_layer_sz),  POSIX_FADV_DONTNEED);

        // Only punch holes AFTER trunk.gguf is validated AND layer il is fdatasync'd!
        uint64_t layer_punched = 0;
        if (punch_source) {
            auto punch_one = [&](const RawTensorInfo* t) -> bool {
                if (!t) return true;
                uint64_t p = 0;
                if (!punch_hole_interior(src_fd, t->src_file_offset, t->nbytes, p, err)) {
                    std::fprintf(stderr, "Error punching source layer %u (%s): %s\n", il, t->name.c_str(), err.c_str());
                    return false;
                }
                layer_punched += p;
                return true;
            };
            if (!punch_one(lt.gate_up) || !punch_one(lt.gate) || !punch_one(lt.up) || !punch_one(lt.down)) {
                ::close(out_fd);
                ::close(src_fd);
                return 1;
            }
            total_punched_bytes += layer_punched;
        }

        double mean_snr[4] = {0.0, 0.0, 0.0, 0.0};
        for (uint32_t e = 0; e < n_expert; ++e) {
            const float* ep = error_profile.data() + (static_cast<size_t>(il) * n_expert + e) * 4u;
            for (int b = 0; b < 4; ++b) {
                const double rms = std::max(static_cast<double>(ep[b]), 1e-12);
                mean_snr[b] += -20.0 * std::log10(rms);
            }
        }
        for (int b = 0; b < 4; ++b) mean_snr[b] /= static_cast<double>(n_expert);

        if (punch_source) {
            std::printf("[layer %2u/%u] %.2fs | SNR dB: b1=%.2f b2=%.2f b3=%.2f b4=%.2f | punched=%.2f MiB\n",
                        il + 1, n_layer, elapsed_s(t_l0, SteadyClock::now()),
                        mean_snr[0], mean_snr[1], mean_snr[2], mean_snr[3],
                        static_cast<double>(layer_punched) / (1024.0 * 1024.0));
        } else {
            std::printf("[layer %2u/%u] %.2fs | SNR dB: b1=%.2f b2=%.2f b3=%.2f b4=%.2f\n",
                        il + 1, n_layer, elapsed_s(t_l0, SteadyClock::now()),
                        mean_snr[0], mean_snr[1], mean_snr[2], mean_snr[3]);
        }
        std::fflush(stdout);
    }

    std::free(layer_base_buf);
    std::free(layer_suf_buf);

    // 7. Write final header + error_profile table and fsync.
    std::memcpy(
        meta_buf + (cabp_hdr.error_profile_offset - cabp_hdr.meta_offset),
        error_profile.data(),
        error_profile.size() * sizeof(float)
    );
    if (!pwrite_all(out_fd, &cabp_hdr, sizeof(cabp_hdr), 0, err) ||
        !pwrite_all(out_fd, meta_buf, meta_bytes, cabp_hdr.meta_offset, err)) {
        std::fprintf(stderr, "Error finalizing CABP header/error_profile: %s\n", err.c_str());
        std::free(meta_buf);
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }
    std::free(meta_buf);

    if (::fsync(out_fd) != 0) {
        std::fprintf(stderr, "Error: final fsync failed on experts.cabp: %s\n", std::strerror(errno));
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }
    struct stat out_st{};
    if (::fstat(out_fd, &out_st) != 0 || static_cast<uint64_t>(out_st.st_size) != cabp_hdr.total_file_bytes) {
        std::fprintf(stderr, "Error: experts.cabp size mismatch after finalize\n");
        ::close(out_fd);
        ::close(src_fd);
        return 1;
    }
    ::close(out_fd);

    if (punch_source) {
        ::fsync(src_fd);
        struct stat post_st{};
        ::fstat(src_fd, &post_st);
        const uint64_t pre_blocks_bytes  = static_cast<uint64_t>(src_st.st_blocks) * 512ull;
        const uint64_t post_blocks_bytes = static_cast<uint64_t>(post_st.st_blocks) * 512ull;
        std::printf("[cabp_convert] Source hole punching complete: requested=%.2f MiB, disk blocks %.2f -> %.2f MiB\n",
                    static_cast<double>(total_punched_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(pre_blocks_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(post_blocks_bytes) / (1024.0 * 1024.0));
    }

    if (do_verify) {
        if (!verify_cabp_archive(out_cabp_path, src_fd, punch_source, cabp_hdr,
                                 layers, logical_to_disk, error_profile, threads, err)) {
            std::fprintf(stderr, "Error: %s\n", err.c_str());
            ::close(src_fd);
            return 1;
        }
    }

    ::close(src_fd);
    std::printf("[cabp_convert] Done in %.2fs.\n", elapsed_s(t_start, SteadyClock::now()));
    return 0;
}
