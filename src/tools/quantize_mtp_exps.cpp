// Requantize ONLY blk.48.ffn_{down,gate,up}_exps.weight in a merged trunk+MTP GGUF v3 file.
// Copies all metadata KVs and all other tensors byte-for-byte verbatim.
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

static size_t scalar_size(uint32_t vtype) {
    switch (vtype) {
        case 0:  // UINT8
        case 1:  // INT8
        case 7:  // BOOL
            return 1;
        case 2:  // UINT16
        case 3:  // INT16
            return 2;
        case 4:  // UINT32
        case 5:  // INT32
        case 6:  // FLOAT32
            return 4;
        case 10: // UINT64
        case 11: // INT64
        case 12: // FLOAT64
            return 8;
        default:
            throw std::runtime_error("Unsupported GGUF scalar type: " + std::to_string(vtype));
    }
}

static void read_exact(std::ifstream & f, void * dst, size_t n) {
    if (n == 0) return;
    f.read(reinterpret_cast<char *>(dst), static_cast<std::streamsize>(n));
    if (!f) {
        throw std::runtime_error("Unexpected EOF while reading input GGUF");
    }
}

static void write_exact(std::ofstream & f, const void * src, size_t n) {
    if (n == 0) return;
    f.write(reinterpret_cast<const char *>(src), static_cast<std::streamsize>(n));
    if (!f) {
        throw std::runtime_error("Write error while writing output GGUF");
    }
}

template <typename T>
static T read_pod(std::ifstream & f) {
    T v{};
    read_exact(f, &v, sizeof(T));
    return v;
}

template <typename T>
static void write_pod(std::ofstream & f, const T & v) {
    write_exact(f, &v, sizeof(T));
}

static std::string read_str(std::ifstream & f) {
    const uint64_t len = read_pod<uint64_t>(f);
    std::string s(len, '\0');
    if (len > 0) {
        read_exact(f, s.data(), len);
    }
    return s;
}

static void write_str(std::ofstream & f, const std::string & s) {
    const uint64_t len = s.size();
    write_pod(f, len);
    if (len > 0) {
        write_exact(f, s.data(), len);
    }
}

static void skip_val(std::ifstream & f, uint32_t vtype) {
    if (vtype == 8) {
        const uint64_t len = read_pod<uint64_t>(f);
        f.seekg(static_cast<std::streamoff>(len), std::ios::cur);
        if (!f) throw std::runtime_error("EOF skipping string value");
    } else if (vtype == 9) {
        const uint32_t etype = read_pod<uint32_t>(f);
        const uint64_t count = read_pod<uint64_t>(f);
        if (etype != 8 && etype != 9) {
            const uint64_t bytes = scalar_size(etype) * count;
            f.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
            if (!f) throw std::runtime_error("EOF skipping array value");
        } else {
            for (uint64_t i = 0; i < count; ++i) {
                skip_val(f, etype);
            }
        }
    } else {
        f.seekg(static_cast<std::streamoff>(scalar_size(vtype)), std::ios::cur);
        if (!f) throw std::runtime_error("EOF skipping scalar value");
    }
}

struct KvEntry {
    std::string key;
    uint32_t vtype = 0;
    std::vector<uint8_t> raw_val;
};

struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t abs_offset = 0;
    uint64_t nbytes = 0;
    uint32_t new_type = 0;
    uint64_t new_offset = 0;
    uint64_t new_nbytes = 0;
    bool requant = false;
};

static uint64_t tensor_nbytes(uint32_t type_id, const std::vector<uint64_t> & dims) {
    const auto gtype = static_cast<enum ggml_type>(type_id);
    if (dims.empty()) return 0;
    const uint64_t ne0 = dims[0];
    uint64_t nrows = 1;
    for (size_t i = 1; i < dims.size(); ++i) {
        nrows *= dims[i];
    }
    return static_cast<uint64_t>(ggml_row_size(gtype, static_cast<int64_t>(ne0))) * nrows;
}

static uint64_t align_up(uint64_t x, uint64_t align) {
    return (x + align - 1) / align * align;
}

static enum ggml_type parse_target_type(const std::string & s) {
    if (s == "q2_k" || s == "Q2_K") return GGML_TYPE_Q2_K;
    if (s == "q3_k" || s == "Q3_K") return GGML_TYPE_Q3_K;
    if (s == "q4_k" || s == "Q4_K") return GGML_TYPE_Q4_K;
    throw std::runtime_error("Unsupported --type '" + s + "' (expected q2_k or q3_k)");
}

static void requantize_tensor(
    std::ifstream & fin,
    const TensorEntry & t,
    enum ggml_type dst_type,
    int num_threads,
    std::vector<uint8_t> & dst_buf,
    double & max_abs_err_out,
    double & rmse_out) {
    const auto src_type = static_cast<enum ggml_type>(t.type);
    const ggml_type_traits * src_traits = ggml_get_type_traits(src_type);
    if (!src_traits || !src_traits->to_float) {
        throw std::runtime_error("Missing to_float trait for tensor " + t.name +
                                 " type=" + ggml_type_name(src_type));
    }

    const int64_t n_per_row = static_cast<int64_t>(t.dims[0]);
    if (n_per_row <= 0 || (n_per_row % ggml_blck_size(dst_type)) != 0 ||
        (n_per_row % ggml_blck_size(src_type)) != 0) {
        throw std::runtime_error("Incompatible row size for " + t.name);
    }

    int64_t nrows = 1;
    for (size_t i = 1; i < t.dims.size(); ++i) {
        nrows *= static_cast<int64_t>(t.dims[i]);
    }

    const size_t src_row_bytes = ggml_row_size(src_type, n_per_row);
    const size_t dst_row_bytes = ggml_row_size(dst_type, n_per_row);
    if (src_row_bytes * static_cast<size_t>(nrows) != t.nbytes) {
        throw std::runtime_error("Source byte size mismatch for " + t.name);
    }

    std::vector<uint8_t> src_buf(t.nbytes);
    fin.seekg(static_cast<std::streamoff>(t.abs_offset), std::ios::beg);
    read_exact(fin, src_buf.data(), src_buf.size());

    dst_buf.resize(dst_row_bytes * static_cast<size_t>(nrows));

    // Pre-initialize quantization lookup tables once before parallel workers run.
    ggml_quantize_init(dst_type);

    const ggml_type_traits * dst_traits = ggml_get_type_traits(dst_type);

    double sq_err = 0.0;
    double max_err = 0.0;
    uint64_t n_checked = 0;

#ifdef _OPENMP
    omp_set_num_threads(std::max(1, num_threads));
#endif

    #pragma omp parallel reduction(+:sq_err, n_checked) reduction(max:max_err)
    {
        std::vector<float> row_f32(static_cast<size_t>(n_per_row));
        std::vector<float> row_rec(static_cast<size_t>(n_per_row));

        #pragma omp for schedule(static)
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t * srow = src_buf.data() + static_cast<size_t>(r) * src_row_bytes;
            uint8_t * drow = dst_buf.data() + static_cast<size_t>(r) * dst_row_bytes;
            src_traits->to_float(srow, row_f32.data(), n_per_row);
            const size_t written = ggml_quantize_chunk(
                dst_type, row_f32.data(), drow, 0, 1, n_per_row, nullptr);
            if (written != dst_row_bytes) {
                std::fprintf(stderr, "ERROR: wrote %zu bytes, expected %zu bytes on row %lld of %s\n",
                             written, dst_row_bytes, static_cast<long long>(r), t.name.c_str());
                std::abort();
            }
            if ((r & 255) == 0 && dst_traits && dst_traits->to_float) {
                dst_traits->to_float(drow, row_rec.data(), n_per_row);
                for (int64_t i = 0; i < n_per_row; ++i) {
                    const double e = std::abs(static_cast<double>(row_f32[i]) - static_cast<double>(row_rec[i]));
                    if (e > max_err) max_err = e;
                    sq_err += e * e;
                }
                n_checked += static_cast<uint64_t>(n_per_row);
            }
        }
    }

    max_abs_err_out = max_err;
    rmse_out = (n_checked > 0) ? std::sqrt(sq_err / static_cast<double>(n_checked)) : 0.0;
}

} // namespace

int main(int argc, char ** argv) {
    std::string in_path;
    std::string out_path;
    std::string type_str = "q2_k";
    int num_threads = 4;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--in" && i + 1 < argc) {
            in_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_path = argv[++i];
        } else if (arg == "--type" && i + 1 < argc) {
            type_str = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::max(1, std::atoi(argv[++i]));
        } else {
            std::fprintf(stderr, "Usage: %s --in <trunk-mtp.gguf> --out <out.gguf> --type <q2_k|q3_k> [--threads 4]\n", argv[0]);
            return 2;
        }
    }
    if (in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Error: --in and --out are required\n");
        return 2;
    }

    const enum ggml_type dst_type = parse_target_type(type_str);
    const std::unordered_set<std::string> targets = {
        "blk.48.ffn_down_exps.weight",
        "blk.48.ffn_gate_exps.weight",
        "blk.48.ffn_up_exps.weight",
    };

    const auto t0 = std::chrono::steady_clock::now();

    std::ifstream fin(in_path, std::ios::binary);
    if (!fin) {
        std::fprintf(stderr, "Error: cannot open input '%s'\n", in_path.c_str());
        return 1;
    }

    char magic[4] = {};
    read_exact(fin, magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        std::fprintf(stderr, "Error: invalid GGUF magic in '%s'\n", in_path.c_str());
        return 1;
    }
    const uint32_t version = read_pod<uint32_t>(fin);
    const uint64_t n_tensors = read_pod<uint64_t>(fin);
    const uint64_t n_kv = read_pod<uint64_t>(fin);
    if (version != 3) {
        std::fprintf(stderr, "Error: expected GGUF v3, got v%u\n", version);
        return 1;
    }

    uint64_t alignment = 32;
    std::vector<KvEntry> kvs;
    kvs.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        KvEntry kv;
        kv.key = read_str(fin);
        kv.vtype = read_pod<uint32_t>(fin);
        const std::streampos v_start = fin.tellg();
        if (kv.key == "general.alignment" && kv.vtype == 4) {
            alignment = read_pod<uint32_t>(fin);
        } else {
            skip_val(fin, kv.vtype);
        }
        const std::streampos v_end = fin.tellg();
        const size_t vlen = static_cast<size_t>(v_end - v_start);
        kv.raw_val.resize(vlen);
        fin.seekg(v_start, std::ios::beg);
        read_exact(fin, kv.raw_val.data(), vlen);
        kvs.push_back(std::move(kv));
    }

    std::vector<TensorEntry> tensors;
    tensors.reserve(static_cast<size_t>(n_tensors));
    uint64_t matched = 0;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorEntry t;
        t.name = read_str(fin);
        const uint32_t nd = read_pod<uint32_t>(fin);
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            t.dims[d] = read_pod<uint64_t>(fin);
        }
        t.type = read_pod<uint32_t>(fin);
        t.offset = read_pod<uint64_t>(fin);
        t.nbytes = tensor_nbytes(t.type, t.dims);
        if (targets.count(t.name)) {
            t.requant = true;
            t.new_type = static_cast<uint32_t>(dst_type);
            t.new_nbytes = tensor_nbytes(t.new_type, t.dims);
            matched++;
        } else {
            t.requant = false;
            t.new_type = t.type;
            t.new_nbytes = t.nbytes;
        }
        tensors.push_back(std::move(t));
    }

    if (matched != targets.size()) {
        std::fprintf(stderr, "Error: expected %zu target tensors, matched %llu\n",
                     targets.size(), static_cast<unsigned long long>(matched));
        return 1;
    }

    const uint64_t hdr_end = static_cast<uint64_t>(fin.tellg());
    const uint64_t in_data_start = align_up(hdr_end, alignment);
    uint64_t cur_off = 0;
    uint64_t old_target_bytes = 0;
    uint64_t new_target_bytes = 0;
    for (auto & t : tensors) {
        t.abs_offset = in_data_start + t.offset;
        cur_off = align_up(cur_off, alignment);
        t.new_offset = cur_off;
        cur_off += t.new_nbytes;
        if (t.requant) {
            old_target_bytes += t.nbytes;
            new_target_bytes += t.new_nbytes;
        }
    }

    std::printf("quantize_mtp_exps: %s -> %s (target=%s, threads=%d)\n",
                in_path.c_str(), out_path.c_str(), ggml_type_name(dst_type), num_threads);
    std::printf("  KVs=%llu tensors=%llu align=%llu | blk.48 exps: %.2f MiB -> %.2f MiB (saves %.2f MiB)\n",
                static_cast<unsigned long long>(n_kv),
                static_cast<unsigned long long>(n_tensors),
                static_cast<unsigned long long>(alignment),
                old_target_bytes / 1048576.0,
                new_target_bytes / 1048576.0,
                (old_target_bytes - new_target_bytes) / 1048576.0);
    std::fflush(stdout);

    const std::string tmp_path = out_path + ".tmp";
    std::ofstream fout(tmp_path, std::ios::binary | std::ios::trunc);
    if (!fout) {
        std::fprintf(stderr, "Error: cannot open output '%s'\n", tmp_path.c_str());
        return 1;
    }

    write_exact(fout, "GGUF", 4);
    write_pod(fout, version);
    write_pod(fout, n_tensors);
    write_pod(fout, n_kv);
    for (const auto & kv : kvs) {
        write_str(fout, kv.key);
        write_pod(fout, kv.vtype);
        write_exact(fout, kv.raw_val.data(), kv.raw_val.size());
    }
    for (const auto & t : tensors) {
        write_str(fout, t.name);
        const uint32_t nd = static_cast<uint32_t>(t.dims.size());
        write_pod(fout, nd);
        for (uint64_t d : t.dims) {
            write_pod(fout, d);
        }
        write_pod(fout, t.new_type);
        write_pod(fout, t.new_offset);
    }

    const uint64_t out_hdr_end = static_cast<uint64_t>(fout.tellp());
    const uint64_t out_data_start = align_up(out_hdr_end, alignment);
    if (out_data_start > out_hdr_end) {
        std::vector<uint8_t> zeros(static_cast<size_t>(out_data_start - out_hdr_end), 0);
        write_exact(fout, zeros.data(), zeros.size());
    }

    std::vector<uint8_t> copy_buf(16 * 1024 * 1024);
    std::vector<uint8_t> quant_buf;
    std::vector<uint8_t> pad_zeros(static_cast<size_t>(alignment), 0);

    for (const auto & t : tensors) {
        const uint64_t target_pos = out_data_start + t.new_offset;
        const uint64_t cur_pos = static_cast<uint64_t>(fout.tellp());
        if (target_pos > cur_pos) {
            uint64_t pad = target_pos - cur_pos;
            while (pad > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(pad, pad_zeros.size()));
                write_exact(fout, pad_zeros.data(), chunk);
                pad -= chunk;
            }
        }

        if (t.requant) {
            double max_err = 0.0, rmse = 0.0;
            const auto ts = std::chrono::steady_clock::now();
            requantize_tensor(fin, t, dst_type, num_threads, quant_buf, max_err, rmse);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            write_exact(fout, quant_buf.data(), quant_buf.size());
            std::printf("  [requant] %-30s %s -> %s  %.2f MiB -> %.2f MiB  rmse=%.5f max_err=%.5f  (%.2fs)\n",
                        t.name.c_str(),
                        ggml_type_name(static_cast<enum ggml_type>(t.type)),
                        ggml_type_name(dst_type),
                        t.nbytes / 1048576.0,
                        t.new_nbytes / 1048576.0,
                        rmse, max_err, sec);
            std::fflush(stdout);
        } else {
            fin.seekg(static_cast<std::streamoff>(t.abs_offset), std::ios::beg);
            uint64_t rem = t.nbytes;
            while (rem > 0) {
                const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, copy_buf.size()));
                read_exact(fin, copy_buf.data(), chunk);
                write_exact(fout, copy_buf.data(), chunk);
                rem -= chunk;
            }
        }
    }

    fout.flush();
    if (!fout) {
        std::fprintf(stderr, "Error flushing output '%s'\n", tmp_path.c_str());
        return 1;
    }
    const uint64_t total_out_bytes = static_cast<uint64_t>(fout.tellp());
    fout.close();
    fin.close();

    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::perror("rename");
        return 1;
    }

    const double total_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Wrote %s: %.2f MiB (%.2f GiB) in %.2fs\n",
                out_path.c_str(),
                total_out_bytes / 1048576.0,
                total_out_bytes / (1024.0 * 1024.0 * 1024.0),
                total_sec);
    ggml_quantize_free();
    return 0;
}
