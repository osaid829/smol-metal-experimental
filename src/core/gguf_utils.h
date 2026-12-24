// Clean GGUF metadata utilities & lazy SSD row reader (token_embd + Qwen4 20.5B Engram/PLE table).
#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <utility>
#include <memory>
#include <algorithm>
#include <filesystem>

namespace smol {

struct TensorInfo {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint64_t    file_off = 0; // byte offset in GGUF file (shard-relative)
    size_t      nbytes = 0;
    size_t      row_bytes = 0;
    size_t      buf_off = 0;  // offset inside resident Metal buffer (if resident)
    bool        resident = false;
    int         shard_idx = 0; // which shard owns this tensor

    bool ok() const { return nbytes > 0; }
};

struct GGUFShard {
    gguf_context * ctx = nullptr;
    ggml_context * meta = nullptr;
    uint64_t       data_off = 0;
    int            fd_nocache = -1;
    int            fd_cached = -1;
    std::string    path;

    GGUFShard() = default;
    GGUFShard(const GGUFShard &) = delete;
    GGUFShard & operator=(const GGUFShard &) = delete;
    GGUFShard(GGUFShard && other) noexcept
        : ctx(std::exchange(other.ctx, nullptr)), meta(std::exchange(other.meta, nullptr)),
          data_off(other.data_off), fd_nocache(std::exchange(other.fd_nocache, -1)),
          fd_cached(std::exchange(other.fd_cached, -1)), path(std::move(other.path)) {}
    GGUFShard & operator=(GGUFShard &&) = delete;

    ~GGUFShard() {
        if (meta) ggml_free(meta);
        if (ctx)  gguf_free(ctx);
        if (fd_nocache >= 0) close(fd_nocache);
        if (fd_cached >= 0)  close(fd_cached);
    }

    bool open(const std::string & p, std::string & err) {
        path = p;
        gguf_init_params gp = { /*no_alloc=*/true, &meta };
        ctx = gguf_init_from_file(path.c_str(), gp);
        if (!ctx) { err = "failed to parse GGUF: " + path; return false; }
        data_off = gguf_get_data_offset(ctx);

        fd_nocache = ::open(path.c_str(), O_RDONLY);
        fd_cached  = ::open(path.c_str(), O_RDONLY);
        if (fd_nocache < 0 || fd_cached < 0) {
            err = "failed to open GGUF file descriptor: " + path;
            return false;
        }
#if defined(F_NOCACHE)
        fcntl(fd_nocache, F_NOCACHE, 1);
#endif
        return true;
    }

    int64_t n_tensors() const { return ctx ? gguf_get_n_tensors(ctx) : 0; }
    const char * tensor_name(int64_t i) const { return ctx ? gguf_get_tensor_name(ctx, i) : nullptr; }
    ggml_tensor * get_tensor(ggml_context * meta, int64_t i) const {
        const char * name = tensor_name(i);
        return name ? ggml_get_tensor(meta, name) : nullptr;
    }
    uint64_t tensor_offset(int64_t i) const { return ctx ? gguf_get_tensor_offset(ctx, i) : 0; }
};

struct GGUFFile {
    // Shard 0 is authoritative for model metadata (general.*, tokenizer.*, etc.)
    std::vector<GGUFShard> shards;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::string> shard_paths; // for backward compat / debugging

    ~GGUFFile() = default;

    // Open a single-file GGUF (backward compatible)
    bool open(const std::string & path, std::string & err) {
        shard_paths = {path};
        return open_shards(shard_paths, err);
    }

    // Open split GGUF: shard_paths[0] is metadata shard (authoritative)
    bool open_shards(const std::vector<std::string> & paths, std::string & err) {
        shards.clear();
        tensors.clear();
        shard_paths = paths;
        auto fail = [&]() {
            shards.clear();
            tensors.clear();
            shard_paths.clear();
            return false;
        };
        if (shard_paths.empty()) { err = "no shard paths provided"; return fail(); }
        shards.resize(shard_paths.size());

        // Phase 1: Open all shards
        for (size_t si = 0; si < shard_paths.size(); ++si) {
            if (!shards[si].open(shard_paths[si], err)) return fail();
        }

        // Phase 2: Validate shard indices are contiguous and complete
        for (size_t si = 0; si < shards.size(); ++si) {
            auto & shard = shards[si];

            const char * keys[] = {"split.shard_index", "split.shard_count", "split.no", "split.count"};
            for (int k = 0; k < 4; ++k) {
                const int64_t id = gguf_find_key(shard.ctx, keys[k]);
                if (id < 0) continue;
                int64_t value;
                switch (gguf_get_kv_type(shard.ctx, id)) {
                    case GGUF_TYPE_UINT16: value = gguf_get_val_u16(shard.ctx, id); break;
                    case GGUF_TYPE_INT16:  value = gguf_get_val_i16(shard.ctx, id); break;
                    case GGUF_TYPE_UINT32: value = gguf_get_val_u32(shard.ctx, id); break;
                    case GGUF_TYPE_INT32:  value = gguf_get_val_i32(shard.ctx, id); break;
                    default:
                        err = "invalid type for " + std::string(keys[k]);
                        return fail();
                }
                const int64_t expected = k % 2 == 0 ? static_cast<int64_t>(si) : static_cast<int64_t>(shards.size());
                if (value != expected) {
                    err = "shard metadata mismatch for " + std::string(keys[k]);
                    return fail();
                }
            }
        }

        // Phase 3: Build unified tensor index from all shards
        tensors.clear();
        tensors.reserve(8192);

        for (size_t si = 0; si < shards.size(); ++si) {
            auto & shard = shards[si];
            const int64_t nt = shard.n_tensors();
            for (int64_t i = 0; i < nt; ++i) {
                const char * name = shard.tensor_name(i);
                if (!name) continue;
                ggml_tensor * t = shard.get_tensor(shard.meta, i);
                if (!t) continue;

                TensorInfo ti;
                ti.name = name;
                ti.type = t->type;
                for (int d = 0; d < 4; ++d) ti.ne[d] = t->ne[d];
                ti.file_off  = shard.data_off + shard.tensor_offset(i);
                ti.nbytes    = ggml_nbytes(t);
                ti.row_bytes = ggml_row_size(t->type, t->ne[0]);
                ti.shard_idx = static_cast<int>(si);

                // Check for duplicate tensor names across shards
                auto it = tensors.find(ti.name);
                if (it != tensors.end()) {
                    err = "duplicate tensor '" + ti.name + "' found in shard " + std::to_string(si) +
                          " (already in shard " + std::to_string(it->second.shard_idx) + ")";
                    return fail();
                }
                tensors[ti.name] = ti;
            }
        }

        // Phase 4: Validate structural metadata consistency across shards
        // Shard 0 is authoritative; other shards must not contradict structural keys
        const GGUFShard * ms = meta_shard();
        if (ms && ms->ctx) {
            // Check for structural metadata keys that must be consistent
            const char * structural_keys[] = {
                "general.architecture",
                "general.quantization_version",
                "embedding_length",
                "block_count",
                "attention.head_count",
                "attention.head_count_kv",
                "expert_count",
                "expert_used_count",
                "hyper_connection.count",
                "ssm.conv_kernel",
                "ssm.inner_size",
                "ssm.state_size",
                "ssm.time_step_rank",
                "ssm.group_count",
                nullptr
            };
            for (int ki = 0; structural_keys[ki]; ++ki) {
                const char * key = structural_keys[ki];
                int64_t ms_kid = gguf_find_key(ms->ctx, key);
                if (ms_kid < 0) continue;
                std::string ms_val;
                if (gguf_get_kv_type(ms->ctx, ms_kid) == GGUF_TYPE_STRING) {
                    ms_val = gguf_get_val_str(ms->ctx, ms_kid);
                } else if (gguf_get_kv_type(ms->ctx, ms_kid) == GGUF_TYPE_UINT32) {
                    ms_val = std::to_string(gguf_get_val_u32(ms->ctx, ms_kid));
                } else if (gguf_get_kv_type(ms->ctx, ms_kid) == GGUF_TYPE_INT32) {
                    ms_val = std::to_string(gguf_get_val_i32(ms->ctx, ms_kid));
                }
                for (size_t si = 1; si < shards.size(); ++si) {
                    int64_t kid = gguf_find_key(shards[si].ctx, key);
                    if (kid >= 0) {
                        std::string shard_val;
                        if (gguf_get_kv_type(shards[si].ctx, kid) == GGUF_TYPE_STRING) {
                            shard_val = gguf_get_val_str(shards[si].ctx, kid);
                        } else if (gguf_get_kv_type(shards[si].ctx, kid) == GGUF_TYPE_UINT32) {
                            shard_val = std::to_string(gguf_get_val_u32(shards[si].ctx, kid));
                        } else if (gguf_get_kv_type(shards[si].ctx, kid) == GGUF_TYPE_INT32) {
                            shard_val = std::to_string(gguf_get_val_i32(shards[si].ctx, kid));
                        }
                        if (shard_val != ms_val) {
                            err = "metadata mismatch for '" + std::string(key) +
                                  "': shard 0 has '" + ms_val + "' but shard " + std::to_string(si) + " has '" + shard_val + "'";
                            return fail();
                        }
                    }
                }
            }
        }

        return true;
    }

    // Discover split GGUF shards from a base path
    // Supports patterns: model-00001-of-00003.gguf, model.part1.gguf, model-001.gguf
    static std::vector<std::string> discover_shards(const std::string & base_path) {
        std::vector<std::string> shards;

        // Extract filename from path to avoid matching dashes in directory names
        std::string filename = base_path;
        size_t slash_pos = filename.find_last_of("/\\");
        if (slash_pos != std::string::npos) {
            filename = filename.substr(slash_pos + 1);
        }

        // Check if it's already a shard pattern (contains -NNNNN-of-NNNNN)
        // Find the "-of-" pattern and then the preceding dash
        std::string base = filename;
        size_t of_pos = base.find("-of-");
        if (of_pos != std::string::npos) {
            // Find the dash before "-of-"
            size_t dash_pos = base.rfind('-', of_pos - 1);
            if (dash_pos != std::string::npos) {
                base = base.substr(0, dash_pos);
            }
        }

        // Remove .gguf extension if present
        if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0) {
            base.resize(base.size() - 5);
        }

        // Get directory path
        std::string dir = base_path;
        size_t last_slash = dir.find_last_of("/\\");
        if (last_slash != std::string::npos) {
            dir = dir.substr(0, last_slash + 1);
        } else {
            dir = "";
        }

        // Try common split patterns
        std::vector<std::string> patterns = {
            dir + base + "-%05d-of-%05d.gguf",  // llama.cpp style: model-00001-of-00003.gguf
            dir + base + ".part%d.gguf",         // model.part1.gguf
            dir + base + "-%03d.gguf",           // model-001.gguf
            dir + base + ".%d.gguf",             // model.1.gguf
        };

        for (const auto & pattern : patterns) {
            // Find max shard count by probing
            for (int max_shards = 1; max_shards <= 64; ++max_shards) {
                shards.clear();
                bool all_exist = true;
                for (int i = 1; i <= max_shards; ++i) {
                    char buf[512];
                    snprintf(buf, sizeof(buf), pattern.c_str(), i, max_shards);
                    std::string path = buf;
                    if (std::filesystem::exists(path)) {
                        shards.push_back(path);
                    } else {
                        all_exist = false;
                        break;
                    }
                }
                if (all_exist && !shards.empty()) {
                    return shards;
                }
            }
        }

        // Fallback: single file
        if (std::filesystem::exists(base_path)) {
            return {base_path};
        }
        return {};
    }

    int num_shards() const { return static_cast<int>(shards.size()); }
    bool is_split() const { return shards.size() > 1; }

    const TensorInfo * find(const std::string & name) const {
        auto it = tensors.find(name);
        return it != tensors.end() ? &it->second : nullptr;
    }

    // Get shard for a tensor
    const GGUFShard * get_shard(const TensorInfo & ti) const {
        if (ti.shard_idx >= 0 && ti.shard_idx < static_cast<int>(shards.size())) {
            return &shards[ti.shard_idx];
        }
        return nullptr;
    }
    const GGUFShard * get_shard(const std::string & name) const {
        const TensorInfo * ti = find(name);
        return ti ? get_shard(*ti) : nullptr;
    }
    const GGUFShard * get_shard(int idx) const {
        if (idx >= 0 && idx < static_cast<int>(shards.size())) return &shards[idx];
        return nullptr;
    }
    // Shard 0 is authoritative for metadata
    const GGUFShard * meta_shard() const { return shards.empty() ? nullptr : &shards[0]; }

    // Metadata access (always from shard 0)
    std::string get_str(const std::string & key, const std::string & def = "") const {
        const GGUFShard * ms = meta_shard();
        if (!ms || !ms->ctx) return def;
        int64_t id = gguf_find_key(ms->ctx, key.c_str());
        return id >= 0 ? std::string(gguf_get_val_str(ms->ctx, id)) : def;
    }

    uint32_t get_u32(const std::string & key, uint32_t def = 0) const {
        const GGUFShard * ms = meta_shard();
        if (!ms || !ms->ctx) return def;
        int64_t id = gguf_find_key(ms->ctx, key.c_str());
        if (id < 0) return def;
        switch (gguf_get_kv_type(ms->ctx, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(ms->ctx, id);
            case GGUF_TYPE_INT32:  return static_cast<uint32_t>(gguf_get_val_i32(ms->ctx, id));
            case GGUF_TYPE_UINT64: return static_cast<uint32_t>(gguf_get_val_u64(ms->ctx, id));
            default:               return def;
        }
    }

    float get_f32(const std::string & key, float def = 0.0f) const {
        const GGUFShard * ms = meta_shard();
        if (!ms || !ms->ctx) return def;
        int64_t id = gguf_find_key(ms->ctx, key.c_str());
        return id >= 0 ? gguf_get_val_f32(ms->ctx, id) : def;
    }

    std::vector<uint32_t> get_u32_arr(const std::string & key) const {
        std::vector<uint32_t> out;
        const GGUFShard * ms = meta_shard();
        if (!ms || !ms->ctx) return out;
        int64_t id = gguf_find_key(ms->ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ms->ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ms->ctx, id);
        const gguf_type et = gguf_get_arr_type(ms->ctx, id);
        const void * d = gguf_get_arr_data(ms->ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT32) {
            memcpy(out.data(), d, n * sizeof(uint32_t));
        } else if (et == GGUF_TYPE_INT32) {
            const int32_t * p = static_cast<const int32_t *>(d);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(p[i]);
        } else if (et == GGUF_TYPE_UINT64) {
            const uint64_t * p = static_cast<const uint64_t *>(d);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint32_t>(p[i]);
        }
        return out;
    }

    std::vector<uint64_t> get_u64_arr(const std::string & key) const {
        std::vector<uint64_t> out;
        const GGUFShard * ms = meta_shard();
        if (!ms || !ms->ctx) return out;
        int64_t id = gguf_find_key(ms->ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ms->ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ms->ctx, id);
        const gguf_type et = gguf_get_arr_type(ms->ctx, id);
        const void * d = gguf_get_arr_data(ms->ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT64) {
            memcpy(out.data(), d, n * sizeof(uint64_t));
        } else if (et == GGUF_TYPE_INT64) {
            const int64_t * p = static_cast<const int64_t *>(d);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(p[i]);
        } else if (et == GGUF_TYPE_UINT32) {
            const uint32_t * p = static_cast<const uint32_t *>(d);
            for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint64_t>(p[i]);
        }
        return out;
    }

    // Overflow-safe bounds check for tensor reads
    static bool check_bounds(const TensorInfo & ti, int64_t row, int n_rows, uint64_t * out_off, size_t * out_len) {
        if (row < 0 || row >= ti.ne[1]) return false;
        if (n_rows <= 0) return false;
        if (row + n_rows > ti.ne[1]) return false;

        // Check overflow: row * row_bytes + n_rows * row_bytes
        const uint64_t rb = ti.row_bytes;
        const uint64_t row_u = static_cast<uint64_t>(row);
        const uint64_t n_rows_u = static_cast<uint64_t>(n_rows);

        if (row_u > UINT64_MAX / rb) return false;
        const uint64_t base_off = row_u * rb;
        if (n_rows_u > UINT64_MAX / rb) return false;
        const uint64_t total_bytes = n_rows_u * rb;
        if (base_off > UINT64_MAX - total_bytes) return false;
        if (base_off + total_bytes > ti.nbytes) return false;

        if (out_off) *out_off = ti.file_off + base_off;
        if (out_len) *out_len = static_cast<size_t>(total_bytes);
        return true;
    }

    // Lazy SSD row reader + dequantizer to FP32 (for token_embd and Qwen4's 20.5B Engram/PLE table!)
    bool read_rows_f32(const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                       float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw(rb);
        const auto to_f = ggml_get_type_traits(ti.type)->to_float;

        const GGUFShard * shard = get_shard(ti);
        if (!shard) return false;
        int fd = shard->fd_cached;

        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            const off_t off = static_cast<off_t>(ti.file_off + static_cast<uint64_t>(r) * rb);
            if (pread(fd, raw.data(), rb, off) != static_cast<ssize_t>(rb)) return false;
            float * out = dst_f32 + static_cast<size_t>(i) * static_cast<size_t>(row_elems);
            if (ti.type == GGML_TYPE_F32) memcpy(out, raw.data(), rb);
            else if (to_f)                to_f(raw.data(), out, row_elems);
            else                          memset(out, 0, static_cast<size_t>(row_elems) * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
            if (bytes_out) *bytes_out += rb;
        }
        return true;
    }

    // Parallel lazy SSD row reader + dequantizer to FP32 (for Qwen4's 16-head Engram/PLE table!)
    template <typename PoolT>
    bool read_rows_f32_parallel(PoolT & pool, const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                                float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        if (n_rows <= 2) return read_rows_f32(ti, row_ids, n_rows, dst_f32, scale, bytes_out);

        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw(static_cast<size_t>(n_rows) * rb);
        std::vector<typename PoolT::Job> jobs;
        jobs.reserve(static_cast<size_t>(n_rows));

        const GGUFShard * shard = get_shard(ti);
        if (!shard) return false;
        int fd = shard->fd_cached;

        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            jobs.push_back({fd, ti.file_off + static_cast<uint64_t>(r) * rb, rb, raw.data() + static_cast<size_t>(i) * rb, nullptr});
        }
        if (!pool.run_all(jobs)) return false;

        const auto to_f = ggml_get_type_traits(ti.type)->to_float;
        for (int i = 0; i < n_rows; ++i) {
            const uint8_t * src = raw.data() + static_cast<size_t>(i) * rb;
            float * out = dst_f32 + static_cast<size_t>(i) * static_cast<size_t>(row_elems);
            if (ti.type == GGML_TYPE_F32) memcpy(out, src, rb);
            else if (to_f)                to_f(src, out, row_elems);
            else                          memset(out, 0, static_cast<size_t>(row_elems) * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
        }
        if (bytes_out) *bytes_out += static_cast<uint64_t>(n_rows) * rb;
        return true;
    }

    // Raw read from tensor's shard (for expert cache loading, etc.)
    // Returns bytes read, or 0 on failure
    size_t read_tensor_raw(const TensorInfo & ti, uint64_t offset, void * dst, size_t len) const {
        if (offset + len > ti.nbytes) return 0;
        const GGUFShard * shard = get_shard(ti);
        if (!shard) return 0;
        const off_t off = static_cast<off_t>(ti.file_off + offset);
        const ssize_t r = pread(shard->fd_nocache, dst, len, off);
        return r == static_cast<ssize_t>(len) ? len : 0;
    }

    // Read contiguous expert data from its shard(s) (gate+up+down)
    bool read_expert_contiguous(const TensorInfo & ti_gu, const TensorInfo * ti_up,
                                const TensorInfo & ti_dn, int expert_idx,
                                uint8_t * gu_dst, uint8_t * up_dst, uint8_t * dn_dst) const {
        const size_t gu_bytes = ti_gu.nbytes / ti_gu.ne[1];
        const size_t dn_bytes = ti_dn.nbytes / ti_dn.ne[1];
        const size_t up_bytes = ti_up ? (ti_up->nbytes / ti_up->ne[1]) : 0;

        const uint64_t gu_off = ti_gu.file_off + static_cast<uint64_t>(expert_idx) * gu_bytes;
        const uint64_t dn_off = ti_dn.file_off + static_cast<uint64_t>(expert_idx) * dn_bytes;

        const GGUFShard * shard_gu = get_shard(ti_gu);
        const GGUFShard * shard_dn = get_shard(ti_dn);
        if (!shard_gu || !shard_dn) return false;

        if (pread(shard_gu->fd_nocache, gu_dst, gu_bytes, static_cast<off_t>(gu_off)) != static_cast<ssize_t>(gu_bytes)) return false;
        if (pread(shard_dn->fd_nocache, dn_dst, dn_bytes, static_cast<off_t>(dn_off)) != static_cast<ssize_t>(dn_bytes)) return false;

        if (ti_up) {
            const uint64_t up_off = ti_up->file_off + static_cast<uint64_t>(expert_idx) * up_bytes;
            const GGUFShard * shard_up = get_shard(*ti_up);
            if (!shard_up) return false;
            if (pread(shard_up->fd_nocache, up_dst, up_bytes, static_cast<off_t>(up_off)) != static_cast<ssize_t>(up_bytes)) return false;
        }
        return true;
    }
};

} // namespace smol