// Generalized RAM + SSD MoE Expert Cache for Apple Silicon (Metal + MTLIOCommandQueue + Aged-LFU).
// Supports any number of layers, any expert count (e.g. 128 or 256), and mixed quant groups.
#pragma once

#include "core/metal_runtime.h"
#include "core/gguf_utils.h"
#include "smol/engine.h"
#include "smol/q4pack.h"

#include <dispatch/dispatch.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace smol {

struct ExpertLayerDesc {
    int       group = 0;
    uint64_t  gu_off = 0, dn_off = 0; // or gate_off/up_off if split
    uint64_t  up_off = 0;             // non-zero if ffn_gate_exps & ffn_up_exps are separate tensors
    size_t    gu_bytes = 0, up_bytes = 0, dn_bytes = 0;
    ggml_type gu_type = GGML_TYPE_Q4_K;
    ggml_type up_type = GGML_TYPE_Q4_K;
    ggml_type dn_type = GGML_TYPE_Q4_K;
    // Shard indices for split GGUF support
    int       gu_shard = 0;
    int       up_shard = 0;
    int       dn_shard = 0;
};

struct ExpertGroup {
    ggml_type gu_type = GGML_TYPE_Q4_K;
    ggml_type up_type = GGML_TYPE_Q4_K;
    ggml_type dn_type = GGML_TYPE_Q4_K;
    bool      split_gu = false;       // true when gate & up are separate tensors
    size_t    gu_bytes = 0, up_bytes = 0, dn_bytes = 0, stride = 0;
    int       n_slots = 0;

    id<MTLBuffer> gu_bank = nil;      // [n_slots * gu_bytes]
    id<MTLBuffer> up_bank = nil;      // [n_slots * up_bytes] if split_gu
    id<MTLBuffer> dn_bank = nil;      // [n_slots * dn_bytes]

    std::unordered_map<int64_t, int> slot_of; // key = layer * n_experts + ex -> slot
    std::vector<int64_t>             key_of;
    std::unique_ptr<std::atomic<int>[]> pending;
    std::list<int>                   lru;
    std::vector<std::list<int>::iterator> pos;
    std::vector<float>               lfu_score;
    int                              next_run = 0;
};

class ExpertCache {
public:
    int n_layers = 0;
    int n_experts = 0;
    std::vector<ExpertLayerDesc> layers;
    std::vector<ExpertGroup>     groups;
    id<MTLBuffer>                slot_map = nil; // [n_layers * n_experts] int32_t (>=0 slot, -1 SSD)

    // Optional contiguous popularity-sorted .q4pack sidecar (1-read misses + sequential startup pre-warm!)
    int                          pack_fd = -1;
    Q4PackHeader                 pack_hdr{};
    std::vector<Q4PackLayerMeta> pack_meta;
    std::vector<int32_t>         pack_rank; // [n_layers * n_experts] -> 0..count-1 or -1
    std::vector<int32_t>         pack_r2e;  // [n_layers * n_experts] -> expert id
    std::vector<float>           pack_mass; // [n_layers * n_experts]

    // Per-shard file descriptors for split GGUF (parallel shard reads)
    std::vector<int>             shard_fd_nocache;
    std::vector<int>             shard_fd_cached;
    int                          num_shards = 1;

    // MTLIO per shard (set via set_io_shards)
    std::vector<MTLIOShard *> io_shards;

    ~ExpertCache() {
        if (pack_fd >= 0) { close(pack_fd); pack_fd = -1; }
    }

    int32_t * slot_map_ptr() const { return slot_map ? (int32_t *) slot_map.contents : nullptr; }

    // Configure shard file descriptors for split GGUF
    void set_shard_fds(const std::vector<int> & fd_nocache, const std::vector<int> & fd_cached) {
        shard_fd_nocache = fd_nocache;
        shard_fd_cached = fd_cached;
        num_shards = static_cast<int>(fd_nocache.size());
    }

    // Configure MTLIO shards for async I/O
    void set_io_shards(const std::vector<MTLIOShard *> & shards) {
        io_shards = shards;
    }

    bool attach_pack(const std::string & path, bool verbose) {
        int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
#if defined(__APPLE__)
        fcntl(fd, F_NOCACHE, 1);
#endif
        Q4PackHeader hdr{};
        if (pread(fd, &hdr, sizeof(hdr), 0) != static_cast<ssize_t>(sizeof(hdr)) ||
            memcmp(hdr.magic, Q4PACK_MAGIC, 4) != 0 || hdr.version != Q4PACK_VERSION ||
            static_cast<int>(hdr.n_layers) != n_layers || static_cast<int>(hdr.n_experts) != n_experts) {
            close(fd);
            return false;
        }
        std::vector<Q4PackLayerMeta> meta(n_layers);
        std::vector<int32_t> rank(static_cast<size_t>(n_layers) * n_experts);
        std::vector<int32_t> r2e(static_cast<size_t>(n_layers) * n_experts);
        std::vector<float>   mass(static_cast<size_t>(n_layers) * n_experts);
        off_t off = static_cast<off_t>(sizeof(hdr));
        auto rd = [&](void * dst, size_t n) -> bool {
            if (pread(fd, dst, n, off) != static_cast<ssize_t>(n)) return false;
            off += static_cast<off_t>(n);
            return true;
        };
        if (!rd(meta.data(), meta.size() * sizeof(Q4PackLayerMeta)) ||
            !rd(rank.data(), rank.size() * sizeof(int32_t)) ||
            !rd(r2e.data(),  r2e.size()  * sizeof(int32_t)) ||
            !rd(mass.data(), mass.size() * sizeof(float))) {
            close(fd);
            return false;
        }
        // Validate per-layer byte sizes & types match GGUF
        for (int il = 0; il < n_layers; ++il) {
            if (meta[il].count == 0) continue;
            const auto & d = layers[il];
            if (meta[il].gu_bytes != d.gu_bytes || meta[il].up_bytes != d.up_bytes ||
                meta[il].dn_bytes != d.dn_bytes || static_cast<ggml_type>(meta[il].gu_type) != d.gu_type ||
                static_cast<ggml_type>(meta[il].dn_type) != d.dn_type) {
                close(fd);
                return false;
            }
        }
        // For split checkpoints, q4pack reuse is disabled unless explicitly verified
        // (q4pack is built from a specific single-file GGUF; shard offsets differ)
        if (num_shards > 1) {
            if (verbose) {
                fprintf(stderr, "smol: .q4pack sidecar ignored for split GGUF (shard layout differs)\n");
            }
            close(fd);
            return false;
        }
        if (pack_fd >= 0) close(pack_fd);
        pack_fd   = fd;
        pack_hdr  = hdr;
        pack_meta = std::move(meta);
        pack_rank = std::move(rank);
        pack_r2e  = std::move(r2e);
        pack_mass = std::move(mass);
        if (verbose) {
            fprintf(stderr, "smol: attached contiguous .q4pack %s (top-%u/%d experts/layer)\n",
                    path.c_str(), pack_hdr.n_packed_max, n_experts);
        }
        return true;
    }

    // Sequential multi-MB burst pre-warming directly from .q4pack (2.5-3x faster cold start, <=32 MiB staging!)
    bool warm_from_pack(int warm_pct, bool verbose) {
        if (pack_fd < 0 || pack_mass.empty()) return false;
        const double tw0 = now_s();
        const int pct_use = std::clamp(warm_pct, 10, 98);
        std::vector<int> layer_take(n_layers, 0);
        for (size_t g = 0; g < groups.size(); ++g) {
            const int n_slots = groups[g].n_slots;
            std::vector<std::pair<float, std::pair<int, int>>> cands;
            for (int il = 0; il < n_layers; ++il) {
                if (layers[il].group != static_cast<int>(g) || pack_meta[il].count == 0) continue;
                float lsum = 0.0f;
                for (int e = 0; e < n_experts; ++e) lsum += pack_mass[static_cast<size_t>(il) * n_experts + e];
                const float inv = lsum > 0.0f ? (1.0f / lsum) : 1.0f;
                for (uint32_t r = 0; r < pack_meta[il].count; ++r) {
                    const int ex = pack_r2e[static_cast<size_t>(il) * n_experts + r];
                    cands.push_back({pack_mass[static_cast<size_t>(il) * n_experts + ex] * inv, {il, static_cast<int>(r)}});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            const int take = std::min(static_cast<int>(cands.size()), std::max(1, (n_slots * pct_use) / 100));
            for (int i = 0; i < take; ++i) {
                const int il = cands[i].second.first;
                const int r  = cands[i].second.second;
                if (r + 1 > layer_take[il]) layer_take[il] = r + 1;
            }
        }

        // Pre-assign contiguous cache slots per layer
        struct WarmLayerJob { int il; int count; std::vector<int> slots; };
        std::vector<WarmLayerJob> wjobs;
        int32_t * smp = slot_map_ptr();
        size_t total_warm = 0;
        size_t total_bytes = 0;
        for (int il = 0; il < n_layers; ++il) {
            const int cnt = std::min(layer_take[il], static_cast<int>(pack_meta[il].count));
            if (cnt <= 0) continue;
            auto & gr = groups[layers[il].group];
            WarmLayerJob wj;
            wj.il = il; wj.count = cnt; wj.slots.resize(cnt);
            for (int r = 0; r < cnt; ++r) {
                const int ex = pack_r2e[static_cast<size_t>(il) * n_experts + r];
                const int64_t key = static_cast<int64_t>(il) * n_experts + ex;
                const int vic = gr.lru.front();
                if (gr.key_of[vic] >= 0) {
                    gr.slot_of.erase(gr.key_of[vic]);
                    if (smp) smp[gr.key_of[vic]] = -1;
                }
                gr.key_of[vic] = key;
                gr.slot_of[key] = vic;
                if (smp) smp[key] = vic;
                gr.lfu_score[vic] = 0.25f;
                gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
                wj.slots[r] = vic;
            }
            total_warm  += static_cast<size_t>(cnt);
            total_bytes += static_cast<size_t>(cnt) * gr.stride;
            wjobs.push_back(std::move(wj));
        }

        // Sequential 16-expert (~10.5 MiB) burst reads across 2 concurrent threads -> full NVMe bandwidth, ~21 MiB peak RAM!
        const int fd = pack_fd;
        dispatch_apply(2, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            std::vector<uint8_t> stage;
            for (size_t wi = tid; wi < wjobs.size(); wi += 2) {
                const auto & wj = wjobs[wi];
                const auto & m  = pack_meta[wj.il];
                const auto & gr = groups[layers[wj.il].group];
                const size_t stride = gr.stride;
                const int chunk = 16;
                stage.resize(static_cast<size_t>(chunk) * stride);
                for (int r0 = 0; r0 < wj.count; r0 += chunk) {
                    const int n = std::min(chunk, wj.count - r0);
                    const size_t nbytes = static_cast<size_t>(n) * stride;
                    const off_t foff = static_cast<off_t>(m.data_off + static_cast<uint64_t>(r0) * stride);
                    if (pread(fd, stage.data(), nbytes, foff) != static_cast<ssize_t>(nbytes)) continue;
                    for (int j = 0; j < n; ++j) {
                        const int sl = wj.slots[r0 + j];
                        const uint8_t * p = stage.data() + static_cast<size_t>(j) * stride;
                        memcpy(static_cast<uint8_t *>(gr.gu_bank.contents) + static_cast<size_t>(sl) * gr.gu_bytes, p, gr.gu_bytes);
                        p += gr.gu_bytes;
                        if (gr.split_gu) {
                            memcpy(static_cast<uint8_t *>(gr.up_bank.contents) + static_cast<size_t>(sl) * gr.up_bytes, p, gr.up_bytes);
                            p += gr.up_bytes;
                        }
                        memcpy(static_cast<uint8_t *>(gr.dn_bank.contents) + static_cast<size_t>(sl) * gr.dn_bytes, p, gr.dn_bytes);
                    }
                }
            }
        });

        if (verbose) {
            const double dt = now_s() - tw0;
            fprintf(stderr, "smol: sequentially pre-warmed %zu experts from .q4pack in %.2f s (%.1f MiB, %.0f MiB/s)\n",
                    total_warm, dt, total_bytes / 1048576.0, (total_bytes / 1048576.0) / std::max(dt, 1e-6));
        }
        return true;
    }

    // Read a single expert from .q4pack (1 contiguous pread) if present; returns false if caller should fall back to GGUF.
    bool read_expert_from_pack(int il, int ex, uint8_t * gu_dst, uint8_t * up_dst, uint8_t * dn_dst) const {
        if (pack_fd < 0) return false;
        const int32_t r = pack_rank[static_cast<size_t>(il) * n_experts + ex];
        if (r < 0) return false;
        const auto & m = pack_meta[il];
        const size_t stride = static_cast<size_t>(m.gu_bytes + m.up_bytes + m.dn_bytes);
        std::vector<uint8_t> tmp(stride);
        const off_t foff = static_cast<off_t>(m.data_off + static_cast<uint64_t>(r) * stride);
        if (pread(pack_fd, tmp.data(), stride, foff) != static_cast<ssize_t>(stride)) return false;
        const uint8_t * p = tmp.data();
        memcpy(gu_dst, p, static_cast<size_t>(m.gu_bytes)); p += m.gu_bytes;
        if (m.split_gu && up_dst) { memcpy(up_dst, p, static_cast<size_t>(m.up_bytes)); p += m.up_bytes; }
        memcpy(dn_dst, p, static_cast<size_t>(m.dn_bytes));
        return true;
    }

    bool init(MetalRuntime & rt, int n_l, int n_e, const std::vector<ExpertLayerDesc> & descs,
              size_t cache_mib, bool verbose, std::string & err) {
        n_layers = n_l;
        n_experts = n_e;
        layers = descs;
        slot_map = rt.buf(static_cast<size_t>(n_layers) * static_cast<size_t>(n_experts) * sizeof(int32_t));
        if (!slot_map) { err = "failed to allocate GPU slot_map"; return false; }
        int32_t * smp = static_cast<int32_t *>(slot_map.contents);
        for (int i = 0; i < n_layers * n_experts; ++i) smp[i] = -1;

        // Group layers with identical (gu_type, dn_type, gu_bytes, up_bytes, dn_bytes)
        std::vector<int> layer_counts;
        for (int il = 0; il < n_layers; ++il) {
            auto & d = layers[il];
            int found = -1;
            for (size_t g = 0; g < groups.size(); ++g) {
                if (groups[g].gu_type == d.gu_type && groups[g].up_type == d.up_type && groups[g].dn_type == d.dn_type &&
                    groups[g].gu_bytes == d.gu_bytes && groups[g].up_bytes == d.up_bytes &&
                    groups[g].dn_bytes == d.dn_bytes) {
                    found = static_cast<int>(g);
                    break;
                }
            }
            if (found < 0) {
                ExpertGroup gr;
                gr.gu_type  = d.gu_type;
                gr.up_type  = d.up_type;
                gr.dn_type  = d.dn_type;
                gr.split_gu = (d.up_bytes > 0);
                gr.gu_bytes = d.gu_bytes;
                gr.up_bytes = d.up_bytes;
                gr.dn_bytes = d.dn_bytes;
                gr.stride   = d.gu_bytes + d.up_bytes + d.dn_bytes;
                found = static_cast<int>(groups.size());
                groups.push_back(std::move(gr));
                layer_counts.push_back(0);
            }
            d.group = found;
            layer_counts[found]++;
        }

        const size_t budget = cache_mib << 20;
        size_t total_model_exp = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            total_model_exp += static_cast<size_t>(layer_counts[g]) * static_cast<size_t>(n_experts) * groups[g].stride;
        }

        size_t used = 0;
        for (size_t g = 0; g < groups.size(); ++g) {
            auto & gr = groups[g];
            const size_t full_bytes = static_cast<size_t>(layer_counts[g]) * static_cast<size_t>(n_experts) * gr.stride;
            const double share = total_model_exp > 0 ? static_cast<double>(full_bytes) / static_cast<double>(total_model_exp) : 1.0;
            const size_t g_budget = std::min(full_bytes, static_cast<size_t>(static_cast<double>(budget) * share));
            gr.n_slots = std::max(std::min(n_experts, 32), static_cast<int>(g_budget / std::max<size_t>(1, gr.stride)));
            gr.n_slots = std::min(gr.n_slots, layer_counts[g] * n_experts);

            // Only mlock expert cache when small (<=2048 MiB); on 8 GB Macs wiring >3.5 GB triggers swap throttling!
            const bool pin_exp = (cache_mib <= 2048);
            gr.gu_bank = rt.buf_vm(static_cast<size_t>(gr.n_slots) * gr.gu_bytes, pin_exp);
            if (gr.split_gu) gr.up_bank = rt.buf_vm(static_cast<size_t>(gr.n_slots) * gr.up_bytes, pin_exp);
            gr.dn_bank = rt.buf_vm(static_cast<size_t>(gr.n_slots) * gr.dn_bytes, pin_exp);
            if (!gr.gu_bank || !gr.dn_bank || (gr.split_gu && !gr.up_bank)) {
                err = "failed to allocate Metal expert cache banks";
                return false;
            }
            gr.key_of.assign(gr.n_slots, -1);
            gr.pending.reset(new std::atomic<int>[gr.n_slots]);
            for (int s = 0; s < gr.n_slots; ++s) gr.pending[s] = 0;
            gr.pos.resize(gr.n_slots);
            gr.lfu_score.assign(gr.n_slots, 0.0f);
            for (int s = 0; s < gr.n_slots; ++s) gr.pos[s] = gr.lru.insert(gr.lru.end(), s);
            used += static_cast<size_t>(gr.n_slots) * gr.stride;

            if (verbose) {
                fprintf(stderr, "smol: expert group %zu (%s+%s, %d layers): %d/%d slots (%.1f MiB)\n",
                        g, ggml_type_name(gr.gu_type), ggml_type_name(gr.dn_type),
                        layer_counts[g], gr.n_slots, layer_counts[g] * n_experts,
                        static_cast<double>(gr.n_slots) * gr.stride / 1048576.0);
            }
        }
        if (verbose) {
            fprintf(stderr, "smol: total expert cache %.1f MiB / %.1f MiB on disk\n",
                    used / 1048576.0, total_model_exp / 1048576.0);
        }
        return true;
    }

    // Fetch experts ex[0..n) for layer il into RAM banks.
    // All reads are completed synchronously and validated before cache mappings are published.
    // If all cache slots are in use, remaining experts get slot -1 (never overwrite a pinned slot).
    void fetch(MetalRuntime & rt, IOPool & io, int il,
               const int * ex, int n, int32_t * slots, Stats & st,
               uint64_t * out_io_ev = nullptr, id<MTLIOCommandBuffer> * out_iocb = nullptr) {
        if (out_io_ev) *out_io_ev = 0;
        if (out_iocb)  *out_iocb  = nil;
        if (n <= 0) return;

        const auto & d = layers[il];
        auto & gr = groups[d.group];
        std::vector<char> pinned(gr.n_slots, 0);
        std::vector<int> miss;
        for (int i = 0; i < n; ++i) {
            const int64_t key = static_cast<int64_t>(il) * n_experts + ex[i];
            auto it = gr.slot_of.find(key);
            if (it != gr.slot_of.end()) {
                slots[i] = it->second;
                pinned[slots[i]] = 1;
                gr.lfu_score[slots[i]] = gr.lfu_score[slots[i]] * 0.995f + 1.0f;
                gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[slots[i]]);
                st.hits++;
            } else {
                slots[i] = -1;
                miss.push_back(i);
            }
        }
        if (miss.empty()) return;

        struct Pending { int idx; int vic; int64_t key; };
        std::vector<Pending> pending;
        pending.reserve(miss.size());
        std::vector<std::pair<int, int>> dups; // (slots index, pending index)
        std::unordered_map<int64_t, int> pending_of_key;
        int32_t * smp = slot_map_ptr();

        for (int idx : miss) {
            const int64_t key = static_cast<int64_t>(il) * n_experts + ex[idx];
            auto pit = pending_of_key.find(key);
            if (pit != pending_of_key.end()) {
                dups.push_back({idx, pit->second});
                continue;
            }
            // Pick victim: lowest Aged-LFU among unpinned slots (fast scan of LRU front 32 entries)
            int vic = -1;
            float best_sc = 1e30f;
            int scanned = 0;
            for (int s : gr.lru) {
                if (pinned[s]) continue;
                if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
                if (++scanned >= 32) break;
            }
            if (vic < 0) {
                for (int s : gr.lru) if (!pinned[s]) { vic = s; break; }
            }
            if (vic < 0) {
                // Cache capacity exhausted: leave this expert unmapped rather than clobbering a pinned slot.
                slots[idx] = -1;
                continue;
            }
            // Invalidate the old mapping immediately; the slot is not published again until the read succeeds.
            if (gr.key_of[vic] >= 0) {
                const int64_t old_key = gr.key_of[vic];
                gr.slot_of.erase(old_key);
                if (smp) smp[old_key] = -1;
                gr.key_of[vic] = -1;
            }
            pinned[vic] = 1;
            pending_of_key[key] = static_cast<int>(pending.size());
            pending.push_back({idx, vic, key});
            st.misses++;
        }
        if (pending.empty()) return;

        std::vector<char> pending_failed(pending.size(), 0);
        struct Op { uint64_t off; size_t len; id<MTLBuffer> buf; size_t dst_off; int shard_idx; int owner; };
        std::vector<Op> ops;
        struct PackJob { int owner; uint64_t off; size_t stride; int vic; };
        std::vector<PackJob> pjobs;

        for (size_t pi = 0; pi < pending.size(); ++pi) {
            const auto & p = pending[pi];
            const int exi = ex[p.idx];
            const int64_t key64 = static_cast<int64_t>(il) * n_experts + exi;
            const int32_t pr = (pack_fd >= 0) ? pack_rank[key64] : -1;
            if (pr >= 0) {
                pjobs.push_back({static_cast<int>(pi),
                                 pack_meta[il].data_off + static_cast<uint64_t>(pr) * gr.stride,
                                 gr.stride, p.vic});
                continue;
            }
            ops.push_back({d.gu_off + static_cast<uint64_t>(exi) * d.gu_bytes, d.gu_bytes,
                           gr.gu_bank, static_cast<size_t>(p.vic) * gr.gu_bytes, d.gu_shard, static_cast<int>(pi)});
            if (gr.split_gu) {
                ops.push_back({d.up_off + static_cast<uint64_t>(exi) * d.up_bytes, d.up_bytes,
                               gr.up_bank, static_cast<size_t>(p.vic) * gr.up_bytes, d.up_shard, static_cast<int>(pi)});
            }
            ops.push_back({d.dn_off + static_cast<uint64_t>(exi) * d.dn_bytes, d.dn_bytes,
                           gr.dn_bank, static_cast<size_t>(p.vic) * gr.dn_bytes, d.dn_shard, static_cast<int>(pi)});
        }

        const double t0 = now_s();
        if (!pjobs.empty()) {
            std::sort(pjobs.begin(), pjobs.end(), [](const PackJob & a, const PackJob & b) { return a.off < b.off; });
            const int fd = pack_fd;
            const size_t nt = std::min<size_t>(4, pjobs.size());
            std::vector<int> pfail(pjobs.size(), 0);
            int * pfail_data = pfail.data();
            dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
                std::vector<uint8_t> tmp(gr.stride);
                for (size_t i = tid; i < pjobs.size(); i += nt) {
                    const auto & pj = pjobs[i];
                    if (pread(fd, tmp.data(), pj.stride, static_cast<off_t>(pj.off)) != static_cast<ssize_t>(pj.stride)) {
                        pfail_data[i] = 1;
                        continue;
                    }
                    const uint8_t * q = tmp.data();
                    memcpy(static_cast<uint8_t *>(gr.gu_bank.contents) + static_cast<size_t>(pj.vic) * gr.gu_bytes, q, gr.gu_bytes); q += gr.gu_bytes;
                    if (gr.split_gu) {
                        memcpy(static_cast<uint8_t *>(gr.up_bank.contents) + static_cast<size_t>(pj.vic) * gr.up_bytes, q, gr.up_bytes); q += gr.up_bytes;
                    }
                    memcpy(static_cast<uint8_t *>(gr.dn_bank.contents) + static_cast<size_t>(pj.vic) * gr.dn_bytes, q, gr.dn_bytes);
                }
            });
            for (size_t i = 0; i < pjobs.size(); ++i) {
                if (pfail[i]) pending_failed[pjobs[i].owner] = 1;
            }
        }

        static const int pf_io_mode = getenv("SMOL_PF_IO") ? atoi(getenv("SMOL_PF_IO")) : 0;
        const bool try_mtlio = rt.use_mtlio && (static_cast<int>(pending.size()) <= 8 || pf_io_mode == 1);
        std::map<int, std::vector<Op>> mtlio_by_shard;
        std::vector<Op> pread_ops;
        for (const auto & op : ops) {
            MTLIOShard * sio = nullptr;
            if (try_mtlio && op.shard_idx >= 0 && op.shard_idx < static_cast<int>(io_shards.size())) {
                sio = io_shards[op.shard_idx];
            }
            if (sio && sio->io_queue && sio->io_file) {
                mtlio_by_shard[op.shard_idx].push_back(op);
            } else {
                pread_ops.push_back(op);
            }
        }

        if (!mtlio_by_shard.empty()) {
            if (@available(macOS 13.0, *)) {
                for (auto & [shard_idx, shard_ops] : mtlio_by_shard) {
                    MTLIOShard * shard_io = io_shards[shard_idx];
                    std::sort(shard_ops.begin(), shard_ops.end(), [](const Op & a, const Op & b) { return a.off < b.off; });
                    id<MTLIOCommandBuffer> iocb = [shard_io->io_queue commandBuffer];
                    bool ok = (iocb != nil);
                    if (ok) {
                        for (const auto & op : shard_ops) {
                            [iocb loadBuffer:op.buf offset:op.dst_off size:op.len
                                sourceHandle:shard_io->io_file sourceHandleOffset:op.off];
                        }
                        [iocb commit];
                        [iocb waitUntilCompleted];
                        if (iocb.status != MTLIOStatusComplete || iocb.error != nil) ok = false;
                    }
                    if (!ok) {
                        for (const auto & op : shard_ops) pending_failed[op.owner] = 1;
                    }
                }
            } else {
                for (auto & [shard_idx, shard_ops] : mtlio_by_shard) {
                    for (const auto & op : shard_ops) pread_ops.push_back(op);
                }
            }
        }

        if (!pread_ops.empty()) {
            std::sort(pread_ops.begin(), pread_ops.end(), [](const Op & a, const Op & b) { return a.off < b.off; });
            std::vector<IOPool::Job> jobs;
            std::vector<int> job_owner;
            jobs.reserve(pread_ops.size());
            job_owner.reserve(pread_ops.size());
            for (const auto & op : pread_ops) {
                int fd = -1;
                if (op.shard_idx >= 0 && op.shard_idx < num_shards &&
                    op.shard_idx < static_cast<int>(shard_fd_nocache.size())) {
                    fd = shard_fd_nocache[op.shard_idx];
                } else if (!shard_fd_nocache.empty()) {
                    fd = shard_fd_nocache[0];
                }
                if (fd < 0) { pending_failed[op.owner] = 1; continue; }
                jobs.push_back({fd, op.off, op.len, static_cast<uint8_t *>(op.buf.contents) + op.dst_off, nullptr, nullptr});
                job_owner.push_back(op.owner);
            }
            if (!jobs.empty()) {
                std::vector<int> jfail(jobs.size(), 0);
                for (size_t i = 0; i < jobs.size(); ++i) jobs[i].failed_flag = &jfail[i];
                io.run_all(jobs);
                for (size_t i = 0; i < jobs.size(); ++i) {
                    if (jfail[i]) pending_failed[job_owner[i]] = 1;
                }
            }
        }

        // Publish mappings only for experts whose reads completed successfully.
        for (size_t pi = 0; pi < pending.size(); ++pi) {
            const auto & p = pending[pi];
            if (pending_failed[pi]) {
                slots[p.idx] = -1;
                gr.key_of[p.vic] = -1;
                if (smp) smp[p.key] = -1;
                st.io_errors++;
                continue;
            }
            gr.key_of[p.vic] = p.key;
            gr.slot_of[p.key] = p.vic;
            if (smp) smp[p.key] = p.vic;
            gr.lfu_score[p.vic] = 1.0f;
            gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[p.vic]);
            slots[p.idx] = p.vic;
            st.bytes_read += gr.stride;
        }
        for (const auto & [idx, pi] : dups) slots[idx] = slots[pending[pi].idx];
        st.t_read += now_s() - t0;
    }

    // Fetch multiple (layer, expert) pairs across all layers in ONE sorted parallel NVMe burst!
    // Used by Speculative 1-CB Exact-Dominant Decode (SMOL_GPU_ROUTE=3) on dominant-miss retry.
    void fetch_multi(MetalRuntime & rt, IOPool & io,
                     const std::vector<std::pair<int, int>> & pairs, Stats & st) {
        if (pairs.empty()) return;
        std::vector<std::vector<char>> pinned(groups.size());
        for (size_t g = 0; g < groups.size(); ++g) pinned[g].assign(groups[g].n_slots, 0);
        std::vector<std::pair<int, int>> misses;
        misses.reserve(pairs.size());

        for (const auto & [il, ex] : pairs) {
            const auto & d = layers[il];
            auto & gr = groups[d.group];
            const int64_t key = static_cast<int64_t>(il) * n_experts + ex;
            auto it = gr.slot_of.find(key);
            if (it != gr.slot_of.end()) {
                pinned[d.group][it->second] = 1;
            } else {
                misses.push_back({il, ex});
            }
        }
        if (misses.empty()) return;
        std::sort(misses.begin(), misses.end());
        misses.erase(std::unique(misses.begin(), misses.end()), misses.end());

        struct Pending { int il; int ex; int vic; int64_t key; };
        std::vector<Pending> pending;
        pending.reserve(misses.size());
        int32_t * smp = slot_map_ptr();

        for (const auto & [il, ex] : misses) {
            const auto & d = layers[il];
            auto & gr = groups[d.group];
            auto & pin = pinned[d.group];
            const int64_t key = static_cast<int64_t>(il) * n_experts + ex;
            if (gr.slot_of.count(key)) continue;
            int vic = -1;
            float best_sc = 1e30f;
            int scanned = 0;
            for (int s : gr.lru) {
                if (pin[s]) continue;
                if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
                if (++scanned >= 32) break;
            }
            if (vic < 0) {
                for (int s : gr.lru) if (!pin[s]) { vic = s; break; }
            }
            if (vic < 0) continue; // capacity exhausted; do not clobber a pinned slot
            if (gr.key_of[vic] >= 0) {
                const int64_t old_key = gr.key_of[vic];
                gr.slot_of.erase(old_key);
                if (smp) smp[old_key] = -1;
                gr.key_of[vic] = -1;
            }
            pin[vic] = 1;
            pending.push_back({il, ex, vic, key});
            st.misses++;
        }
        if (pending.empty()) return;

        std::vector<char> pending_failed(pending.size(), 0);
        struct Op { uint64_t off; size_t len; id<MTLBuffer> buf; size_t dst_off; int shard_idx; int owner; };
        std::vector<Op> ops;
        for (size_t pi = 0; pi < pending.size(); ++pi) {
            const auto & p = pending[pi];
            const auto & d = layers[p.il];
            auto & gr = groups[d.group];
            ops.push_back({d.gu_off + static_cast<uint64_t>(p.ex) * d.gu_bytes, d.gu_bytes,
                           gr.gu_bank, static_cast<size_t>(p.vic) * gr.gu_bytes, d.gu_shard, static_cast<int>(pi)});
            if (gr.split_gu) {
                ops.push_back({d.up_off + static_cast<uint64_t>(p.ex) * d.up_bytes, d.up_bytes,
                               gr.up_bank, static_cast<size_t>(p.vic) * gr.up_bytes, d.up_shard, static_cast<int>(pi)});
            }
            ops.push_back({d.dn_off + static_cast<uint64_t>(p.ex) * d.dn_bytes, d.dn_bytes,
                           gr.dn_bank, static_cast<size_t>(p.vic) * gr.dn_bytes, d.dn_shard, static_cast<int>(pi)});
        }

        const double t0 = now_s();
        const bool try_mtlio = rt.use_mtlio && static_cast<int>(pending.size()) <= 8;
        std::map<int, std::vector<Op>> mtlio_by_shard;
        std::vector<Op> pread_ops;
        for (const auto & op : ops) {
            MTLIOShard * sio = nullptr;
            if (try_mtlio && op.shard_idx >= 0 && op.shard_idx < static_cast<int>(io_shards.size())) {
                sio = io_shards[op.shard_idx];
            }
            if (sio && sio->io_queue && sio->io_file) mtlio_by_shard[op.shard_idx].push_back(op);
            else pread_ops.push_back(op);
        }
        if (!mtlio_by_shard.empty()) {
            if (@available(macOS 13.0, *)) {
                for (auto & [shard_idx, shard_ops] : mtlio_by_shard) {
                    MTLIOShard * shard_io = io_shards[shard_idx];
                    std::sort(shard_ops.begin(), shard_ops.end(), [](const Op & a, const Op & b) { return a.off < b.off; });
                    id<MTLIOCommandBuffer> iocb = [shard_io->io_queue commandBuffer];
                    bool ok = (iocb != nil);
                    if (ok) {
                        for (const auto & op : shard_ops) {
                            [iocb loadBuffer:op.buf offset:op.dst_off size:op.len
                                sourceHandle:shard_io->io_file sourceHandleOffset:op.off];
                        }
                        [iocb commit];
                        [iocb waitUntilCompleted];
                        if (iocb.status != MTLIOStatusComplete || iocb.error != nil) ok = false;
                    }
                    if (!ok) for (const auto & op : shard_ops) pending_failed[op.owner] = 1;
                }
            } else {
                for (auto & [shard_idx, shard_ops] : mtlio_by_shard)
                    for (const auto & op : shard_ops) pread_ops.push_back(op);
            }
        }
        if (!pread_ops.empty()) {
            std::sort(pread_ops.begin(), pread_ops.end(), [](const Op & a, const Op & b) { return a.off < b.off; });
            std::vector<IOPool::Job> jobs;
            std::vector<int> job_owner;
            for (const auto & op : pread_ops) {
                int fd = -1;
                if (op.shard_idx >= 0 && op.shard_idx < num_shards &&
                    op.shard_idx < static_cast<int>(shard_fd_nocache.size())) {
                    fd = shard_fd_nocache[op.shard_idx];
                } else if (!shard_fd_nocache.empty()) {
                    fd = shard_fd_nocache[0];
                }
                if (fd < 0) { pending_failed[op.owner] = 1; continue; }
                jobs.push_back({fd, op.off, op.len, static_cast<uint8_t *>(op.buf.contents) + op.dst_off, nullptr, nullptr});
                job_owner.push_back(op.owner);
            }
            if (!jobs.empty()) {
                std::vector<int> jfail(jobs.size(), 0);
                for (size_t i = 0; i < jobs.size(); ++i) jobs[i].failed_flag = &jfail[i];
                io.run_all(jobs);
                for (size_t i = 0; i < jobs.size(); ++i) if (jfail[i]) pending_failed[job_owner[i]] = 1;
            }
        }

        for (size_t pi = 0; pi < pending.size(); ++pi) {
            const auto & p = pending[pi];
            auto & gr = groups[layers[p.il].group];
            if (pending_failed[pi]) {
                gr.key_of[p.vic] = -1;
                if (smp) smp[p.key] = -1;
                st.io_errors++;
                continue;
            }
            gr.key_of[p.vic] = p.key;
            gr.slot_of[p.key] = p.vic;
            if (smp) smp[p.key] = p.vic;
            gr.lfu_score[p.vic] = 1.0f;
            gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[p.vic]);
            st.bytes_read += gr.stride;
        }
        st.t_read += now_s() - t0;
    }

    // Update LFU/LRU for an expert hit recorded by GPU-side routing
    void touch_hit(int il, int ex) {
        auto & gr = groups[layers[il].group];
        const int64_t key = static_cast<int64_t>(il) * n_experts + ex;
        auto it = gr.slot_of.find(key);
        if (it == gr.slot_of.end()) return;
        const int s = it->second;
        gr.lfu_score[s] = gr.lfu_score[s] * 0.995f + 1.0f;
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[s]);
    }

    // Install a pre-read expert from CPU staging memory into an evicted cache slot (called while GPU is idle)
    void install_staged(int il, int ex, const uint8_t * gu_src, const uint8_t * up_src, const uint8_t * dn_src) {
        auto & gr = groups[layers[il].group];
        const int64_t key = static_cast<int64_t>(il) * n_experts + ex;
        if (gr.slot_of.count(key)) return; // already cached
        int vic = -1;
        float best_sc = 1e30f;
        int scanned = 0;
        for (int s : gr.lru) {
            if (gr.lfu_score[s] < best_sc) { best_sc = gr.lfu_score[s]; vic = s; }
            if (++scanned >= 32) break;
        }
        if (vic < 0) vic = gr.lru.front();
        int32_t * smp = slot_map_ptr();
        if (gr.key_of[vic] >= 0) {
            gr.slot_of.erase(gr.key_of[vic]);
            if (smp) smp[gr.key_of[vic]] = -1;
        }
        memcpy(static_cast<uint8_t *>(gr.gu_bank.contents) + static_cast<size_t>(vic) * gr.gu_bytes, gu_src, gr.gu_bytes);
        if (gr.split_gu && up_src) {
            memcpy(static_cast<uint8_t *>(gr.up_bank.contents) + static_cast<size_t>(vic) * gr.up_bytes, up_src, gr.up_bytes);
        }
        memcpy(static_cast<uint8_t *>(gr.dn_bank.contents) + static_cast<size_t>(vic) * gr.dn_bytes, dn_src, gr.dn_bytes);
        gr.key_of[vic] = key;
        gr.slot_of[key] = vic;
        if (smp) smp[key] = vic;
        gr.lfu_score[vic] = 1.0f;
        gr.lru.splice(gr.lru.end(), gr.lru, gr.pos[vic]);
    }
};

} // namespace smol