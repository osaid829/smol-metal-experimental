// Focused regression tests for R03 D1-D5 expert cache / shard-aware I/O repairs.
// Uses disposable synthetic split-GGUF fixtures in /tmp; never touches model weights.
#include "core/expert_cache.h"

#include <filesystem>
#include <numeric>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <unistd.h>

namespace {

struct FixtureTensor {
    std::string shard_name;
    std::string name;
    int ne0;
    int ne1;
    uint32_t tag;
};

static bool write_shard(const std::string & path, int index, int count,
                        const std::vector<const FixtureTensor *> & tensors) {
    ggml_init_params params{4 * 1024 * 1024, nullptr, false};
    ggml_context * g = ggml_init(params);
    if (!g) return false;
    gguf_context * f = gguf_init_empty();
    if (!f) { ggml_free(g); return false; }
    gguf_set_val_str(f, "general.architecture", "qwen4exp");
    gguf_set_val_i32(f, "split.shard_index", index);
    gguf_set_val_i32(f, "split.shard_count", count);
    bool ok = true;
    for (const auto * spec : tensors) {
        ggml_tensor * t = ggml_new_tensor_2d(g, GGML_TYPE_F32, spec->ne0, spec->ne1);
        if (!t) { ok = false; break; }
        uint8_t * raw = static_cast<uint8_t *>(t->data);
        const size_t nbytes = ggml_nbytes(t);
        for (size_t b = 0; b < nbytes; ++b) {
            raw[b] = static_cast<uint8_t>((spec->tag * 37u + b * 13u + 7u) & 0xffu);
        }
        ggml_set_name(t, spec->name.c_str());
        gguf_add_tensor(f, t);
    }
    if (ok) ok = gguf_write_to_file(f, path.c_str(), false);
    gguf_free(f);
    ggml_free(g);
    return ok;
}

struct LayerTensors {
    smol::TensorInfo gu{};
    smol::TensorInfo up{};
    smol::TensorInfo dn{};
    bool split_gu = false;
};

static bool load_layer_tensors(const smol::GGUFFile & f, int il, LayerTensors & lt,
                               smol::ExpertLayerDesc & desc, std::string & err) {
    const std::string p = "blk." + std::to_string(il) + ".";
    const auto * tg  = f.find(p + "ffn_gate_exps.weight");
    const auto * tu  = f.find(p + "ffn_up_exps.weight");
    const auto * tdn = f.find(p + "ffn_down_exps.weight");
    const auto * tgu = f.find(p + "ffn_gate_up_exps.weight");
    if (!tdn || !((tgu) || (tg && tu))) {
        err = "fixture missing expert tensors for layer " + std::to_string(il);
        return false;
    }
    lt.dn = *tdn;
    desc.dn_type = tdn->type;
    desc.dn_bytes = tdn->nbytes / static_cast<size_t>(tdn->ne[1]);
    desc.dn_off = tdn->file_off;
    desc.dn_shard = tdn->shard_idx;
    if (tgu) {
        lt.gu = *tgu;
        lt.split_gu = false;
        desc.gu_type = tgu->type;
        desc.gu_bytes = tgu->nbytes / static_cast<size_t>(tgu->ne[1]);
        desc.gu_off = tgu->file_off;
        desc.gu_shard = tgu->shard_idx;
    } else {
        lt.gu = *tg;
        lt.up = *tu;
        lt.split_gu = true;
        desc.gu_type = tg->type;
        desc.up_type = tu->type;
        desc.gu_bytes = tg->nbytes / static_cast<size_t>(tg->ne[1]);
        desc.up_bytes = tu->nbytes / static_cast<size_t>(tu->ne[1]);
        desc.gu_off = tg->file_off;
        desc.up_off = tu->file_off;
        desc.gu_shard = tg->shard_idx;
        desc.up_shard = tu->shard_idx;
    }
    return true;
}

static bool direct_read(const smol::GGUFFile & f, const smol::TensorInfo & ti,
                        int expert, std::vector<uint8_t> & out) {
    const size_t eb = ti.nbytes / static_cast<size_t>(ti.ne[1]);
    out.resize(eb);
    const smol::GGUFShard * sh = f.get_shard(ti);
    if (!sh) return false;
    const uint64_t off = ti.file_off + static_cast<uint64_t>(expert) * eb;
    return pread(sh->fd_nocache, out.data(), eb, static_cast<off_t>(off)) == static_cast<ssize_t>(eb);
}

static bool compare_bank_bytes(const smol::ExpertCache & ec, const LayerTensors & lt,
                               const smol::GGUFFile & f, int il, int ex, int slot,
                               const char * phase) {
    if (slot < 0) {
        fprintf(stderr, "FAIL %s L%d E%d: invalid slot %d\n", phase, il, ex, slot);
        return false;
    }
    const auto & d = ec.layers[il];
    const auto & gr = ec.groups[d.group];
    auto cmp_one = [&](const smol::TensorInfo & ti, id<MTLBuffer> bank, size_t bytes,
                       const char * which) -> bool {
        std::vector<uint8_t> expect;
        if (!direct_read(f, ti, ex, expect)) {
            fprintf(stderr, "FAIL %s L%d E%d %s: direct read failed\n", phase, il, ex, which);
            return false;
        }
        const uint8_t * got = static_cast<const uint8_t *>(bank.contents) +
                              static_cast<size_t>(slot) * bytes;
        if (memcmp(got, expect.data(), bytes) != 0) {
            fprintf(stderr, "FAIL %s L%d E%d %s: byte mismatch (slot %d)\n",
                    phase, il, ex, which, slot);
            return false;
        }
        return true;
    };
    bool ok = cmp_one(lt.gu, gr.gu_bank, gr.gu_bytes, "gate/gu");
    if (lt.split_gu) ok &= cmp_one(lt.up, gr.up_bank, gr.up_bytes, "up");
    ok &= cmp_one(lt.dn, gr.dn_bank, gr.dn_bytes, "down");
    return ok;
}

static bool setup_io(smol::MetalRuntime & rt, const smol::GGUFFile & f,
                     const std::vector<std::string> & shard_paths,
                     smol::ExpertCache & ec, std::string & err) {
    if (!rt.init_mtlio_shards(shard_paths, false, err)) return false;
    std::vector<int> fd_nc, fd_c;
    for (int si = 0; si < f.num_shards(); ++si) {
        const auto * sh = f.get_shard(si);
        fd_nc.push_back(sh->fd_nocache);
        fd_c.push_back(sh->fd_cached);
    }
    ec.set_shard_fds(fd_nc, fd_c);
    std::vector<smol::MTLIOShard *> iosh;
    for (size_t si = 0; si < rt.io_shards.size(); ++si) iosh.push_back(&rt.io_shards[si]);
    ec.set_io_shards(iosh);
    return true;
}

int run_fixture_1(const std::vector<std::string> & shader_paths,
                  const std::string & dir, bool explicit_mtlio_only) {
    const std::string p0 = dir + "/model-00001-of-00002.gguf";
    const std::string p1 = dir + "/model-00002-of-00002.gguf";
    const int ne0 = 8, ne1 = 4;
    std::vector<FixtureTensor> specs = {
        {"s0", "blk.0.ffn_gate_exps.weight", ne0, ne1, 1},
        {"s0", "blk.0.ffn_down_exps.weight", ne0, ne1, 2},
        {"s0", "blk.1.ffn_up_exps.weight",   ne0, ne1, 3},
        {"s1", "blk.0.ffn_up_exps.weight",   ne0, ne1, 4},
        {"s1", "blk.1.ffn_gate_exps.weight", ne0, ne1, 5},
        {"s1", "blk.1.ffn_down_exps.weight", ne0, ne1, 6},
    };
    std::vector<const FixtureTensor *> s0, s1;
    for (const auto & s : specs) (s.shard_name == "s0" ? s0 : s1).push_back(&s);
    if (!write_shard(p0, 0, 2, s0) || !write_shard(p1, 1, 2, s1)) {
        fprintf(stderr, "FAIL fixture1 write\n");
        return 1;
    }

    smol::GGUFFile f;
    std::string err;
    if (!f.open_shards({p0, p1}, err)) {
        fprintf(stderr, "FAIL fixture1 open: %s\n", err.c_str());
        return 1;
    }

    smol::MetalRuntime rt;
    if (!rt.init(p0, shader_paths, false, false, err)) {
        fprintf(stderr, "FAIL runtime init: %s\n", err.c_str());
        return 1;
    }

    if (!explicit_mtlio_only && rt.use_mtlio) {
        fprintf(stderr, "FAIL D1: MTLIO enabled by default\n");
        return 1;
    }

    LayerTensors lt[2];
    smol::ExpertLayerDesc descs[2];
    for (int il = 0; il < 2; ++il) {
        if (!load_layer_tensors(f, il, lt[il], descs[il], err)) {
            fprintf(stderr, "FAIL %s\n", err.c_str());
            return 1;
        }
    }
    // Ensure gate/up/down coverage across both shards.
    if (!(descs[0].gu_shard == 0 && descs[0].up_shard == 1 && descs[0].dn_shard == 0 &&
          descs[1].gu_shard == 1 && descs[1].up_shard == 0 && descs[1].dn_shard == 1)) {
        fprintf(stderr, "FAIL fixture1 shard assignment not cross-shard\n");
        return 1;
    }

    smol::ExpertCache ec;
    if (!ec.init(rt, 2, ne1, {descs[0], descs[1]}, 1, false, err)) {
        fprintf(stderr, "FAIL ecache init: %s\n", err.c_str());
        return 1;
    }
    if (!setup_io(rt, f, {p0, p1}, ec, err)) {
        fprintf(stderr, "FAIL setup_io: %s\n", err.c_str());
        return 1;
    }
    if (!explicit_mtlio_only) {
        if (rt.use_mtlio) {
            fprintf(stderr, "FAIL D1: MTLIO enabled by default\n");
            return 1;
        }
        printf("D1/D2 default mode: pread (use_mtlio=0, io_shards=0)\n");
    } else if (rt.use_mtlio && rt.io_shards.size() == 2 &&
               rt.io_shards[0].io_queue && rt.io_shards[0].io_file &&
               rt.io_shards[1].io_queue && rt.io_shards[1].io_file) {
        printf("D2 explicit MTLIO: AVAILABLE (shards=%zu, synchronous per-shard CB)\n", rt.io_shards.size());
    } else {
        printf("D2 explicit MTLIO: NOT AVAILABLE (fallback to pread)\n");
    }
    smol::IOPool io;
    io.start(2);
    smol::Stats st;

    const int ex[3] = {0, 3, 1};
    int32_t slots[2][3] = {{-1, -1, -1}, {-1, -1, -1}};
    bool ok = true;

    // Cold-cache fetch across both layers (covers shard 0 and shard 1 for all three tensors).
    for (int il = 0; il < 2; ++il) {
        const uint64_t hits_before = st.hits, misses_before = st.misses;
        ec.fetch(rt, io, il, ex, 3, slots[il], st);
        if (st.misses - misses_before != 3 || st.hits != hits_before) {
            fprintf(stderr, "FAIL cold fetch stats L%d: hits+%llu misses+%llu\n", il,
                    (unsigned long long)(st.hits - hits_before),
                    (unsigned long long)(st.misses - misses_before));
            ok = false;
        }
        int32_t * smp = ec.slot_map_ptr();
        for (int k = 0; k < 3; ++k) {
            ok &= compare_bank_bytes(ec, lt[il], f, il, ex[k], slots[il][k], "cold");
            const int32_t mapped = smp[il * ne1 + ex[k]];
            if (mapped != slots[il][k]) {
                fprintf(stderr, "FAIL cold slot_map L%d E%d: %d != %d\n", il, ex[k], mapped, slots[il][k]);
                ok = false;
            }
        }
    }

    // Cache-hit path: same experts must hit and return identical bytes.
    for (int il = 0; il < 2; ++il) {
        const uint64_t hits_before = st.hits, misses_before = st.misses, bytes_before = st.bytes_read;
        int32_t hit_slots[3] = {-1, -1, -1};
        ec.fetch(rt, io, il, ex, 3, hit_slots, st);
        if (st.hits - hits_before != 3 || st.misses != misses_before || st.bytes_read != bytes_before) {
            fprintf(stderr, "FAIL hit fetch stats L%d\n", il);
            ok = false;
        }
        for (int k = 0; k < 3; ++k) {
            if (hit_slots[k] != slots[il][k]) {
                fprintf(stderr, "FAIL hit slot L%d E%d: %d != %d\n", il, ex[k], hit_slots[k], slots[il][k]);
                ok = false;
            }
            ok &= compare_bank_bytes(ec, lt[il], f, il, ex[k], hit_slots[k], "hit");
        }
    }

    // Direct GGUFFile contiguous expert read cross-check across shards.
    {
        std::vector<uint8_t> gu(descs[0].gu_bytes), up(descs[0].up_bytes), dn(descs[0].dn_bytes);
        const auto * tgu = f.find("blk.0.ffn_gate_exps.weight");
        const auto * tup = f.find("blk.0.ffn_up_exps.weight");
        const auto * tdn = f.find("blk.0.ffn_down_exps.weight");
        if (!tgu || !tup || !tdn ||
            !f.read_expert_contiguous(*tgu, tup, *tdn, 2, gu.data(), up.data(), dn.data())) {
            fprintf(stderr, "FAIL read_expert_contiguous L0 E2\n");
            ok = false;
        } else {
            std::vector<uint8_t> egu, eup, edn;
            ok &= direct_read(f, *tgu, 2, egu) && memcmp(gu.data(), egu.data(), gu.size()) == 0;
            ok &= direct_read(f, *tup, 2, eup) && memcmp(up.data(), eup.data(), up.size()) == 0;
            ok &= direct_read(f, *tdn, 2, edn) && memcmp(dn.data(), edn.data(), dn.size()) == 0;
        }
    }

    // D3: short-read failure on a fresh cache must not publish a mapping, then valid read recovers.
    {
        smol::ExpertCache ecf;
        if (!ecf.init(rt, 2, ne1, {descs[0], descs[1]}, 1, false, err)) {
            fprintf(stderr, "FAIL D3 ecache init: %s\n", err.c_str());
            return 1;
        }
        std::vector<int> fd_nc, fd_c;
        for (int si = 0; si < f.num_shards(); ++si) {
            fd_nc.push_back(f.get_shard(si)->fd_nocache);
            fd_c.push_back(f.get_shard(si)->fd_cached);
        }
        ecf.set_shard_fds(fd_nc, fd_c);
        // Leave ecf.io_shards empty: deterministic pread failure-injection path.
        const bool saved_mtlio = rt.use_mtlio;
        rt.use_mtlio = false;
        const uint64_t orig_dn = ecf.layers[0].dn_off;
        ecf.layers[0].dn_off = std::filesystem::file_size(p0) - 5; // controlled short read
        smol::Stats fst;
        int32_t fslot = 12345;
        ecf.fetch(rt, io, 0, &ex[0], 1, &fslot, fst);
        auto & gr = ecf.groups[ecf.layers[0].group];
        const int64_t key = 0LL * ne1 + ex[0];
        const int32_t * smp = ecf.slot_map_ptr();
        bool d3ok = (fslot == -1) && (fst.io_errors == 1) && (fst.bytes_read == 0) &&
                    (gr.slot_of.find(key) == gr.slot_of.end()) &&
                    (smp[key] == -1);
        for (int s = 0; s < gr.n_slots; ++s) {
            if (gr.key_of[s] == key) d3ok = false;
        }
        if (!d3ok) {
            fprintf(stderr, "FAIL D3 failed read published mapping (slot=%d io_errors=%llu bytes=%llu map=%d)\n",
                    fslot, (unsigned long long)fst.io_errors,
                    (unsigned long long)fst.bytes_read, smp[key]);
            ok = false;
        }
        // Restore descriptor: subsequent valid read must recover and map correctly.
        ecf.layers[0].dn_off = orig_dn;
        int32_t rslot = -1;
        ecf.fetch(rt, io, 0, &ex[0], 1, &rslot, fst);
        bool recover = (rslot >= 0) && (fst.io_errors == 1) && (fst.bytes_read == gr.stride) &&
                       (gr.slot_of.count(key) == 1) && (gr.slot_of[key] == rslot) &&
                       (smp[key] == rslot);
        if (recover) recover &= compare_bank_bytes(ecf, lt[0], f, 0, ex[0], rslot, "recover");
        if (!recover) {
            fprintf(stderr, "FAIL D3 recovery (slot=%d io_errors=%llu bytes=%llu)\n",
                    rslot, (unsigned long long)fst.io_errors,
                    (unsigned long long)fst.bytes_read);
            ok = false;
        }
        rt.use_mtlio = saved_mtlio;
        if (d3ok && recover) printf("D3 short-read: PASS (no mapping published; recovery bytes match)\n");
    }

    if (ok) printf("D1/D2 expert cache IO comparison: PASS\n");
    return ok ? 0 : 1;
}

static int capacity_with_runtime(smol::MetalRuntime & rt,
                                 const std::vector<std::string> & /*shader_paths*/,
                                 const std::string & dir) {
    const std::string p0 = dir + "/cap-00001-of-00002.gguf";
    const std::string p1 = dir + "/cap-00002-of-00002.gguf";
    const int ne0 = 4, n_experts = 40;
    std::vector<FixtureTensor> specs = {
        {"s0", "blk.0.ffn_gate_exps.weight", ne0, n_experts, 11},
        {"s0", "blk.0.ffn_down_exps.weight", ne0, n_experts, 12},
        {"s1", "blk.0.ffn_up_exps.weight",   ne0, n_experts, 13},
    };
    std::vector<const FixtureTensor *> s0, s1;
    for (const auto & s : specs) (s.shard_name == "s0" ? s0 : s1).push_back(&s);
    if (!write_shard(p0, 0, 2, s0) || !write_shard(p1, 1, 2, s1)) {
        fprintf(stderr, "FAIL capacity fixture write\n");
        return 1;
    }
    smol::GGUFFile f;
    std::string err;
    if (!f.open_shards({p0, p1}, err)) {
        fprintf(stderr, "FAIL capacity fixture open: %s\n", err.c_str());
        return 1;
    }
    LayerTensors lt;
    smol::ExpertLayerDesc desc;
    if (!load_layer_tensors(f, 0, lt, desc, err)) {
        fprintf(stderr, "FAIL %s\n", err.c_str());
        return 1;
    }
    const bool saved_mtlio = rt.use_mtlio;
    rt.use_mtlio = false; // deterministic pread capacity test
    smol::IOPool io;
    io.start(2);
    bool ok = true;

    struct CacheFixture {
        smol::ExpertCache ec;
        smol::Stats st;
    };
    CacheFixture cf;
    if (!cf.ec.init(rt, 1, n_experts, {desc}, 0, false, err)) {
        fprintf(stderr, "FAIL capacity ecache init: %s\n", err.c_str());
        return 1;
    }
    std::vector<int> fd_nc, fd_c;
    for (int si = 0; si < f.num_shards(); ++si) {
        fd_nc.push_back(f.get_shard(si)->fd_nocache);
        fd_c.push_back(f.get_shard(si)->fd_cached);
    }
    cf.ec.set_shard_fds(fd_nc, fd_c);
    auto & gr = cf.ec.groups[0];
    if (gr.n_slots != 32) {
        fprintf(stderr, "FAIL capacity expected n_slots=32 got %d\n", gr.n_slots);
        return 1;
    }

    // Phase A: empty cache, request 40 distinct experts for 32 slots -> 32 succeed, 8 safe-fail (-1).
    std::vector<int> all(n_experts);
    std::iota(all.begin(), all.end(), 0);
    std::vector<int32_t> slots_all(n_experts, 999);
    cf.ec.fetch(rt, io, 0, all.data(), n_experts, slots_all.data(), cf.st);
    std::vector<int> seen(gr.n_slots, 0);
    int valid = 0, invalid = 0;
    for (int e = 0; e < n_experts; ++e) {
        const int32_t sl = slots_all[e];
        const int64_t key = static_cast<int64_t>(e);
        if (sl >= 0) {
            ++valid;
            if (sl >= gr.n_slots || seen[sl]) {
                fprintf(stderr, "FAIL D4 duplicate/out-of-range slot %d for E%d\n", sl, e);
                ok = false;
            } else {
                seen[sl] = 1;
            }
            ok &= compare_bank_bytes(cf.ec, lt, f, 0, e, sl, "capacity-valid");
            if (cf.ec.slot_map_ptr()[key] != sl) {
                fprintf(stderr, "FAIL D4 slot_map E%d\n", e);
                ok = false;
            }
        } else if (sl == -1) {
            ++invalid;
            if (gr.slot_of.find(key) != gr.slot_of.end() ||
                cf.ec.slot_map_ptr()[key] != -1) {
                fprintf(stderr, "FAIL D4 rejected E%d published mapping\n", e);
                ok = false;
            }
        } else {
            fprintf(stderr, "FAIL D4 unexpected slot value %d for E%d\n", sl, e);
            ok = false;
        }
    }
    if (valid != 32 || invalid != 8) {
        fprintf(stderr, "FAIL D4 capacity split: valid=%d invalid=%d (expected 32/8)\n", valid, invalid);
        ok = false;
    }

    // Phase B: pinned-cache hit protection. Pre-fill E0..E31 then request E0..E39:
    // the 32 hits are pinned and the 8 misses must safe-fail without overwriting them.
    CacheFixture pinned;
    if (!pinned.ec.init(rt, 1, n_experts, {desc}, 0, false, err)) {
        fprintf(stderr, "FAIL D4 pinned ecache init: %s\n", err.c_str());
        return 1;
    }
    pinned.ec.set_shard_fds(fd_nc, fd_c);
    std::vector<int32_t> first32(40, -1);
    pinned.ec.fetch(rt, io, 0, all.data(), 32, first32.data(), pinned.st);
    std::vector<int32_t> snapshot_slots(first32.begin(), first32.begin() + 32);
    for (int e = 0; e < 32; ++e) {
        if (snapshot_slots[e] < 0) {
            fprintf(stderr, "FAIL D4 prefill E%d unmapped\n", e);
            ok = false;
        }
        ok &= compare_bank_bytes(pinned.ec, lt, f, 0, e, snapshot_slots[e], "capacity-prefill");
    }
    const uint64_t hits_before = pinned.st.hits;
    std::vector<int32_t> second_all(40, 999);
    pinned.ec.fetch(rt, io, 0, all.data(), n_experts, second_all.data(), pinned.st);
    if (pinned.st.hits - hits_before != 32) {
        fprintf(stderr, "FAIL D4 pinned hits: %llu != 32\n",
                (unsigned long long)(pinned.st.hits - hits_before));
        ok = false;
    }
    for (int e = 0; e < 32; ++e) {
        if (second_all[e] != snapshot_slots[e]) {
            fprintf(stderr, "FAIL D4 pinned slot changed E%d: %d -> %d\n",
                    e, snapshot_slots[e], second_all[e]);
            ok = false;
        }
        ok &= compare_bank_bytes(pinned.ec, lt, f, 0, e, second_all[e], "capacity-pinned");
    }
    auto & pgr = pinned.ec.groups[0];
    for (int e = 32; e < n_experts; ++e) {
        if (second_all[e] != -1) {
            fprintf(stderr, "FAIL D4 pinned overflow E%d got slot %d\n", e, second_all[e]);
            ok = false;
        }
        if (pgr.slot_of.find(static_cast<int64_t>(e)) != pgr.slot_of.end() ||
            pinned.ec.slot_map_ptr()[e] != -1) {
            fprintf(stderr, "FAIL D4 pinned overflow E%d published mapping\n", e);
            ok = false;
        }
    }
    rt.use_mtlio = saved_mtlio;
    if (ok) {
        printf("D4 capacity: PASS (slots=%d, requested=%d, safe-failed=%d, pinned-overflow safe-failed=8)\n",
               gr.n_slots, n_experts, invalid);
    }
    return ok ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <shader_dir>\n", argv[0]);
        return 2;
    }
    const std::string shader_dir = argv[1];
    const std::vector<std::string> shader_paths = {
        shader_dir + "/ggml_mv.metal",
        shader_dir + "/smol_common.metal",
        shader_dir + "/qwen4exp.metal",
    };

    char dir_template[] = "/tmp/smol-expert-cache-test-XXXXXX";
    if (!mkdtemp(dir_template)) return 2;
    const std::string dir = dir_template;
    struct Cleanup {
        std::string dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{dir};

    bool ok = true;

    // D5: default disabled, explicit opt-in honored.
    {
        unsetenv("SMOL_TWO_WAVE");
        bool d5 = !smol::smol_two_wave_enabled();
        setenv("SMOL_TWO_WAVE", "0", 1);
        d5 &= !smol::smol_two_wave_enabled();
        setenv("SMOL_TWO_WAVE", "1", 1);
        d5 &= smol::smol_two_wave_enabled();
        unsetenv("SMOL_TWO_WAVE");
        d5 &= !smol::smol_two_wave_enabled();
        if (!d5) {
            fprintf(stderr, "FAIL D5 two-wave gate logic\n");
            ok = false;
        } else {
            printf("D5 two-wave default: PASS (disabled when SMOL_TWO_WAVE unset/0)\n");
        }
    }

    // Explicit MTLIO mode controlled by SMOL_MTLIO environment.
    const bool explicit_mtlio = getenv("SMOL_MTLIO") && atoi(getenv("SMOL_MTLIO")) != 0;
    if (!explicit_mtlio) unsetenv("SMOL_MTLIO");
    if (run_fixture_1(shader_paths, dir, explicit_mtlio) != 0) ok = false;

    // Reuse a runtime for capacity test.
    smol::MetalRuntime rt;
    std::string err;
    const std::string dummy_path = dir + "/dummy";
    if (!rt.init(dummy_path, shader_paths, false, false, err)) {
        fprintf(stderr, "FAIL capacity runtime init: %s\n", err.c_str());
        return 1;
    }
    if (capacity_with_runtime(rt, shader_paths, dir) != 0) ok = false;

    return ok ? 0 : 1;
}
