#include "core/gguf_utils.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

int main() {
    char dir[] = "/tmp/smol-reader-test-XXXXXX";
    if (!mkdtemp(dir)) return 2;
    struct Cleanup {
        const char *dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{dir};
    auto path = [&](const char *name) { return std::string(dir) + "/" + name; };
    const auto a = path("model-00001-of-00002.gguf"), b = path("model-00002-of-00002.gguf");
    const auto single = path("single.gguf"), missing = path("missing.gguf");
    auto write = [&](const std::string &p, int index, int count, bool signed_meta) {
        ggml_init_params params{1024 * 1024, nullptr, false};
        auto *g = ggml_init(params);
        if (!g) return false;
        auto *t = ggml_new_tensor_2d(g, GGML_TYPE_F32, 4, 2);
        ggml_set_name(t, index ? "expert" : "resident");
        for (int i = 0; i < 8; ++i) static_cast<float *>(t->data)[i] = float(i + 10 * index);
        auto *f = gguf_init_empty();
        gguf_set_val_str(f, "general.architecture", "qwen4exp");
        if (signed_meta) gguf_set_val_i32(f, "general.quantization_version", 2);
        else gguf_set_val_u32(f, "general.quantization_version", 2);
        gguf_set_val_i32(f, "split.shard_index", index);
        gguf_set_val_i32(f, "split.shard_count", count);
        gguf_add_tensor(f, t);
        bool ok = gguf_write_to_file(f, p.c_str(), false);
        gguf_free(f);
        ggml_free(g);
        return ok;
    };
    auto check = [](bool ok, const char *name) {
        if (!ok) std::fprintf(stderr, "FAIL %s\n", name);
        return ok;
    };
    if (!check(write(a,0,2,true) && write(b,1,2,true) && write(single,0,1,false), "fixtures")) return 1;
    smol::GGUFFile f;
    std::string err;
    if (!check(!f.open_shards({a, missing}, err) && f.shards.empty() && f.tensors.empty(), "missing cleanup")) return 1;
    if (!check(f.open_shards({a,b}, err), "signed metadata and split")) return 1;
    const auto *t = f.find("expert");
    float row[4]{};
    int32_t r = 1;
    if (!check(t && t->shard_idx == 1 && f.read_rows_f32(*t, &r, 1, row) &&
               row[0] == 14 && row[3] == 17, "cross-shard row")) return 1;
    if (!check(!f.open_shards({a, a}, err) && f.shards.empty(), "malformed split")) return 1;
    if (!check(f.open(single, err) && f.num_shards() == 1, "single-file reopen")) return 1;
    std::puts("GGUF reader regressions passed");
}
