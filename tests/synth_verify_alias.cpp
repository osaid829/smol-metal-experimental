// Synthetic regression test for eval_verify fallback logit aliasing.
// Simulates the b_logits buffer pattern: eval_ubatch writes token i's logits
// to offset 0 each call; eval_verify must collect all T tokens at offsets
// i * nvp without losing earlier tokens to overwrites.
//
// Compile: g++ -std=c++17 -o synth_verify_alias synth_verify_alias.cpp
// Run:     ./synth_verify_alias

#include <cstdio>
#include <cstring>
#include <vector>
#include <cmath>

// nvp = vocab_pad, T = batch size
static void run_fallback(int T, int nvp, bool use_staging, bool &all_ok, float &max_err) {
    // b_logits buffer: T * nvp floats (simulates the Metal shared buffer)
    std::vector<float> b_logits((size_t)T * (size_t)nvp, -1.0f);

    // Helper: simulate eval_ubatch writing token i's logits to b_logits[0..nvp)
    auto eval_ubatch_write = [&](int token_idx) {
        for (int j = 0; j < nvp; ++j)
            b_logits[j] = float(token_idx * 1000 + j);  // unique pattern per token
    };

    if (use_staging) {
        // FIXED: separate staging buffer
        std::vector<float> staged((size_t)T * (size_t)nvp);
        for (int i = 0; i < T; ++i) {
            eval_ubatch_write(i);          // writes token i to b_logits[0..nvp)
            memcpy(staged.data() + (size_t)i * (size_t)nvp, b_logits.data(), (size_t)nvp * sizeof(float));
        }
        memcpy(b_logits.data(), staged.data(), (size_t)T * (size_t)nvp * sizeof(float));
    } else {
        // BUGGY: direct copy from b_logits[0..nvp) to b_logits[i*nvp..(i+1)*nvp)
        for (int i = 0; i < T; ++i) {
            eval_ubatch_write(i);          // writes token i to b_logits[0..nvp)
            memcpy(b_logits.data() + (size_t)i * (size_t)nvp, b_logits.data(), (size_t)nvp * sizeof(float));
        }
    }

    // Verify: b_logits[i * nvp + j] should equal float(i * 1000 + j)
    all_ok = true;
    max_err = 0.0f;
    for (int i = 0; i < T; ++i) {
        for (int j = 0; j < nvp; ++j) {
            float expected = float(i * 1000 + j);
            float actual = b_logits[(size_t)i * (size_t)nvp + (size_t)j];
            float err = std::fabs(actual - expected);
            if (err > 1e-6f) {
                all_ok = false;
                max_err = std::max(max_err, err);
                printf("  MISMATCH at token=%d j=%d: expected=%.1f actual=%.1f err=%.1f\n",
                       i, j, expected, actual, err);
                if (max_err > 1e6f) return;  // bail out early on catastrophic failure
            }
        }
    }
}

int main() {
    int fails = 0;

    // Test various T values
    for (int T : {1, 2, 3, 4, 8}) {
        const int nvp = 16;

        printf("T=%d, nvp=%d:\n", T, nvp);

        bool ok_buggy;
        float err_buggy;
        run_fallback(T, nvp, false, ok_buggy, err_buggy);
        printf("  buggy:   %s  (max_err=%.1f)\n", ok_buggy ? "PASS" : "FAIL", err_buggy);

        bool ok_fixed;
        float err_fixed;
        run_fallback(T, nvp, true, ok_fixed, err_fixed);
        printf("  fixed:   %s  (max_err=%.1f)\n", ok_fixed ? "PASS" : "FAIL", err_fixed);

        if (!ok_buggy) {
            printf("    -> aliasing bug CONFIRMED for T=%d\n", T);
        }
        if (!ok_fixed) {
            printf("    -> staging fix FAILED for T=%d\n", T);
            ++fails;
        }
    }

    // Edge case: T=1 should work for both (no overlap possible)
    {
        const int T = 1, nvp = 16;
        bool ok_buggy, ok_fixed;
        float err_buggy, err_fixed;
        run_fallback(T, nvp, false, ok_buggy, err_buggy);
        run_fallback(T, nvp, true, ok_fixed, err_fixed);
        printf("T=1 (edge): buggy=%s fixed=%s\n",
               ok_buggy ? "PASS" : "FAIL", ok_fixed ? "PASS" : "FAIL");
        if (!ok_fixed) ++fails;
    }

    if (fails == 0) {
        printf("\nALL SYNTHETIC TESTS PASSED\n");
        return 0;
    } else {
        printf("\n%d SYNTHETIC TEST(S) FAILED\n", fails);
        return 1;
    }
}
