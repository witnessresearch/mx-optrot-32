#include "mxfp4_opt_kernel.hpp"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <chrono>
#include <cmath>

extern "C" {

void c_fused_fwht32_qdq_mxfp4(
    const float* src, const float* signs, float* dst,
    int64_t rows, int64_t D, int scale_mode, int do_fwht32
) {
    mxfp4::fused_fwht32_qdq_mxfp4_avx512(src, signs, dst, rows, D, scale_mode, do_fwht32 != 0);
}

void c_fused_fwht32_pack_mxfp4(
    const float* src, const float* signs, uint8_t* out_scales, uint8_t* out_packed,
    int64_t rows, int64_t D, int scale_mode, int do_fwht32
) {
    mxfp4::fused_fwht32_pack_mxfp4_avx512(src, signs, out_scales, out_packed, rows, D, scale_mode, do_fwht32 != 0);
}

} // extern "C"

#ifdef BUILD_BENCH_MAIN

static void verify_1m_blocks() {
    const int64_t N_BLOCKS = 1000000;
    const int64_t N_ELEMS = N_BLOCKS * 32;
    std::vector<float> x(N_ELEMS);
    std::vector<uint8_t> scales(N_BLOCKS);
    std::vector<uint8_t> packed(N_BLOCKS * 16);

    std::mt19937 rng(20261228);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    const float adv[32] = {
        0.0f, -0.0f, 0.25f, -0.25f, 0.250001f, 0.75f, -0.75f, 0.749999f,
        1.25f, -1.25f, 1.250001f, 1.75f, -1.75f, 1.749999f,
        2.5f, -2.5f, 2.500001f, 3.5f, -3.5f, 3.499999f,
        5.0f, -5.0f, 5.000001f, 6.0f, -6.0f, 100.0f, -100.0f, 1e-30f, -1e-30f, 0.5f, -0.5f, 4.0f
    };
    for (int i = 0; i < 32; ++i) x[i] = adv[i];
    for (int i = 0; i < 32; ++i) x[32 + i] = 0.0f;
    for (int64_t b = 2; b < N_BLOCKS; ++b) {
        float mag = std::pow(2.0f, static_cast<float>((b % 41) - 20));
        for (int i = 0; i < 32; ++i) {
            float v = norm(rng) * mag;
            if (b % 5 == 0 && i == 0) v = mag * (6.0f + 2.0f * uni(rng));
            if (b % 7 == 0 && i == 1) v *= 12.0f;
            x[b * 32 + i] = v;
        }
    }

    int64_t mismatches = 0, nan_cnt = 0, inf_cnt = 0, bad_scale = 0;
    for (int mode : {mxfp4::SCALE_RTN_OCP, mxfp4::SCALE_RTN_CEIL, mxfp4::SCALE_OPT_CLIP, mxfp4::SCALE_OPT_CLIP_FAST}) {
        mxfp4::fused_fwht32_pack_mxfp4_avx512(x.data(), nullptr, scales.data(), packed.data(), N_BLOCKS, 32, mode, false);
        for (int64_t b = 0; b < N_BLOCKS; ++b) {
            if (scales[b] == 255) bad_scale++;
            float sc = mxfp4::fast_pow2(static_cast<int>(scales[b]) - 127);
            float inv_sc = 1.0f / sc;
            for (int i = 0; i < 32; ++i) {
                uint8_t byte = packed[b * 16 + (i / 2)];
                uint8_t code = (i & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                uint8_t ref_code = mxfp4::e2m1_encode_scalar(x[b * 32 + i] * inv_sc);
                if (code != ref_code) mismatches++;
                float dq = mxfp4::E2M1_LUT[code] * sc;
                if (std::isnan(dq)) nan_cnt++;
                if (std::isinf(dq)) inf_cnt++;
            }
        }
    }
    std::printf("AVX-512 1,000,000-block OCP Compliance (4 modes = 128M elems): mismatches=%lld nan=%lld inf=%lld invalid_e8m0=%lld\n",
                (long long)mismatches, (long long)nan_cnt, (long long)inf_cnt, (long long)bad_scale);
    if (mismatches != 0 || nan_cnt != 0 || inf_cnt != 0 || bad_scale != 0) std::exit(1);
}

int main() {
    verify_1m_blocks();
    return 0;
}
#endif
