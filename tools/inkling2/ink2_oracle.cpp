#include "ink2_oracle.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#define INK2_ORACLE_TARGET(features) __declspec(noinline)
#else
#define INK2_ORACLE_TARGET(features) __attribute__((target(features)))
#endif

namespace ink2oracle {
namespace {

static constexpr uint32_t I2O2_MAGIC = 0x324f3249u;
static constexpr size_t NV_BYTES_CONST = 4478976ull;
static constexpr size_t MX_BYTES_CONST = 8211456ull;

static inline double now_us() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clk::now().time_since_epoch()).count();
}

static inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            uint32_t nm = m;
            int shift = 0;
            while ((nm & 0x400u) == 0) { nm <<= 1; ++shift; }
            nm &= 0x3ffu;
            const uint32_t ne = (uint32_t) (127 - 14 - shift);
            u = s | (ne << 23) | (nm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct Q8Mat {
    int rows = 0;
    int cols = 0;
    std::vector<int8_t> w;
    std::vector<float> scale;
    std::vector<int32_t> zp_i32; // 128 * sum_k(w[r, k])

    bool read(std::ifstream & f, int r, int c) {
        if (r <= 0 || c <= 0 || (c % 32) != 0) return false;
        rows = r;
        cols = c;
        const size_t n = (size_t) r * (size_t) c;
        w.resize(n);
        scale.resize((size_t) r);
        zp_i32.resize((size_t) r);
        if (!f.read(reinterpret_cast<char *>(w.data()), (std::streamsize) n)) return false;
        if (!f.read(reinterpret_cast<char *>(scale.data()), (std::streamsize) ((size_t) r * 4))) return false;
        for (int i = 0; i < r; ++i) {
            int32_t sum = 0;
            const int8_t * row = w.data() + (size_t) i * c;
            for (int j = 0; j < c; ++j) sum += (int32_t) row[j];
            zp_i32[i] = 128 * sum;
        }
        return true;
    }
};

struct I2O2Model {
    int d_in = 0, t_dim = 0, lh = 0, depth = 0, nl = 0, use_gb = 0;
    Q8Mat w_in;
    std::vector<float> b_in;
    std::vector<Q8Mat> wr1, wr2;
    std::vector<std::vector<float>> br1, br2;
    std::vector<float> gamma, beta, bh2_all, gate_bias;
    std::vector<Q8Mat> wh1, wh2, wskip;
    std::vector<std::vector<float>> bh1;
    bool valid = false;

    size_t i8_bytes() const {
        if (!valid) return 0;
        size_t s = w_in.w.size();
        for (int d = 0; d < depth; ++d) s += wr1[d].w.size() + wr2[d].w.size();
        for (int l = 0; l < nl; ++l) s += wh1[l].w.size() + wh2[l].w.size() + wskip[l].w.size();
        return s;
    }

    bool load(const std::string & path, const float * router_bias_slice) {
        valid = false;
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "ink2_oracle: cannot open %s\n", path.c_str());
            return false;
        }
        uint32_t hdr[8] = {};
        if (!f.read(reinterpret_cast<char *>(hdr), sizeof(hdr))) return false;
        if (hdr[0] != I2O2_MAGIC || hdr[1] != 1u) {
            std::fprintf(stderr, "ink2_oracle: bad header in %s\n", path.c_str());
            return false;
        }
        d_in = (int) hdr[2];
        t_dim = (int) hdr[3];
        lh = (int) hdr[4];
        depth = (int) hdr[5];
        nl = (int) hdr[6];
        use_gb = (int) hdr[7];
        if (nl != ORACLE_NL || d_in <= 0 || d_in > 32768 || t_dim <= 0 || t_dim > 4096 ||
            lh <= 0 || lh > 2048 || depth < 0 || depth > 8 || (d_in % 32) || (t_dim % 32) || (lh % 32)) {
            std::fprintf(stderr, "ink2_oracle: unsupported dims in %s (%d,%d,%d,%d,%d)\n",
                         path.c_str(), d_in, t_dim, lh, depth, nl);
            return false;
        }
        auto read_f = [&](std::vector<float> & v, int n) -> bool {
            v.resize((size_t) n);
            return (bool) f.read(reinterpret_cast<char *>(v.data()), (std::streamsize) ((size_t) n * 4));
        };
        if (!w_in.read(f, t_dim, d_in) || !read_f(b_in, t_dim)) return false;
        wr1.resize((size_t) depth); br1.resize((size_t) depth);
        wr2.resize((size_t) depth); br2.resize((size_t) depth);
        for (int d = 0; d < depth; ++d) {
            if (!wr1[d].read(f, t_dim, t_dim) || !read_f(br1[d], t_dim) ||
                !wr2[d].read(f, t_dim, t_dim) || !read_f(br2[d], t_dim)) return false;
        }
        if (!read_f(gamma, nl * t_dim) || !read_f(beta, nl * t_dim) || !read_f(bh2_all, nl * ORACLE_NE)) return false;
        wh1.resize((size_t) nl); bh1.resize((size_t) nl);
        wh2.resize((size_t) nl); wskip.resize((size_t) nl);
        for (int l = 0; l < nl; ++l) {
            if (!wh1[l].read(f, lh, t_dim) || !read_f(bh1[l], lh) ||
                !wh2[l].read(f, ORACLE_NE, lh) || !wskip[l].read(f, ORACLE_NE, t_dim)) return false;
        }
        gate_bias.assign((size_t) nl * ORACLE_NE, 0.0f);
        if (use_gb && router_bias_slice) {
            std::memcpy(gate_bias.data(), router_bias_slice, gate_bias.size() * sizeof(float));
        }
        valid = true;
        return true;
    }
};

#if defined(__x86_64__) || defined(_M_X64)
INK2_ORACLE_TARGET("avx2,avxvnni,fma")
static inline int32_t hsum_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

INK2_ORACLE_TARGET("avx2,avxvnni,fma")
static void gemv_vnni_rows(const Q8Mat & mat, const uint8_t * __restrict x_u8,
                           const float * __restrict bias, const float * __restrict res_add,
                           float * __restrict y, int r0, int r1, float act_scale, bool silu) {
    const int K = mat.cols;
    const int8_t * W = mat.w.data();
    const float * rs = mat.scale.data();
    const int32_t * zp = mat.zp_i32.data();
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const int8_t * w0 = W + (size_t) (r + 0) * K;
        const int8_t * w1 = W + (size_t) (r + 1) * K;
        const int8_t * w2 = W + (size_t) (r + 2) * K;
        const int8_t * w3 = W + (size_t) (r + 3) * K;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x_u8 + k));
            acc0 = _mm256_dpbusd_avx_epi32(acc0, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0 + k)));
            acc1 = _mm256_dpbusd_avx_epi32(acc1, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1 + k)));
            acc2 = _mm256_dpbusd_avx_epi32(acc2, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w2 + k)));
            acc3 = _mm256_dpbusd_avx_epi32(acc3, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w3 + k)));
        }
        const int32_t d[4] = {
            hsum_epi32(acc0) - zp[r + 0],
            hsum_epi32(acc1) - zp[r + 1],
            hsum_epi32(acc2) - zp[r + 2],
            hsum_epi32(acc3) - zp[r + 3],
        };
        for (int i = 0; i < 4; ++i) {
            float v = (float) d[i] * (act_scale * rs[r + i]) + (bias ? bias[r + i] : 0.0f);
            if (silu) v = v / (1.0f + std::exp(-v));
            y[r + i] = res_add ? (res_add[r + i] + v) : v;
        }
    }
    for (; r < r1; ++r) {
        const int8_t * wr = W + (size_t) r * K;
        __m256i acc = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x_u8 + k));
            acc = _mm256_dpbusd_avx_epi32(acc, xv, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + k)));
        }
        const int32_t d = hsum_epi32(acc) - zp[r];
        float v = (float) d * (act_scale * rs[r]) + (bias ? bias[r] : 0.0f);
        if (silu) v = v / (1.0f + std::exp(-v));
        y[r] = res_add ? (res_add[r] + v) : v;
    }
}

template <int TB>
__attribute__((target("avx2,avxvnni,fma")))
static void gemm_vnni_batch_t(const Q8Mat & mat, const uint8_t * __restrict__ X_u8,
                              const float * __restrict__ bias, const float * __restrict__ res_add,
                              float * __restrict__ Y, int r0, int r1, const float * __restrict__ act_scale,
                              bool silu, int ld_res, int ld_y) {
    const int K = mat.cols;
    const int8_t * W = mat.w.data();
    const float * rs = mat.scale.data();
    const int32_t * zp = mat.zp_i32.data();
    const uint8_t * xp[TB];
    for (int t = 0; t < TB; ++t) xp[t] = X_u8 + (size_t) t * K;

    int r = r0;
    if constexpr (TB <= 4) {
        for (; r + 1 < r1; r += 2) {
            const int8_t * w0 = W + (size_t) (r + 0) * K;
            const int8_t * w1 = W + (size_t) (r + 1) * K;
            __m256i a0[TB], a1[TB];
            for (int t = 0; t < TB; ++t) {
                a0[t] = _mm256_setzero_si256();
                a1[t] = _mm256_setzero_si256();
            }
            for (int k = 0; k < K; k += 32) {
                const __m256i wv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w0 + k));
                const __m256i wv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(w1 + k));
                for (int t = 0; t < TB; ++t) {
                    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xp[t] + k));
                    a0[t] = _mm256_dpbusd_epi32(a0[t], xv, wv0);
                    a1[t] = _mm256_dpbusd_epi32(a1[t], xv, wv1);
                }
            }
            const float b0 = bias ? bias[r + 0] : 0.0f;
            const float b1 = bias ? bias[r + 1] : 0.0f;
            const float rs0 = rs[r + 0], rs1 = rs[r + 1];
            const int32_t z0 = zp[r + 0], z1 = zp[r + 1];
            for (int t = 0; t < TB; ++t) {
                const float sc = act_scale[t];
                float v0 = (float) (hsum_epi32(a0[t]) - z0) * (sc * rs0) + b0;
                float v1 = (float) (hsum_epi32(a1[t]) - z1) * (sc * rs1) + b1;
                if (silu) {
                    v0 = v0 / (1.0f + std::exp(-v0));
                    v1 = v1 / (1.0f + std::exp(-v1));
                }
                const float * ra = res_add ? (res_add + (size_t) t * ld_res) : nullptr;
                float * yt = Y + (size_t) t * ld_y;
                yt[r + 0] = ra ? (ra[r + 0] + v0) : v0;
                yt[r + 1] = ra ? (ra[r + 1] + v1) : v1;
            }
        }
    }
    for (; r < r1; ++r) {
        const int8_t * wr = W + (size_t) r * K;
        __m256i acc[TB];
        for (int t = 0; t < TB; ++t) acc[t] = _mm256_setzero_si256();
        for (int k = 0; k < K; k += 32) {
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(wr + k));
            for (int t = 0; t < TB; ++t) {
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xp[t] + k));
                acc[t] = _mm256_dpbusd_epi32(acc[t], xv, wv);
            }
        }
        const float b = bias ? bias[r] : 0.0f;
        const float rsc = rs[r];
        const int32_t z = zp[r];
        for (int t = 0; t < TB; ++t) {
            float v = (float) (hsum_epi32(acc[t]) - z) * (act_scale[t] * rsc) + b;
            if (silu) v = v / (1.0f + std::exp(-v));
            const float * ra = res_add ? (res_add + (size_t) t * ld_res) : nullptr;
            Y[(size_t) t * ld_y + r] = ra ? (ra[r] + v) : v;
        }
    }
}

__attribute__((target("avx2,avxvnni,fma")))
static void gemm_vnni_batch_rows(const Q8Mat & mat, const uint8_t * __restrict__ X_u8,
                                 const float * __restrict__ bias, const float * __restrict__ res_add,
                                 float * __restrict__ Y, int r0, int r1, const float * __restrict__ act_scale,
                                 bool silu, int T, int ld_res, int ld_y) {
    switch (T) {
        case 1: gemv_vnni_rows(mat, X_u8, bias, res_add, Y, r0, r1, act_scale[0], silu); break;
        case 2: gemm_vnni_batch_t<2>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        case 3: gemm_vnni_batch_t<3>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        case 4: gemm_vnni_batch_t<4>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        case 5: gemm_vnni_batch_t<5>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        case 6: gemm_vnni_batch_t<6>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        case 7: gemm_vnni_batch_t<7>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
        default: gemm_vnni_batch_t<8>(mat, X_u8, bias, res_add, Y, r0, r1, act_scale, silu, ld_res, ld_y); break;
    }
}
#endif

static void gemv_scalar_rows(const Q8Mat & mat, const uint8_t * __restrict x_u8,
                             const float * __restrict bias, const float * __restrict res_add,
                             float * __restrict y, int r0, int r1, float act_scale, bool silu) {
    const int K = mat.cols;
    for (int r = r0; r < r1; ++r) {
        const int8_t * wr = mat.w.data() + (size_t) r * K;
        int32_t acc = 0;
        for (int k = 0; k < K; ++k) acc += (int32_t) x_u8[k] * (int32_t) wr[k];
        float v = (float) (acc - mat.zp_i32[r]) * (act_scale * mat.scale[r]) + (bias ? bias[r] : 0.0f);
        if (silu) v = v / (1.0f + std::exp(-v));
        y[r] = res_add ? (res_add[r] + v) : v;
    }
}

static void gemm_scalar_batch_rows(const Q8Mat & mat, const uint8_t * __restrict__ X_u8,
                                   const float * __restrict__ bias, const float * __restrict__ res_add,
                                   float * __restrict__ Y, int r0, int r1, const float * __restrict__ act_scale,
                                   bool silu, int T, int ld_res, int ld_y) {
    const int K = mat.cols;
    for (int t = 0; t < T; ++t) {
        gemv_scalar_rows(mat, X_u8 + (size_t) t * K, bias, res_add ? (res_add + (size_t) t * ld_res) : nullptr,
                         Y + (size_t) t * ld_y, r0, r1, act_scale[t], silu);
    }
}

static inline float rmsnorm_f32(const float * x, float * y, int n) {
    double ssq = 0.0;
    for (int i = 0; i < n; ++i) ssq += (double) x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float) (ssq / n) + 1e-6f);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv;
    return inv;
}

static inline float quantize_f32_to_u8(const float * src, uint8_t * dst, int n) {
    float amax = 1e-6f;
    for (int i = 0; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 127.0f;
    const float inv = 127.0f / amax;
    for (int i = 0; i < n; ++i) {
        const int q = (int) std::lrintf(src[i] * inv) + 128;
        dst[i] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    return sc;
}

#if defined(__x86_64__) || defined(_M_X64)
INK2_ORACLE_TARGET("avx2,f16c,fma")
static inline float hsum_f32_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

INK2_ORACLE_TARGET("avx2,f16c,fma")
static void copy_norm_fp16_avx2(const uint16_t * __restrict src, float * __restrict dst, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m128i hv = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
        const __m256 fv = _mm256_cvtph_ps(hv);
        _mm256_storeu_ps(dst + i, fv);
        acc = _mm256_fmadd_ps(fv, fv, acc);
    }
    double ssq = (double) hsum_f32_avx2(acc);
    for (; i < n; ++i) {
        const float v = fp16_to_f32(src[i]);
        dst[i] = v;
        ssq += (double) v * v;
    }
    const float inv = 1.0f / std::sqrt((float) (ssq / n) + 1e-6f);
    const __m256 invv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_loadu_ps(dst + i), invv));
    }
    for (; i < n; ++i) dst[i] *= inv;
}

INK2_ORACLE_TARGET("avx2,f16c,fma")
static float rmsnorm_f32_avx2(const float * __restrict x, float * __restrict y, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(v, v, acc);
    }
    double ssq = (double) hsum_f32_avx2(acc);
    for (; i < n; ++i) ssq += (double) x[i] * x[i];
    const float inv = 1.0f / std::sqrt((float) (ssq / n) + 1e-6f);
    const __m256 invv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), invv));
    }
    for (; i < n; ++i) y[i] = x[i] * inv;
    return inv;
}

INK2_ORACLE_TARGET("avx2,f16c,fma")
static float quantize_f32_to_u8_avx2(const float * __restrict src, uint8_t * __restrict dst, int n) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_set1_ps(1e-6f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 a = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i));
        vmax = _mm256_max_ps(vmax, a);
    }
    __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(1, 0, 3, 2)));
    m4 = _mm_max_ps(m4, _mm_shuffle_ps(m4, m4, _MM_SHUFFLE(2, 3, 0, 1)));
    float amax = _mm_cvtss_f32(m4);
    for (; i < n; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float sc = amax / 127.0f;
    const float inv = 127.0f / amax;
    const __m256 invv = _mm256_set1_ps(inv);
    const __m256 c128 = _mm256_set1_ps(128.0f);
    const __m256 c0 = _mm256_setzero_ps();
    const __m256 c255 = _mm256_set1_ps(255.0f);
    const __m256i shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    i = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 v = _mm256_fmadd_ps(_mm256_loadu_ps(src + i), invv, c128);
        const __m256 cl = _mm256_min_ps(c255, _mm256_max_ps(c0, v));
        const __m256i iv = _mm256_cvtps_epi32(cl);
        const __m256i pk = _mm256_shuffle_epi8(iv, shuf);
        const uint32_t lo = (uint32_t) _mm256_extract_epi32(pk, 0);
        const uint32_t hi = (uint32_t) _mm256_extract_epi32(pk, 4);
        std::memcpy(dst + i, &lo, 4);
        std::memcpy(dst + i + 4, &hi, 4);
    }
    for (; i < n; ++i) {
        const int q = (int) std::lrintf(src[i] * inv) + 128;
        dst[i] = (uint8_t) (q < 0 ? 0 : (q > 255 ? 255 : q));
    }
    return sc;
}
#endif

static std::vector<int> pick_oracle_cpus(int need) {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t cur_set;
    CPU_ZERO(&cur_set);
    const bool have_cur = (sched_getaffinity(0, sizeof(cur_set), &cur_set) == 0);
    std::vector<int> preferred, fallback;
    std::vector<int> seen_cores;
    for (int cpu = 0; cpu < 1024; ++cpu) {
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/core_id", cpu);
        std::ifstream f(path);
        if (!f) continue;
        int cid = -1;
        f >> cid;
        if (cid < 0) continue;
        // Skip sibling SMT threads of already-picked physical cores
        if (std::find(seen_cores.begin(), seen_cores.end(), cid) != seen_cores.end()) continue;
        seen_cores.push_back(cid);
        // Reserve caller-restricted cores (e.g. engine loop core 0) when free cores exist
        if (have_cur && CPU_ISSET(cpu, &cur_set) && CPU_COUNT(&cur_set) <= 2) {
            fallback.push_back(cpu);
        } else {
            preferred.push_back(cpu);
        }
    }
    for (int c : preferred) if ((int) out.size() < need) out.push_back(c);
    for (int c : fallback) if ((int) out.size() < need) out.push_back(c);
#endif
    (void) need;
    return out;
}

static void pin_self_to_cpu(int cpu) {
#if defined(__linux__)
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void) cpu;
#endif
}

} // namespace

struct ConveyorRuntime::Impl {
    OracleConfig cfg;
    OracleHostIO * io = nullptr;
    OracleBatchIO * bio = nullptr;
    I2O2Model coda_m;
    I2O2Model pre_m;
    bool use_vnni = false;
    bool use_avx2_f16c = false;
    std::vector<int> cpu_pins;

    std::atomic<bool> stop{false};
    std::atomic<bool> req_active{false};
    std::atomic<bool> bench_busy{false};
    std::mutex mu;
    std::condition_variable cv;

    int nthreads = 1;
    std::vector<std::thread> workers;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> helpers_done{0};

    // Active parallel job descriptor for worker helpers
    enum JobKind {
        JOB_MAT = 0,
        JOB_HEAD_H1 = 1,
        JOB_HEAD_OUT = 2,
        JOB_MAT_BATCH = 3,
        JOB_HEAD_H1_BATCH = 4,
        JOB_HEAD_OUT_BATCH = 5
    } job_kind = JOB_MAT;
    const Q8Mat * j_mat = nullptr;
    const uint8_t * j_x = nullptr;
    const float * j_bias = nullptr;
    const float * j_res = nullptr;
    float * j_y = nullptr;
    int j_rows = 0;
    float j_act = 0.0f;
    bool j_silu = false;
    int j_T = 1;
    int j_ld_res = 0;
    int j_ld_y = 0;
    const float * j_act_sc = nullptr;

    const I2O2Model * j_mod = nullptr;
    const uint8_t * j_mod_u8 = nullptr; // [ORACLE_NL * T_batch * t_dim]
    const float * j_mod_sc = nullptr;   // [ORACLE_NL * T_batch]
    const uint8_t * j_hh_u8 = nullptr;  // [ORACLE_NL * T_batch * Lh]
    const float * j_hh_sc = nullptr;    // [ORACLE_NL * T_batch]

    // Causal state for Coda and Prelude history
    float coda_last[ORACLE_NL * ORACLE_NE] = {};
    float coda_ema[ORACLE_NL * ORACLE_NE] = {};
    int32_t coda_prev_pos = -999;

    float pre_last[ORACLE_NL * ORACLE_NE] = {};
    float pre_ema[ORACLE_NL * ORACLE_NE] = {};
    int32_t pre_prev_pos = -999;

    int32_t commit_prev_pos = -999;

    uint32_t handled_coda_seq = 0;
    uint32_t handled_pre_seq = 0;

    // Single-row + batched scratch buffers (sized to ORACLE_BATCH_MAX x max model dims)
    std::vector<float> x_f32, t0, rn, rm, tn, h_buf, z_buf;
    std::vector<uint8_t> x_u8, act_u8, mod_u8, hh_u8;
    std::vector<float> mod_sc, hh_sc, x_sc_b, act_sc_b;

    // Stats guarded cleanly
    mutable std::mutex stats_mu;
    OracleCpuStats stats;
    uint8_t last_coda_pred[ORACLE_NL * ORACLE_NE] = {};
    bool have_last_coda_pred = false;
    uint8_t last_pre_pred[ORACLE_NL * ORACLE_NE] = {};
    bool have_last_pre_pred = false;

    void call_mat_batch(const Q8Mat & m, const uint8_t * x, const float * b, const float * res,
                        float * y, int r0, int r1, const float * sc, bool silu, int T, int ld_res, int ld_y) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_vnni) {
            gemm_vnni_batch_rows(m, x, b, res, y, r0, r1, sc, silu, T, ld_res, ld_y);
            return;
        }
#endif
        gemm_scalar_batch_rows(m, x, b, res, y, r0, r1, sc, silu, T, ld_res, ld_y);
    }

    void run_slice(int t) const {
        const auto call_mat = [&](const Q8Mat & m, const uint8_t * x, const float * b, const float * res,
                                  float * y, int r0, int r1, float sc, bool silu) {
#if defined(__x86_64__) || defined(_M_X64)
            if (use_vnni) {
                gemv_vnni_rows(m, x, b, res, y, r0, r1, sc, silu);
                return;
            }
#endif
            gemv_scalar_rows(m, x, b, res, y, r0, r1, sc, silu);
        };
        if (job_kind == JOB_MAT) {
            const int r0 = (j_rows * t) / nthreads;
            const int r1 = (j_rows * (t + 1)) / nthreads;
            call_mat(*j_mat, j_x, j_bias, j_res, j_y, r0, r1, j_act, j_silu);
        } else if (job_kind == JOB_MAT_BATCH) {
            const int r0 = (j_rows * t) / nthreads;
            const int r1 = (j_rows * (t + 1)) / nthreads;
            call_mat_batch(*j_mat, j_x, j_bias, j_res, j_y, r0, r1, j_act_sc, j_silu, j_T, j_ld_res, j_ld_y);
        } else if (job_kind == JOB_HEAD_H1) {
            const int lh = j_mod->lh;
            const int t_dim = j_mod->t_dim;
            const int tot = ORACLE_NL * lh;
            const int r0 = (tot * t) / nthreads;
            const int r1 = (tot * (t + 1)) / nthreads;
            for (int r = r0; r < r1;) {
                const int l = r / lh;
                const int lr0 = r - l * lh;
                const int lr1 = std::min(lh, r1 - l * lh);
                call_mat(j_mod->wh1[l], j_mod_u8 + (size_t) l * t_dim, j_mod->bh1[l].data(), nullptr,
                         j_y + (size_t) l * lh, lr0, lr1, j_mod_sc[l], true);
                r += (lr1 - lr0);
            }
        } else if (job_kind == JOB_HEAD_H1_BATCH) {
            const int lh = j_mod->lh;
            const int t_dim = j_mod->t_dim;
            const int T = j_T;
            const int tot = ORACLE_NL * lh;
            const int r0 = (tot * t) / nthreads;
            const int r1 = (tot * (t + 1)) / nthreads;
            for (int r = r0; r < r1;) {
                const int l = r / lh;
                const int lr0 = r - l * lh;
                const int lr1 = std::min(lh, r1 - l * lh);
                call_mat_batch(j_mod->wh1[l], j_mod_u8 + (size_t) l * T * t_dim, j_mod->bh1[l].data(), nullptr,
                               j_y + (size_t) l * T * lh, lr0, lr1, j_mod_sc + (size_t) l * T, true, T, lh, lh);
                r += (lr1 - lr0);
            }
        } else if (job_kind == JOB_HEAD_OUT) {
            const int t_dim = j_mod->t_dim;
            const int lh = j_mod->lh;
            const int tot = ORACLE_NL * ORACLE_NE;
            const int r0 = (tot * t) / nthreads;
            const int r1 = (tot * (t + 1)) / nthreads;
            for (int r = r0; r < r1;) {
                const int l = r / ORACLE_NE;
                const int lr0 = r - l * ORACLE_NE;
                const int lr1 = std::min(ORACLE_NE, r1 - l * ORACLE_NE);
                const int off = l * ORACLE_NE;
                // Compute Wskip * mod + bh2 + gate_bias -> j_y, then add Wh2 * hh -> j_y, then sigmoid
                call_mat(j_mod->wskip[l], j_mod_u8 + (size_t) l * t_dim, j_mod->bh2_all.data() + off, nullptr,
                         j_y + off, lr0, lr1, j_mod_sc[l], false);
                call_mat(j_mod->wh2[l], j_hh_u8 + (size_t) l * lh, j_mod->gate_bias.data() + off,
                         j_y + off, j_y + off, lr0, lr1, j_hh_sc[l], false);
                for (int e = lr0; e < lr1; ++e) {
                    const float z = j_y[off + e];
                    j_y[off + e] = 1.0f / (1.0f + std::exp(-z));
                }
                r += (lr1 - lr0);
            }
        } else {
            const int t_dim = j_mod->t_dim;
            const int lh = j_mod->lh;
            const int T = j_T;
            const int tot = ORACLE_NL * ORACLE_NE;
            const int r0 = (tot * t) / nthreads;
            const int r1 = (tot * (t + 1)) / nthreads;
            for (int r = r0; r < r1;) {
                const int l = r / ORACLE_NE;
                const int lr0 = r - l * ORACLE_NE;
                const int lr1 = std::min(ORACLE_NE, r1 - l * ORACLE_NE);
                const int off_b = l * ORACLE_NE;
                float * y_base = j_y + (size_t) l * T * ORACLE_NE;
                call_mat_batch(j_mod->wskip[l], j_mod_u8 + (size_t) l * T * t_dim, j_mod->bh2_all.data() + off_b,
                               nullptr, y_base, lr0, lr1, j_mod_sc + (size_t) l * T, false, T, ORACLE_NE, ORACLE_NE);
                call_mat_batch(j_mod->wh2[l], j_hh_u8 + (size_t) l * T * lh, j_mod->gate_bias.data() + off_b,
                               y_base, y_base, lr0, lr1, j_hh_sc + (size_t) l * T, false, T, ORACLE_NE, ORACLE_NE);
                for (int row = 0; row < T; ++row) {
                    float * yr = y_base + (size_t) row * ORACLE_NE;
                    for (int e = lr0; e < lr1; ++e) {
                        const float z = yr[e];
                        yr[e] = 1.0f / (1.0f + std::exp(-z));
                    }
                }
                r += (lr1 - lr0);
            }
        }
    }

    void dispatch(JobKind kind) {
        job_kind = kind;
        if (nthreads <= 1) {
            run_slice(0);
            return;
        }
        helpers_done.store(0, std::memory_order_release);
        job_gen.fetch_add(1, std::memory_order_release);
        if (!req_active.load(std::memory_order_relaxed)) cv.notify_all();
        run_slice(0);
        while (helpers_done.load(std::memory_order_acquire) < nthreads - 1) {
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

    float call_quant_u8(const float * src, uint8_t * dst, int n) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_f16c) return quantize_f32_to_u8_avx2(src, dst, n);
#endif
        return quantize_f32_to_u8(src, dst, n);
    }

    void call_rmsnorm(const float * x, float * y, int n) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_f16c) { rmsnorm_f32_avx2(x, y, n); return; }
#endif
        rmsnorm_f32(x, y, n);
    }

    void forward_i2o2(const I2O2Model & m, int d_used) {
        const float x_sc = call_quant_u8(x_f32.data(), x_u8.data(), d_used);
        j_mat = &m.w_in; j_x = x_u8.data(); j_bias = m.b_in.data(); j_res = nullptr;
        j_y = t0.data(); j_rows = m.t_dim; j_act = x_sc; j_silu = true;
        dispatch(JOB_MAT);

        for (int d = 0; d < m.depth; ++d) {
            call_rmsnorm(t0.data(), rn.data(), m.t_dim);
            const float rn_sc = call_quant_u8(rn.data(), act_u8.data(), m.t_dim);
            j_mat = &m.wr1[d]; j_x = act_u8.data(); j_bias = m.br1[d].data(); j_res = nullptr;
            j_y = rm.data(); j_rows = m.t_dim; j_act = rn_sc; j_silu = true;
            dispatch(JOB_MAT);

            const float rm_sc = call_quant_u8(rm.data(), act_u8.data(), m.t_dim);
            j_mat = &m.wr2[d]; j_x = act_u8.data(); j_bias = m.br2[d].data(); j_res = t0.data();
            j_y = t0.data(); j_rows = m.t_dim; j_act = rm_sc; j_silu = false;
            dispatch(JOB_MAT);
        }

        call_rmsnorm(t0.data(), tn.data(), m.t_dim);
        for (int l = 0; l < ORACLE_NL; ++l) {
            const float * g = m.gamma.data() + (size_t) l * m.t_dim;
            const float * b = m.beta.data() + (size_t) l * m.t_dim;
            for (int k = 0; k < m.t_dim; ++k) rn[k] = g[k] * tn[k] + b[k];
            mod_sc[l] = call_quant_u8(rn.data(), mod_u8.data() + (size_t) l * m.t_dim, m.t_dim);
        }

        j_mod = &m; j_mod_u8 = mod_u8.data(); j_mod_sc = mod_sc.data(); j_y = h_buf.data();
        dispatch(JOB_HEAD_H1);

        for (int l = 0; l < ORACLE_NL; ++l) {
            hh_sc[l] = call_quant_u8(h_buf.data() + (size_t) l * m.lh, hh_u8.data() + (size_t) l * m.lh, m.lh);
        }

        j_hh_u8 = hh_u8.data(); j_hh_sc = hh_sc.data(); j_y = z_buf.data();
        dispatch(JOB_HEAD_OUT);
    }

    void forward_i2o2_batch(const I2O2Model & m, int d_used, int T) {
        const int td = m.t_dim;
        const int lh = m.lh;
        for (int t = 0; t < T; ++t) {
            x_sc_b[t] = call_quant_u8(x_f32.data() + (size_t) t * d_used, x_u8.data() + (size_t) t * d_used, d_used);
        }
        j_mat = &m.w_in; j_x = x_u8.data(); j_bias = m.b_in.data(); j_res = nullptr;
        j_y = t0.data(); j_rows = td; j_act_sc = x_sc_b.data(); j_silu = true;
        j_T = T; j_ld_res = td; j_ld_y = td;
        dispatch(JOB_MAT_BATCH);

        for (int d = 0; d < m.depth; ++d) {
            for (int t = 0; t < T; ++t) {
                call_rmsnorm(t0.data() + (size_t) t * td, rn.data() + (size_t) t * td, td);
                act_sc_b[t] = call_quant_u8(rn.data() + (size_t) t * td, act_u8.data() + (size_t) t * td, td);
            }
            j_mat = &m.wr1[d]; j_x = act_u8.data(); j_bias = m.br1[d].data(); j_res = nullptr;
            j_y = rm.data(); j_rows = td; j_act_sc = act_sc_b.data(); j_silu = true;
            dispatch(JOB_MAT_BATCH);

            for (int t = 0; t < T; ++t) {
                act_sc_b[t] = call_quant_u8(rm.data() + (size_t) t * td, act_u8.data() + (size_t) t * td, td);
            }
            j_mat = &m.wr2[d]; j_x = act_u8.data(); j_bias = m.br2[d].data(); j_res = t0.data();
            j_y = t0.data(); j_rows = td; j_act_sc = act_sc_b.data(); j_silu = false;
            dispatch(JOB_MAT_BATCH);
        }

        for (int t = 0; t < T; ++t) {
            call_rmsnorm(t0.data() + (size_t) t * td, tn.data() + (size_t) t * td, td);
        }
        for (int l = 0; l < ORACLE_NL; ++l) {
            const float * g = m.gamma.data() + (size_t) l * td;
            const float * b = m.beta.data() + (size_t) l * td;
            for (int t = 0; t < T; ++t) {
                const float * tnt = tn.data() + (size_t) t * td;
                float * rnt = rn.data();
                for (int k = 0; k < td; ++k) rnt[k] = g[k] * tnt[k] + b[k];
                mod_sc[(size_t) l * T + t] = call_quant_u8(rnt, mod_u8.data() + ((size_t) l * T + t) * td, td);
            }
        }

        j_mod = &m; j_mod_u8 = mod_u8.data(); j_mod_sc = mod_sc.data(); j_y = h_buf.data();
        j_T = T;
        dispatch(JOB_HEAD_H1_BATCH);

        for (int l = 0; l < ORACLE_NL; ++l) {
            for (int t = 0; t < T; ++t) {
                const size_t idx = (size_t) l * T + t;
                hh_sc[idx] = call_quant_u8(h_buf.data() + idx * lh, hh_u8.data() + idx * lh, lh);
            }
        }

        j_hh_u8 = hh_u8.data(); j_hh_sc = hh_sc.data(); j_y = z_buf.data();
        dispatch(JOB_HEAD_OUT_BATCH);
    }

    void copy_norm_fp16(const uint16_t * src, float * dst) const {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx2_f16c) { copy_norm_fp16_avx2(src, dst, ORACLE_H); return; }
#endif
        double ssq = 0.0;
        for (int i = 0; i < ORACLE_H; ++i) {
            const float v = fp16_to_f32(src[i]);
            dst[i] = v;
            ssq += (double) v * v;
        }
        const float inv = 1.0f / std::sqrt((float) (ssq / ORACLE_H) + 1e-6f);
        for (int i = 0; i < ORACLE_H; ++i) dst[i] *= inv;
    }

    static void update_hist_from_ids(const uint8_t ids[ORACLE_NL][ORACLE_TOPK], float * last, float * ema) {
        for (int i = 0; i < ORACLE_NL * ORACLE_NE; ++i) {
            last[i] = 0.0f;
            ema[i] *= 0.70f;
        }
        for (int li = 0; li < ORACLE_NL; ++li) {
            for (int k = 0; k < ORACLE_TOPK; ++k) {
                const int e = (int) ids[li][k];
                if (e >= 0 && e < ORACLE_NE) {
                    const int idx = li * ORACLE_NE + e;
                    last[idx] = 1.0f;
                    ema[idx] = std::min(1.0f, ema[idx] + 0.30f);
                }
            }
        }
    }

    int build_plan_batch(bool coda_side, int T, const uint32_t res_bits[ORACLE_NL * 4], bool have_res,
                         OraclePlan & plan, uint32_t seq, uint8_t pred_out[ORACLE_NL * ORACLE_NE],
                         bool pre_stage2 = false) const {
        struct Cand { float score; float p_any; int li, e; };
        Cand cands[ORACLE_NL * ORACLE_NE];
        int nc = 0;
        const size_t max_bytes = pre_stage2 ? cfg.max_pre2_bytes : (coda_side ? cfg.max_coda_bytes : cfg.max_pre_bytes);
        const float pre_th = pre_stage2 ? cfg.tau_pre2 : cfg.tau_pre;
        for (int li = 0; li < ORACLE_NL; ++li) {
            const float th = coda_side ? ((li < 2) ? cfg.tau_coda_nv : cfg.tau_coda_mx) : pre_th;
            const float * l_base = z_buf.data() + (size_t) li * T * ORACLE_NE;
            for (int e = 0; e < ORACLE_NE; ++e) {
                float p_miss_all = 1.0f;
                float p_sum = 0.0f;
                for (int t = 0; t < T; ++t) {
                    const float pt = l_base[(size_t) t * ORACLE_NE + e];
                    p_miss_all *= (1.0f - pt);
                    p_sum += pt;
                }
                const float p_any = 1.0f - p_miss_all;
                const float bscore = std::min(2.0f, std::max(p_any, 0.5f * p_sum));
                plan.layer_bonus[li * ORACLE_NE + e] = (p_any >= 0.10f) ? (cfg.evict_bonus_w * bscore) : 0.0f;
                if (pre_stage2 && li == 0) continue;   // L0 runs immediately; reserve Stage 2 bandwidth for L1..L5
                if (max_bytes == 0) continue;
                const bool is_res = have_res && ((res_bits[li * 4 + (e >> 5)] >> (e & 31)) & 1u) != 0;
                if (!is_res && p_any >= th) {
                    // Weight NV slightly favorably vs MX on marginal scores in batched coda
                    const float byte_w = (coda_side && li >= 2) ? 0.85f : 1.0f;
                    cands[nc++] = {p_any * byte_w, p_any, li, e};
                }
            }
        }
        std::sort(cands, cands + nc, [](const Cand & a, const Cand & b) { return a.score > b.score; });

        std::vector<Cand> chosen;
        chosen.reserve(ORACLE_PF_MAX);
        int per_l[ORACLE_NL] = {};
        size_t bytes = 0, mx_bytes = 0;
        const size_t max_mx = (coda_side && cfg.max_coda_mx_bytes > 0) ? cfg.max_coda_mx_bytes : max_bytes;
        if (pred_out) std::memset(pred_out, 0, ORACLE_NL * ORACLE_NE);
        for (int i = 0; i < nc && (int) chosen.size() < ORACLE_PF_MAX; ++i) {
            const int li = cands[i].li;
            const bool is_mx = coda_side && li >= 2;
            const size_t eb = is_mx ? MX_BYTES_CONST : NV_BYTES_CONST;
            const int lcap = coda_side ? (is_mx ? cfg.max_coda_mx_per_l : cfg.max_coda_nv_per_l) : cfg.max_pre_per_l;
            if (per_l[li] >= lcap || bytes + eb > max_bytes) continue;
            if (is_mx && mx_bytes + eb > max_mx) continue;
            chosen.push_back(cands[i]);
            if (pred_out) pred_out[li * ORACLE_NE + cands[i].e] = 1;
            ++per_l[li];
            bytes += eb;
            if (is_mx) mx_bytes += eb;
        }
        // Emit selected candidates in earliest-deadline layer order to maximize overlapped hits
        std::sort(chosen.begin(), chosen.end(), [](const Cand & a, const Cand & b) {
            return a.li != b.li ? (a.li < b.li) : (a.p_any > b.p_any);
        });
        const int out_n = (int) chosen.size();
        const int l_off = coda_side ? 18 : 0;
        for (int i = 0; i < out_n; ++i) {
            plan.cand_key[i] = (uint16_t) ((l_off + chosen[i].li) * ORACLE_NE + chosen[i].e);
            plan.cand_prob[i] = chosen[i].p_any;
        }
        plan.n_cand = out_n;
        std::atomic_thread_fence(std::memory_order_release);
        plan.ready_seq = seq;
        return out_n;
    }

    void handle_coda(uint32_t seq) {
        const double t_start = now_us();
        const int32_t cur_pos = io->coda_pos;
        if (cur_pos != coda_prev_pos + 1) {
            std::memset(coda_last, 0, sizeof(coda_last));
            std::memset(coda_ema, 0, sizeof(coda_ema));
            have_last_coda_pred = false;
        } else {
            // Update coda history with the previous step's actual Coda ids (captured at tap6).
            uint8_t prev_ids[ORACLE_NL][ORACLE_TOPK];
            std::memcpy(prev_ids, io->coda_ids_hist, sizeof(prev_ids));
            if (have_last_coda_pred) {
                uint64_t hit = 0, tot = 0;
                for (int li = 0; li < ORACLE_NL; ++li) {
                    bool sel[ORACLE_NE] = {};
                    for (int k = 0; k < ORACLE_TOPK; ++k) sel[prev_ids[li][k] & (ORACLE_NE - 1)] = true;
                    for (int e = 0; e < ORACLE_NE; ++e) {
                        if (last_coda_pred[li * ORACLE_NE + e]) {
                            ++tot;
                            if (sel[e]) ++hit;
                        }
                    }
                }
                std::lock_guard<std::mutex> lk(stats_mu);
                stats.coda_hist_useful += hit;
                stats.coda_hist_total += tot;
            }
            update_hist_from_ids(prev_ids, coda_last, coda_ema);
        }
        coda_prev_pos = cur_pos;

        const int n_taps = (coda_m.d_in == 4608) ? 1 : 2;
        copy_norm_fp16(io->coda_h0, x_f32.data());
        if (n_taps == 2) copy_norm_fp16(io->coda_h1, x_f32.data() + ORACLE_H);
        const int off_hist = n_taps * ORACLE_H;
        std::memcpy(x_f32.data() + off_hist, coda_last, ORACLE_NL * ORACLE_NE * 4);
        std::memcpy(x_f32.data() + off_hist + ORACLE_NL * ORACLE_NE, coda_ema, ORACLE_NL * ORACLE_NE * 4);
        float * cur_pre = x_f32.data() + off_hist + 2 * ORACLE_NL * ORACLE_NE;
        std::memset(cur_pre, 0, ORACLE_NL * ORACLE_NE * 4);
        for (int li = 0; li < ORACLE_NL; ++li) {
            for (int k = 0; k < ORACLE_TOPK; ++k) {
                const int e = (int) io->pre_ids_for_coda[li][k];
                if (e >= 0 && e < ORACLE_NE) cur_pre[li * ORACLE_NE + e] = 1.0f;
            }
        }

        forward_i2o2(coda_m, coda_m.d_in);

        const int out_n = build_plan_batch(true, 1, io->coda_res_bits, io->coda_have_res != 0,
                                           io->plan_coda, seq, last_coda_pred);
        have_last_coda_pred = true;

        const double dt = now_us() - t_start;
        std::lock_guard<std::mutex> lk(stats_mu);
        ++stats.coda_runs;
        stats.coda_us_sum += dt;
        stats.coda_cand_sum += (uint64_t) out_n;
    }

    void handle_pre(uint32_t seq) {
        const double t_start = now_us();
        const int32_t cur_pos = io->pre_pos;
        if (cur_pos != pre_prev_pos + 1) {
            std::memset(pre_last, 0, sizeof(pre_last));
            std::memset(pre_ema, 0, sizeof(pre_ema));
            have_last_pre_pred = false;
        }
        uint8_t cur_pre_ids[ORACLE_NL][ORACLE_TOPK];
        std::memcpy(cur_pre_ids, io->pre_ids_hist, sizeof(cur_pre_ids));
        if (cur_pos == pre_prev_pos + 1 && have_last_pre_pred) {
            uint64_t hit = 0, tot = 0;
            for (int li = 0; li < ORACLE_NL; ++li) {
                bool sel[ORACLE_NE] = {};
                for (int k = 0; k < ORACLE_TOPK; ++k) sel[cur_pre_ids[li][k] & (ORACLE_NE - 1)] = true;
                for (int e = 0; e < ORACLE_NE; ++e) {
                    if (last_pre_pred[li * ORACLE_NE + e]) {
                        ++tot;
                        if (sel[e]) ++hit;
                    }
                }
            }
            std::lock_guard<std::mutex> lk(stats_mu);
            stats.pre_hist_useful += hit;
            stats.pre_hist_total += tot;
        }
        pre_prev_pos = cur_pos;
        update_hist_from_ids(cur_pre_ids, pre_last, pre_ema);

        copy_norm_fp16(io->pre_h, x_f32.data());
        std::memcpy(x_f32.data() + ORACLE_H, pre_last, ORACLE_NL * ORACLE_NE * 4);
        std::memcpy(x_f32.data() + ORACLE_H + ORACLE_NL * ORACLE_NE, pre_ema, ORACLE_NL * ORACLE_NE * 4);

        forward_i2o2(pre_m, pre_m.d_in);

        const int out_n = build_plan_batch(false, 1, io->pre_res_bits, io->pre_have_res != 0,
                                           io->plan_pre, seq, last_pre_pred);
        have_last_pre_pred = true;

        const double dt = now_us() - t_start;
        std::lock_guard<std::mutex> lk(stats_mu);
        ++stats.pre_runs;
        stats.pre_us_sum += dt;
        stats.pre_cand_sum += (uint64_t) out_n;
    }

    void handle_coda_batch(uint32_t seq) {
        const double t_start = now_us();
        const int T = std::clamp((int) bio->coda_T, 1, ORACLE_BATCH_MAX);
        const int n_taps = (coda_m.d_in == 4608) ? 1 : 2;
        const int off_hist = n_taps * ORACLE_H;
        const int stride = coda_m.d_in;
        constexpr int HL = ORACLE_NL * ORACLE_NE;
        const bool have_hist = (bio->coda_pos == commit_prev_pos + 1);
        for (int t = 0; t < T; ++t) {
            float * row = x_f32.data() + (size_t) t * stride;
            copy_norm_fp16(bio->coda_h0[t], row);
            if (n_taps == 2) copy_norm_fp16(bio->coda_h1[t], row + ORACLE_H);
            float * dst_last = row + off_hist;
            float * dst_ema = dst_last + HL;
            if (have_hist) {
                if (t == 0) {
                    std::memcpy(dst_last, coda_last, HL * 4);
                    std::memcpy(dst_ema, coda_ema, HL * 4);
                } else {
                    std::memset(dst_last, 0, HL * 4);
                    const float decay_t = std::pow(0.70f, (float) t);
                    for (int i = 0; i < HL; ++i) dst_ema[i] = coda_ema[i] * decay_t;
                }
            } else {
                std::memset(dst_last, 0, 2 * HL * 4);
            }
            float * cur_pre = dst_ema + HL;
            std::memset(cur_pre, 0, HL * 4);
            for (int li = 0; li < ORACLE_NL; ++li) {
                for (int k = 0; k < ORACLE_TOPK; ++k) {
                    const int e = (int) bio->pre_ids[t][li][k];
                    if (e >= 0 && e < ORACLE_NE) cur_pre[li * ORACLE_NE + e] = 1.0f;
                }
            }
        }
        forward_i2o2_batch(coda_m, stride, T);
        const int out_n = build_plan_batch(true, T, bio->coda_res_bits, bio->coda_have_res != 0,
                                           bio->plan_coda, seq, nullptr);
        const double dt = now_us() - t_start;
        std::lock_guard<std::mutex> lk(stats_mu);
        ++stats.coda_runs;
        stats.coda_us_sum += dt;
        stats.coda_cand_sum += (uint64_t) out_n;
    }

    void handle_pre_batch(uint32_t seq) {
        const double t_start = now_us();
        const int T = (pre_m.d_in == 6144 && bio->pre_has_emb) ? std::clamp((int) bio->pre_T, 1, ORACLE_BATCH_MAX) : 1;
        const int stride = pre_m.d_in;
        const int off_hist = (pre_m.d_in == 6144) ? (2 * ORACLE_H) : ORACLE_H;
        constexpr int HL = ORACLE_NL * ORACLE_NE;
        const bool have_hist = (bio->pre_pos == commit_prev_pos + 1);
        // Copy normed tap6(pos-1) once, then reuse across rows t = 0..T-1
        copy_norm_fp16(bio->pre_h, x_f32.data());
        for (int t = 0; t < T; ++t) {
            float * row = x_f32.data() + (size_t) t * stride;
            if (t > 0) std::memcpy(row, x_f32.data(), ORACLE_H * 4);
            if (pre_m.d_in == 6144) {
                if (bio->pre_has_emb) copy_norm_fp16(bio->pre_emb[t], row + ORACLE_H);
                else std::memset(row + ORACLE_H, 0, ORACLE_H * 4);
            }
            float * dst_last = row + off_hist;
            float * dst_ema = dst_last + HL;
            if (have_hist) {
                if (t == 0) {
                    std::memcpy(dst_last, pre_last, HL * 4);
                    std::memcpy(dst_ema, pre_ema, HL * 4);
                } else {
                    std::memset(dst_last, 0, HL * 4);
                    const float decay_t = std::pow(0.70f, (float) t);
                    for (int i = 0; i < HL; ++i) dst_ema[i] = pre_ema[i] * decay_t;
                }
            } else {
                std::memset(dst_last, 0, 2 * HL * 4);
            }
        }
        const bool st2 = (bio->pre_stage2 != 0);
        forward_i2o2_batch(pre_m, stride, T);
        const int out_n = build_plan_batch(false, T, bio->pre_res_bits, bio->pre_have_res != 0,
                                           bio->plan_pre, seq, nullptr, st2);
        const double dt = now_us() - t_start;
        std::lock_guard<std::mutex> lk(stats_mu);
        ++stats.pre_runs;
        stats.pre_us_sum += dt;
        stats.pre_cand_sum += (uint64_t) out_n;
    }

    void coordinator_loop() {
        pin_self_to_cpu(!cpu_pins.empty() ? cpu_pins[0] : -1);
        while (!stop.load(std::memory_order_relaxed)) {
            if (!req_active.load(std::memory_order_acquire)) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return stop.load(std::memory_order_relaxed) || req_active.load(std::memory_order_acquire);
                });
                continue;
            }
            if (bench_busy.load(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                continue;
            }
            if (bio) {
                const uint32_t cs = bio->coda_seq;
                if (coda_m.valid && cfg.enable_coda && cs != handled_coda_seq) {
                    handled_coda_seq = cs;
                    handle_coda_batch(cs);
                }
                const uint32_t ps = bio->pre_seq;
                if (pre_m.valid && cfg.enable_pre && ps != handled_pre_seq) {
                    handled_pre_seq = ps;
                    handle_pre_batch(ps);
                }
            } else {
                const uint32_t cs = io->coda_seq;
                if (coda_m.valid && cfg.enable_coda && cs != handled_coda_seq) {
                    handled_coda_seq = cs;
                    handle_coda(cs);
                }
                const uint32_t ps = io->pre_seq;
                if (pre_m.valid && cfg.enable_pre && ps != handled_pre_seq) {
                    handled_pre_seq = ps;
                    handle_pre(ps);
                }
            }
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
    }

    void helper_loop(int tid) {
        pin_self_to_cpu(tid < (int) cpu_pins.size() ? cpu_pins[tid] : -1);
        uint64_t local_gen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            if (!req_active.load(std::memory_order_acquire) &&
                job_gen.load(std::memory_order_acquire) == local_gen) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() {
                    return stop.load(std::memory_order_relaxed) ||
                           req_active.load(std::memory_order_acquire) ||
                           job_gen.load(std::memory_order_acquire) != local_gen;
                });
                continue;
            }
            const uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g != local_gen) {
                local_gen = g;
                if (stop.load(std::memory_order_relaxed)) break;
                run_slice(tid);
                helpers_done.fetch_add(1, std::memory_order_release);
            } else {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
    }
};

ConveyorRuntime::ConveyorRuntime() = default;
ConveyorRuntime::~ConveyorRuntime() { shutdown(); }

bool ConveyorRuntime::init(const OracleConfig & cfg, OracleHostIO * io, const float * router_bias_12x128,
                           OracleBatchIO * batch_io) {
    shutdown();
    cfg_ = cfg;
    impl_ = new Impl();
    impl_->cfg = cfg;
    impl_->io = io;
    impl_->bio = batch_io;
#if defined(_MSC_VER) && defined(_M_X64)
    int cpu[4];
    __cpuid(cpu, 0);
    if (cpu[0] >= 7) {
        __cpuidex(cpu, 1, 0);
        const int avx_state = (1 << 27) | (1 << 28); // OSXSAVE and AVX
        if ((cpu[2] & avx_state) == avx_state && (_xgetbv(0) & 6) == 6) {
            const bool f16c = (cpu[2] & (1 << 29)) != 0;
            const bool fma = (cpu[2] & (1 << 12)) != 0;
            __cpuidex(cpu, 7, 0);
            const bool avx2 = (cpu[1] & (1 << 5)) != 0;
            impl_->use_avx2_f16c = avx2 && f16c && fma;
            if (avx2 && cpu[0] >= 1) {
                __cpuidex(cpu, 7, 1);
                impl_->use_vnni = (cpu[0] & (1 << 4)) != 0;
            }
        }
    }
#elif defined(__x86_64__) || defined(_M_X64)
    impl_->use_vnni = __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2");
    impl_->use_avx2_f16c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
#endif
    bool ok = true;
    if (cfg.enable_coda) ok = ok && impl_->coda_m.load(cfg.coda_path, router_bias_12x128 + 6 * ORACLE_NE);
    if (cfg.enable_pre)  ok = ok && impl_->pre_m.load(cfg.pre_path, router_bias_12x128);
    if (!ok) {
        shutdown();
        return false;
    }

    const int bmax = batch_io ? ORACLE_BATCH_MAX : 1;
    const int max_d = std::max(impl_->coda_m.d_in, impl_->pre_m.d_in);
    const int max_t = std::max(impl_->coda_m.t_dim, impl_->pre_m.t_dim);
    const int max_lh = std::max(impl_->coda_m.lh, impl_->pre_m.lh);
    impl_->x_f32.resize((size_t) bmax * (size_t) std::max(1, max_d));
    impl_->x_u8.resize((size_t) bmax * (size_t) std::max(1, max_d));
    impl_->t0.resize((size_t) bmax * (size_t) std::max(1, max_t));
    impl_->rn.resize((size_t) bmax * (size_t) std::max(1, max_t));
    impl_->rm.resize((size_t) bmax * (size_t) std::max(1, max_t));
    impl_->tn.resize((size_t) bmax * (size_t) std::max(1, max_t));
    impl_->act_u8.resize((size_t) bmax * (size_t) std::max(1, max_t));
    impl_->mod_u8.resize((size_t) bmax * ORACLE_NL * (size_t) std::max(1, max_t));
    impl_->mod_sc.resize((size_t) bmax * ORACLE_NL);
    impl_->h_buf.resize((size_t) bmax * ORACLE_NL * (size_t) std::max(1, max_lh));
    impl_->hh_u8.resize((size_t) bmax * ORACLE_NL * (size_t) std::max(1, max_lh));
    impl_->hh_sc.resize((size_t) bmax * ORACLE_NL);
    impl_->z_buf.resize((size_t) bmax * ORACLE_NL * ORACLE_NE);
    impl_->x_sc_b.resize((size_t) bmax);
    impl_->act_sc_b.resize((size_t) bmax);

    const int hw = (int) std::thread::hardware_concurrency();
    impl_->nthreads = std::max(1, std::min(cfg.threads, hw > 0 ? hw : 5));
    impl_->cpu_pins = pick_oracle_cpus(impl_->nthreads);
    impl_->stats.vnni_active = impl_->use_vnni;
    impl_->stats.weight_bytes = impl_->coda_m.i8_bytes() + impl_->pre_m.i8_bytes();

    for (int t = 1; t < impl_->nthreads; ++t) {
        impl_->workers.emplace_back([this, t]() { impl_->helper_loop(t); });
    }
    impl_->workers.emplace_back([this]() { impl_->coordinator_loop(); });
    return true;
}

void ConveyorRuntime::shutdown() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->stop.store(true, std::memory_order_release);
        impl_->req_active.store(false, std::memory_order_release);
        impl_->job_gen.fetch_add(1, std::memory_order_release);
    }
    impl_->cv.notify_all();
    for (auto & w : impl_->workers) {
        if (w.joinable()) w.join();
    }
    delete impl_;
    impl_ = nullptr;
}

void ConveyorRuntime::request_begin() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->req_active.store(true, std::memory_order_release);
    impl_->cv.notify_all();
}

void ConveyorRuntime::request_end() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->req_active.store(false, std::memory_order_release);
    impl_->cv.notify_all();
}

void ConveyorRuntime::reset_stats() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    const bool vnni = impl_->stats.vnni_active;
    const size_t wb = impl_->stats.weight_bytes;
    impl_->stats = OracleCpuStats{};
    impl_->stats.vnni_active = vnni;
    impl_->stats.weight_bytes = wb;
}

OracleCpuStats ConveyorRuntime::get_stats() const {
    if (!impl_) return OracleCpuStats{};
    std::lock_guard<std::mutex> lk(impl_->stats_mu);
    return impl_->stats;
}

void ConveyorRuntime::commit_batch_routes(int32_t pos0, int used) {
    if (!impl_ || !impl_->bio || used <= 0) return;
    if (pos0 != impl_->commit_prev_pos + 1) {
        std::memset(impl_->coda_last, 0, sizeof(impl_->coda_last));
        std::memset(impl_->coda_ema, 0, sizeof(impl_->coda_ema));
        std::memset(impl_->pre_last, 0, sizeof(impl_->pre_last));
        std::memset(impl_->pre_ema, 0, sizeof(impl_->pre_ema));
    }
    const int n = std::min(used, ORACLE_BATCH_MAX);
    for (int r = 0; r < n; ++r) {
        Impl::update_hist_from_ids(impl_->bio->outer_ids[r], impl_->pre_last, impl_->pre_ema);
        Impl::update_hist_from_ids(impl_->bio->outer_ids[r] + ORACLE_NL, impl_->coda_last, impl_->coda_ema);
    }
    impl_->commit_prev_pos = pos0 + n - 1;
}

bool ConveyorRuntime::wait_pre_ready(int max_us) const {
    if (!impl_ || !impl_->bio) return false;
    const uint32_t target = impl_->bio->pre_seq;
    if (target == 0u) return false;
    if (impl_->bio->plan_pre.ready_seq == target) return true;
    const double t0 = now_us();
    while (impl_->bio->plan_pre.ready_seq != target) {
        if ((int) (now_us() - t0) >= max_us) return false;
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#endif
    }
    return true;
}

double ConveyorRuntime::bench_forward_us(bool coda_side, int T, bool shared_batch, int iters, bool cold_flush) {
    if (!impl_) return 0.0;
    const I2O2Model & m = coda_side ? impl_->coda_m : impl_->pre_m;
    if (!m.valid || T <= 0 || T > ORACLE_BATCH_MAX) return 0.0;
    const int d = m.d_in;
    for (int i = 0; i < T * d; ++i) impl_->x_f32[i] = 0.01f * (float) ((i % 97) - 48);
    const bool prev_active = impl_->req_active.load(std::memory_order_acquire);
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->bench_busy.store(true, std::memory_order_release);
        impl_->req_active.store(true, std::memory_order_release);
    }
    impl_->cv.notify_all();
    // Warm up caches on all worker threads before timing
    for (int w = 0; w < 5; ++w) impl_->forward_i2o2_batch(m, d, T);
    std::vector<uint8_t> flush_buf;
    if (cold_flush) flush_buf.assign(32u << 20, 1u);
    auto t0 = std::chrono::steady_clock::now();
    double sum_us = 0.0;
    for (int it = 0; it < iters; ++it) {
        if (cold_flush) {
            for (size_t i = 0; i < flush_buf.size(); i += 64) flush_buf[i] += 1u;
        }
        const auto s0 = std::chrono::steady_clock::now();
        if (shared_batch) {
            impl_->forward_i2o2_batch(m, d, T);
        } else {
            for (int r = 0; r < T; ++r) {
                std::memcpy(impl_->x_f32.data(), impl_->x_f32.data() + (size_t) r * d, (size_t) d * 4);
                impl_->forward_i2o2(m, d);
            }
        }
        const auto s1 = std::chrono::steady_clock::now();
        sum_us += std::chrono::duration<double, std::micro>(s1 - s0).count();
    }
    (void) t0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->req_active.store(prev_active, std::memory_order_release);
        impl_->bench_busy.store(false, std::memory_order_release);
    }
    impl_->cv.notify_all();
    return sum_us / std::max(1, iters);
}

bool ConveyorRuntime::coda_enabled() const { return impl_ && impl_->coda_m.valid && cfg_.enable_coda; }
bool ConveyorRuntime::pre_enabled() const { return impl_ && impl_->pre_m.valid && cfg_.enable_pre; }
bool ConveyorRuntime::pre_needs_emb() const { return impl_ && impl_->pre_m.valid && impl_->pre_m.d_in == 6144; }

} // namespace ink2oracle
