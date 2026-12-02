// tools/inkling2/ink2_engine.cu - Inkling-2-Mini's direct execution path, checked against the fp32 reference.
//
//   * weights resident in their checkpoint form: BF16 dense matrices, NVFP4 experts (layers 0-19:
//     e2m1 pairs, an e4m3 scale per 16, an fp32 factor amax/denominator per expert), MXFP8 experts (layers 20-23: e4m3,
//     a ue8m0 exponent per 32).  Every matrix-vector product reads them as they are, fp32 activations, fp32 sums
//     ("W exact, A16"): nothing is requantized;
//   * the embedding table stays in host RAM (one row per token);
//   * attention: split over 256-position chunks per head with a log-sum-exp merge that adds the per-token sink logit;
//     the relative bias table [24][1024] built per token; KV in fp32 (CBA: fp32 KV, --ctx 8192 by default - int8 KV is
//     T2 step 3); sliding layers keep a 1024-position ring, full layers the whole context;
//   * convolutions with a 3-row history per layer application (48 applications: each loop pass has its own state).
//
//   * one CUDA graph per token (--graph 1, the default): positions on the device, built at the first token.  Build with
//     --default-stream per-thread (the graph is captured on cudaStreamPerThread).
//
//   * the prompt in chunks of --chunk tokens (default 512; 0 = one token at a time through the decode graph): cuBLAS
//     SGEMM in full FP32 for the dense products (fp32 copy of each BF16 matrix made per use), a grouped expert product
//     decoding NVFP4 / MXFP8 on the fly, tiled fp32 attention.  Link -lcublas.
//
// Modes: --tokens IDS | --tokens-file F [--n N] [--dump-logits F] [--ctx N] [--graph 0|1] [--chunk N]; prints prompt /
// decode speed.
#include "safetensors_lite.hpp"
#include "ink2_cpu.hpp"
#include "ink2_embedded.h"
#include "ink2_iq_tables.h"
#include "ink2_image.hpp"
#include "ink2_ngram.hpp"
#include "ink2_native_lowbit.cuh"
#include "ink2_oracle.hpp"

#include <cuda.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>

#include <algorithm>
#include <set>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <thread>
#include <type_traits>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

using ink2::NativeNgramMod;

// serve protocol lines go to the embedded queue when the engine runs inside bel-server
static void ink2_emit(const char * fmt, ...) {
    char buf[8192];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    if (ink2::embedded_active()) {
        ink2::embedded_write_line(buf);
    } else {
        std::fputs(buf, stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    }
}

static bool ink2_read_line(std::string & line) {
    if (ink2::embedded_active()) return ink2::embedded_read_line(line);
    return (bool) std::getline(std::cin, line);
}

using vec = std::vector<float>;
namespace wmma = nvcuda::wmma;
using StFile = bel::safetensors::SafeTensorFile;
using StTensor = bel::safetensors::SafeTensor;
using bel::safetensors::SafeTensor;

constexpr int H = 2304, NL = 24, NQ = 24, NKV = 8, HD = 128, NREP = NQ / NKV, DREL = 16, EXTENT = 1024, WINDOW = 1024;
constexpr int QD = NQ * HD, KVD = NKV * HD;   // 3072, 1024
constexpr int NE = 128, TOPK = 8, FF = 1152, KC = 4, GATE_RANK = 64, VOCAB = 200058, VOCAB_ROWS = 201024;
constexpr int LOOP_BEGIN = 6, LOOP_END = 18, NLOOP = LOOP_END - LOOP_BEGIN, PASSES = 3, BLOCK = 6;
constexpr int LOOP_NV_SLOTS = NLOOP * NE;
constexpr int NCALLS = NL + (PASSES - 1) * NLOOP;
constexpr int MXFP8_FIRST = 20;
constexpr float EPS = 1e-6f, QK_CLIP = 22.627416997969522f, REL_CLIP = 8.0f, LOG_ALPHA = 0.1f, LOG_FLOOR = 8192.0f;

void invalidate_engine_graphs();
void gpu_fetch_enable();
constexpr float GATE_CAP = 4.0f, UP_CAP = 25.0f, ROUTE_SCALE = 8.0f, LOGIT_CAP = 30.0f;
constexpr int CHUNK = 256, CHUNK_SLIDE = 64;   // attention positions per block (64 for sliding window)
int PF_RING_EXTRA = 512;     // = the prefill chunk: a chunk's keys must not evict the window of its first query
constexpr int OFF_GATE = QD, OFF_REL = 2 * QD, OFF_SINK = OFF_REL + NQ * DREL, OFF_K = OFF_SINK + NQ;   // in proj

bool full_layer(int L) { return L % BLOCK == BLOCK - 1; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

// ---------------------------------------------------------------------------------------------------------------------
// Kernels

__device__ __forceinline__ float bf16lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ float e4m3_decode(uint32_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    float r = e == 0 ? (float) m * 0.001953125f : ldexpf(1.0f + (float) m * 0.125f, e - 7);
    if (e == 15 && m == 7) r = __int_as_float(0x7fc00000);
    return (v & 0x80) ? -r : r;
}

__device__ __forceinline__ float warp_sum(float a) {
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
__device__ __forceinline__ float warp_max(float a) {
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    return a;
}

// sum over the block (blockDim.x a multiple of 32, <= 1024); every thread gets the result
__device__ float block_sum(float v) {
    __shared__ float red[32];
    v = warp_sum(v);
    const int w = threadIdx.x / 32, l = threadIdx.x & 31, nw = blockDim.x / 32;
    __syncthreads();
    if (!l) red[w] = v;
    __syncthreads();
    float t = l < nw ? red[l] : 0.0f;
    return warp_sum(t);
}

__device__ float block_max(float v) {
    __shared__ float red[32];
    v = warp_max(v);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, count = blockDim.x / 32;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    return warp_max(lane < count ? red[lane] : -INFINITY);
}

// y[row] = W[row] . x  (BF16 W [N, K], K % 8 == 0), one warp per R rows, x read through __ldg float4.
// Uses one compact base pointer + row stride to keep register usage low.
template <int R, bool SOFTCAP = false>
__device__ __forceinline__ void gemv_bf16_dot(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                              int N, int K, int row0) {
    const int lane = threadIdx.x & 31;
    const size_t ks = (size_t) K / 8;
    const uint4* w0 = reinterpret_cast<const uint4*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 8; i += 32) {
        uint4 v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = __ldg(w0 + (size_t) min(row0 + r, N - 1) * ks + i);
        const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
#pragma unroll
        for (int r = 0; r < R; ++r)
            acc[r] += bf16lo(v[r].x) * a.x + bf16hi(v[r].x) * a.y + bf16lo(v[r].y) * a.z + bf16hi(v[r].y) * a.w +
                      bf16lo(v[r].z) * b.x + bf16hi(v[r].z) * b.y + bf16lo(v[r].w) * b.z + bf16hi(v[r].w) * b.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float t = warp_sum(acc[r]);
        if constexpr (SOFTCAP) t = LOGIT_CAP * tanhf(t / LOGIT_CAP);
        if (!lane && row0 + r < N) y[row0 + r] = t;
    }
}
template <int R, bool SOFTCAP = false>
__device__ __forceinline__ void gemv_bf16_rows(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                               float* __restrict__ y, int N, int K) {
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    gemv_bf16_dot<R, SOFTCAP>(W, x, y, N, K, row0);
}
template <int R, bool SOFTCAP = false>
__global__ void k_gemv_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int N,
                            int K) {
    gemv_bf16_rows<R, SOFTCAP>(W, x, y, N, K);
}
// q / k / v projections with three inputs in one launch: rows [0, b1) . xq, [b1, b2) . xk, [b2, N) . xv (R divides b1 and
// b2: a warp's rows share an input).
template <int R>
__global__ void k_gemv_bf16_qkv(const uint16_t* __restrict__ W, const float* __restrict__ xq, const float* __restrict__ xk,
                                const float* __restrict__ xv, int b1, int b2, float* __restrict__ y, int N, int K) {
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    gemv_bf16_dot<R>(W, row0 < b1 ? xq : row0 < b2 ? xk : xv, y, N, K, row0);
}

// Up to 3 independent message gates per launch (gate j = blockIdx.y, or blockIdx.x for the one-block kernels): the
// q / k / v gates of a layer application are independent, 4 launches instead of 12; same arithmetic per gate.
struct GateArgs {
    const uint16_t* down[3];
    const uint16_t* fg[3];
    const float* x[3];
    const float* m[3];
    float* y[3];
    const float* nw[3];
    float* yn[3];
};
// fg GEMV of gate j: gfg[j] [2H] = fg_j [2H, GATE_RANK] . gdown[j]
template <int R>
__global__ void k_gemv_bf16_gate(GateArgs a, const float* __restrict__ gdown, float* __restrict__ gfg, int N, int K) {
    const int j = blockIdx.y;
    gemv_bf16_rows<R>(a.fg[j], gdown + (size_t) j * GATE_RANK, gfg + (size_t) j * N, N, K);
}
// K=64 gate GEMV: 8 lanes per row keeps all warp threads active with 1 uint4 load each
template <int R>
__global__ void k_gemv_bf16_gate_k64(GateArgs ga, const float* __restrict__ gdown, float* __restrict__ gfg, int N) {
    const int j = blockIdx.y, lane = threadIdx.x & 7;
    const int row0 = (blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8) * R;
    if (row0 >= N) return;
    const uint4* w0 = reinterpret_cast<const uint4*>(ga.fg[j]);
    const float4* x4 = reinterpret_cast<const float4*>(gdown + (size_t) j * GATE_RANK);
    const float4 a = __ldg(x4 + 2 * lane), b = __ldg(x4 + 2 * lane + 1);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint4 v = __ldg(w0 + (size_t) min(row0 + r, N - 1) * 8 + lane);
        acc[r] = bf16lo(v.x) * a.x + bf16hi(v.x) * a.y + bf16lo(v.y) * a.z + bf16hi(v.y) * a.w +
                 bf16lo(v.z) * b.x + bf16hi(v.z) * b.y + bf16lo(v.w) * b.z + bf16hi(v.w) * b.w;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 4);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 2);
        acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], 1);
        if (!lane && row0 + r < N) gfg[(size_t) j * N + row0 + r] = acc[r];
    }
}

__device__ __forceinline__ float e4m3_x16384_alu(uint32_t b) {
    const uint32_t h = ((b & 0x80u) << 8) | ((b & 0x7Fu) << 7);
    return __half2float(*reinterpret_cast<const __half*>(&h)) * 4194304.0f;
}

// e2m1 pair (one byte: low nibble first) -> fp32 values * 2^-14: the nibble's sign/exponent/mantissa bits placed
// in an fp16 (exact, subnormal 0.5 included); the 2^14 goes into the block scale
__device__ __forceinline__ float2 e2m1x2(uint32_t byte) {
    const uint32_t a = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const uint32_t h = ((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
// two e4m3 bytes (in bits 0-7 and 16-23) -> fp32 values * 2^-8 (fp16 placement, exact incl. subnormals)
__device__ __forceinline__ float2 e4m3x2(uint32_t a) {
    const uint32_t h = ((a & 0x00800080u) << 8) | ((a & 0x007F007Fu) << 7);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}

// SoftcappedSwiGLU of one (gate, up) pair (row 2j gate j, 2j+1 up j of the gu buffer)
__device__ __forceinline__ float swiglu1(float g, float u) {
    return (tanhf(g / GATE_CAP) * GATE_CAP) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / UP_CAP) * UP_CAP);
}
// The TOPK selected experts at once (blockIdx.y = k): y[k][row] = W_e[row] . x_k, e = ids[k].
// NVFP4: lane reads 4 bytes = 8 columns (half a 16-column block, its e4m3 scale s[i/2]); the sum times factors[e].
// x is read from global memory through L1 (K x 4 B per expert, shared by the SM's warps): no staging copy, only the
// scale table in shared memory.  Memory-latency bound (ncu: DRAM 67 %, SM 55 %, long-scoreboard stalls); 3090 bench of
// the staged version vs this one: gate_up 41 -> 38 us, down 33 -> 22 us (with ACT below).
// ACT (gate_up, R even): a warp holds rows 2j (gate j) and 2j + 1 (up j) and also writes act[k][j], their SwiGLU, the
// down GEMV's input: computed once per expert instead of once per down block.  Same values, same operations as before.
template <int R, bool ACT = false, bool H16 = false>
__global__ void k_gemv_nvfp4_sel(const uint8_t* const* __restrict__ tab,
                                 const float* __restrict__ factors, const int* __restrict__ ids,
                                 const float* __restrict__ x, int x_stride, float* __restrict__ y, int N, int K,
                                 float* __restrict__ act = nullptr) {
    static_assert(!ACT || R % 2 == 0, "ACT needs the gate / up pair in one warp");
    const int e = ids[blockIdx.y];
    if (e < 0) return;   // handled in the other pass
    __shared__ float e4[256];   // scale table, * 2^14
    for (int i = threadIdx.x; i < 256; i += blockDim.x) e4[i] = e4m3_decode(i) * 16384.0f;
    __syncthreads();
    constexpr int WL = H16 ? 16 : 32;
    const int row0 = (blockIdx.x * (blockDim.x / WL) + threadIdx.x / WL) * R, lane = threadIdx.x & (WL - 1);
    if (row0 >= N) return;
    const uint8_t* W = tab[e];
    if (!W) return;   // computed on the CPU (--cpu-threads): k_cpu_wait writes its output
    const uint8_t* S = W + (size_t) N * (K / 2);
    const uint32_t* w[R];
    const uint8_t* s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint32_t*>(W + row * (K / 2));
        s[r] = S + row * (K / 16);
    }
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * x_stride);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 8; i += WL) {
        uint32_t v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { v[r] = __ldg(w[r] + i); sc[r] = __ldg(s[r] + (i >> 1)); }
        const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 p0 = e2m1x2(v[r] & 0xff), p1 = e2m1x2((v[r] >> 8) & 0xff), p2 = e2m1x2((v[r] >> 16) & 0xff),
                         p3 = e2m1x2(v[r] >> 24);
            const float part = p0.x * a.x + p0.y * a.y + p1.x * a.z + p1.y * a.w + p2.x * b.x + p2.y * b.y +
                               p3.x * b.z + p3.y * b.w;
            acc[r] += part * e4[sc[r]];
        }
    }
    float t[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = acc[r];
        for (int o = WL / 2; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        t[r] = sum * factors[e];
        if (!ACT && !lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t[r];
    }
    if (ACT && !lane)
#pragma unroll
        for (int r = 0; r < R; r += 2)
            if (row0 + r + 1 < N) act[(size_t) blockIdx.y * (N / 2) + (row0 + r) / 2] = swiglu1(t[r], t[r + 1]);
}

// Zero-smem NVFP4 GEMV reading 16-col scale blocks (uint2) with packed low-bit decode
template <int R, bool ACT, int WL>
__global__ void __launch_bounds__(128, 8) k_gemv_nvfp4_u2(
    const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
    const int* __restrict__ ids, const float* __restrict__ x, int x_stride,
    float* __restrict__ y, int N, int K, float* __restrict__ act) {
    const int e = ids[blockIdx.y];
    if (e < 0) return;
    const int row0 = (blockIdx.x * (blockDim.x / WL) + threadIdx.x / WL) * R, lane = threadIdx.x & (WL - 1);
    if (row0 >= N) return;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (K / 2);
    const size_t ks = (size_t) K / 16;
    const uint2* w0 = reinterpret_cast<const uint2*>(W);
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * x_stride);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 1
    for (int i = lane; i < (int) ks; i += WL) {
        uint2 v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = min(row0 + r, N - 1);
            v[r] = __ldg(w0 + row * ks + i);
            sc[r] = __ldg(S + row * ks + i);
        }
        const float4 x0 = __ldg(x4 + 4 * i + 0), x1 = __ldg(x4 + 4 * i + 1);
        const float4 x2 = __ldg(x4 + 4 * i + 2), x3 = __ldg(x4 + 4 * i + 3);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 lo = e2m1_half_bytes(v[r].x);
            const float2 p0 = __half22float2(e2m1_half2<0>(lo)), p1 = __half22float2(e2m1_half2<1>(lo));
            const float2 p2 = __half22float2(e2m1_half2<2>(lo)), p3 = __half22float2(e2m1_half2<3>(lo));
            const uint2 hi = e2m1_half_bytes(v[r].y);
            const float2 q0 = __half22float2(e2m1_half2<0>(hi)), q1 = __half22float2(e2m1_half2<1>(hi));
            const float2 q2 = __half22float2(e2m1_half2<2>(hi)), q3 = __half22float2(e2m1_half2<3>(hi));
            const float part = p0.x * x0.x + p0.y * x0.y + p1.x * x0.z + p1.y * x0.w +
                               p2.x * x1.x + p2.y * x1.y + p3.x * x1.z + p3.y * x1.w +
                               q0.x * x2.x + q0.y * x2.y + q1.x * x2.z + q1.y * x2.w +
                               q2.x * x3.x + q2.y * x3.y + q3.x * x3.z + q3.y * x3.w;
            acc[r] += part * e4m3_x16384_alu(sc[r]);
        }
    }
    float t[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = acc[r];
        for (int o = WL / 2; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        t[r] = sum * factors[e];
        if (!ACT && !lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t[r];
    }
    if (ACT && !lane)
#pragma unroll
        for (int r = 0; r < R; r += 2)
            if (row0 + r + 1 < N) act[(size_t) blockIdx.y * (N / 2) + (row0 + r) / 2] = swiglu1(t[r], t[r + 1]);
}

// MXFP8: lane reads 4 bytes = 4 columns; the ue8m0 exponent per 32 columns (8 words): 2^(s - 127) * 2^8
template <int R, bool ACT = false>
__global__ void k_gemv_mxfp8_sel(const uint8_t* const* __restrict__ tab, const int* __restrict__ ids, const float* __restrict__ x, int x_stride,
                                 float* __restrict__ y, int N, int K, float* __restrict__ act = nullptr) {
    static_assert(!ACT || R % 2 == 0, "ACT needs the gate / up pair in one warp");
    const int e = ids[blockIdx.y];
    if (e < 0) return;   // handled in the other pass
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const uint8_t* W = tab[e];
    if (!W) return;   // computed on the CPU (--cpu-threads)
    const uint8_t* S = W + (size_t) N * K;
    const uint32_t* w[R];
    const uint8_t* s[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint32_t*>(W + row * K);
        s[r] = S + row * (K / 32);
    }
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * x_stride);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 4; i += 32) {
        uint32_t v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { v[r] = __ldg(w[r] + i); sc[r] = __ldg(s[r] + (i >> 3)); }
        const float4 a = __ldg(x4 + i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float2 p01 = e4m3x2((v[r] & 0xffu) | ((v[r] & 0xff00u) << 8));
            const float2 p23 = e4m3x2(((v[r] >> 16) & 0xffu) | ((v[r] & 0xff000000u) >> 8));
            const float part = p01.x * a.x + p01.y * a.y + p23.x * a.z + p23.y * a.w;
            acc[r] += part * exp2f((float) sc[r] - 119.0f);   // 2^(s-127) * 2^8
        }
    }
    float t[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        t[r] = warp_sum(acc[r]);
        if (!ACT && !lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t[r];
    }
    if (ACT && !lane)
#pragma unroll
        for (int r = 0; r < R; r += 2)
            if (row0 + r + 1 < N) act[(size_t) blockIdx.y * (N / 2) + (row0 + r) / 2] = swiglu1(t[r], t[r + 1]);
}

// ---------------------------------------------------------------------------------------------------------------------
// GGUF weights (--model FILE.gguf, llama.cpp's merged inkling2_loop layout): experts gate_up IQ3_S / down IQ4_NL (or
// Q8_0), dense matrices Q8_0 repacked at load into int8 codes [N][K] + fp16 scales [N][K / 32] (lossless).
enum GgType : int { GG_F32 = 0, GG_F16 = 1, GG_Q8_0 = 8, GG_IQ4_NL = 20, GG_IQ3_S = 21, GG_BF16 = 30 };
__device__ uint32_t d_iq3s_grid[512];
__constant__ int8_t c_iq4nl[16];

// 8 weights of one row (row pointer rp, ggml blocks) at columns [kc, kc + 8), kc % 8 == 0; the tables in shared memory
template <int T>
__device__ __forceinline__ void gg_ld8(const uint8_t* __restrict__ rp, int kc, float* w, const uint32_t* grid,
                                       const int8_t* kv) {
    if constexpr (T == GG_IQ3_S) {   // 110 B per 256: d, qs[64], qh[8], signs[32], scales[4]
        const uint8_t* b = rp + (size_t) (kc >> 8) * 110;
        const int ib = (kc & 255) >> 5, il = (kc & 31) >> 3;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
        const float db = d * (float) (1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
        const uint32_t qh = b[66 + ib], sg = b[74 + 4 * ib + il];
        const uint32_t g1 = grid[b[2 + 8 * ib + 2 * il] | ((qh << (8 - 2 * il)) & 256)];
        const uint32_t g2 = grid[b[3 + 8 * ib + 2 * il] | ((qh << (7 - 2 * il)) & 256)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            w[j] = db * (float) ((g1 >> (8 * j)) & 255) * (((sg >> j) & 1) ? -1.0f : 1.0f);
            w[4 + j] = db * (float) ((g2 >> (8 * j)) & 255) * (((sg >> (4 + j)) & 1) ? -1.0f : 1.0f);
        }
    } else if constexpr (T == GG_IQ4_NL) {   // 18 B per 32: d, qs[16] (low nibbles values 0..15, high 16..31)
        const uint8_t* b = rp + (size_t) (kc >> 5) * 18;
        const int o = kc & 31;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t by = b[2 + ((o + j) & 15)];
            w[j] = d * (float) kv[o < 16 ? by & 15u : by >> 4];
        }
    } else {   // Q8_0: 34 B per 32: d, qs[32]
        const uint8_t* b = rp + (size_t) (kc >> 5) * 34;
        const int o = kc & 31;
        const float d = __half2float(*reinterpret_cast<const __half*>(b));
#pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d * (float) (int8_t) b[2 + o + j];
    }
}
__device__ __forceinline__ void gg_tables(uint32_t* grid, int8_t* kv) {
    for (int i = threadIdx.x; i < 512; i += blockDim.x) grid[i] = d_iq3s_grid[i];
    if (threadIdx.x < 16) kv[threadIdx.x] = c_iq4nl[threadIdx.x];
}
// w13 rows of the GGUF are [gate 0..FF) [up FF..2FF); the engine's gu rows interleave them (2j gate j, 2j+1 up j)
__device__ __forceinline__ int gg_perm(int n, int N) { return (n & 1) ? N / 2 + (n >> 1) : n >> 1; }

// selected experts, GGUF formats: y[k][o] = W_e[row(o)] . x_k (row(o) = gg_perm(o) for PERM); W_e = tab[e] (part A:
// the gate_up rows, part B: the down rows of the expert's slot); rb = bytes per row
template <int T, int R, bool SWI, bool PERM>
__global__ void k_gemv_gg_sel(const uint8_t* const* __restrict__ tab, size_t rb, const int* __restrict__ ids,
                              const float* __restrict__ x, int x_stride, float* __restrict__ y, int N, int K) {
    extern __shared__ float sm[];
    float* xs = sm;
    uint32_t* grid = reinterpret_cast<uint32_t*>(sm + K);
    int8_t* kv = reinterpret_cast<int8_t*>(grid + 512);
    const float* xk = x + (size_t) blockIdx.y * x_stride;
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = SWI ? swiglu1(xk[2 * i], xk[2 * i + 1]) : xk[i];
    gg_tables(grid, kv);
    __syncthreads();
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R, lane = threadIdx.x & 31;
    if (row0 >= N) return;
    const uint8_t* W = tab[ids[blockIdx.y]];
    const uint8_t* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int o = min(row0 + r, N - 1);
        rp[r] = W + (size_t) (PERM ? gg_perm(o, N) : o) * rb;
    }
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int kc = lane * 8; kc < K; kc += 256) {
        const float4 a = *reinterpret_cast<const float4*>(xs + kc), b = *reinterpret_cast<const float4*>(xs + kc + 4);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float w[8];
            gg_ld8<T>(rp[r], kc, w, grid, kv);
            acc[r] += w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float t = warp_sum(acc[r]);
        if (!lane && row0 + r < N) y[(size_t) blockIdx.y * N + row0 + r] = t;
    }
}

__constant__ int c_q8w;   // INK2_Q8_WIDE (default: 1 before sm_80): 16-byte loads in the dense Q8 GEMV (0: 8-byte)
#define g_q8_wide (c_q8w)
// dense Q8_0 (repacked): y[row] = W[row] . x, as gemv_bf16_dot (one warp per R rows, x staged)
template <int R>
__device__ __forceinline__ void gemv_q8_dot(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, const float* xs,
                                            float* __restrict__ y, int N, int K, int row0) {
    const int lane = threadIdx.x & 31;
    const uint2* w[R];
    const __half* sc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const size_t row = (size_t) min(row0 + r, N - 1);
        w[r] = reinterpret_cast<const uint2*>(Wq + row * K);
        sc[r] = Ws + row * (K / 32);
    }
    const float4* x4 = reinterpret_cast<const float4*>(xs);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    if (g_q8_wide) {   // 16 codes (one 16-byte load) per lane step, inside one 32-value scale block
        const uint4* w16[R];
#pragma unroll
        for (int r = 0; r < R; ++r) w16[r] = reinterpret_cast<const uint4*>(w[r]);
#pragma unroll 2
        for (int i = lane; i < K / 16; i += 32) {
            uint4 v[R];
            float f[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { v[r] = __ldg(w16[r] + i); f[r] = __half2float(sc[r][i >> 1]); }
            const float4 a = x4[4 * i], b = x4[4 * i + 1], c = x4[4 * i + 2], d = x4[4 * i + 3];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const char4 c0 = *reinterpret_cast<const char4*>(&v[r].x), c1 = *reinterpret_cast<const char4*>(&v[r].y);
                const char4 c2 = *reinterpret_cast<const char4*>(&v[r].z), c3 = *reinterpret_cast<const char4*>(&v[r].w);
                acc[r] += f[r] * (c0.x * a.x + c0.y * a.y + c0.z * a.z + c0.w * a.w + c1.x * b.x + c1.y * b.y + c1.z * b.z +
                                  c1.w * b.w + c2.x * c.x + c2.y * c.y + c2.z * c.z + c2.w * c.w + c3.x * d.x + c3.y * d.y +
                                  c3.z * d.z + c3.w * d.w);
            }
        }
    } else
#pragma unroll 2
    for (int i = lane; i < K / 8; i += 32) {
        uint2 v[R];
        float f[R];
#pragma unroll
        for (int r = 0; r < R; ++r) { v[r] = __ldg(w[r] + i); f[r] = __half2float(sc[r][i >> 2]); }
        const float4 a = x4[2 * i], b = x4[2 * i + 1];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const char4 c0 = *reinterpret_cast<const char4*>(&v[r].x), c1 = *reinterpret_cast<const char4*>(&v[r].y);
            acc[r] += f[r] * (c0.x * a.x + c0.y * a.y + c0.z * a.z + c0.w * a.w + c1.x * b.x + c1.y * b.y + c1.z * b.z +
                              c1.w * b.w);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float t = warp_sum(acc[r]);
        if (!lane && row0 + r < N) y[row0 + r] = t;
    }
}
template <int R>
__global__ void k_gemv_q8(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, const float* __restrict__ x,
                          float* __restrict__ y, int N, int K) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    gemv_q8_dot<R>(Wq, Ws, xs, y, N, K, row0);
}
template <int R>
__global__ void k_gemv_q8_qkv(const int8_t* __restrict__ Wq, const __half* __restrict__ Ws, const float* __restrict__ xq,
                              const float* __restrict__ xk, const float* __restrict__ xv, int b1, int b2,
                              float* __restrict__ y, int N, int K) {
    extern __shared__ float xs[];
    const int rb = blockIdx.x * (blockDim.x / 32) * R, re = min(rb + (int) (blockDim.x / 32) * R, N);
    if (rb < b1) for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = xq[i];
    if (rb < b2 && re > b1) for (int i = threadIdx.x; i < K; i += blockDim.x) xs[K + i] = xk[i];
    if (re > b2) for (int i = threadIdx.x; i < K; i += blockDim.x) xs[2 * K + i] = xv[i];
    __syncthreads();
    const int row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    gemv_q8_dot<R>(Wq, Ws, xs + (row0 < b1 ? 0 : row0 < b2 ? K : 2 * K), y, N, K, row0);
}
// Q8 rows -> fp32 / fp16 (prompt products through cuBLAS); n8 = elements / 8
__global__ void kb_q8_to_f32(const int8_t* __restrict__ q, const __half* __restrict__ sc, float* __restrict__ dst, size_t n8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint2 v = reinterpret_cast<const uint2*>(q)[i];
    const float f = __half2float(sc[i >> 2]);
    const char4 c0 = *reinterpret_cast<const char4*>(&v.x), c1 = *reinterpret_cast<const char4*>(&v.y);
    float4* d = reinterpret_cast<float4*>(dst + 8 * i);
    d[0] = make_float4(c0.x * f, c0.y * f, c0.z * f, c0.w * f);
    d[1] = make_float4(c1.x * f, c1.y * f, c1.z * f, c1.w * f);
}
__global__ void kb_q8_to_f16(const int8_t* __restrict__ q, const __half* __restrict__ sc, __half* __restrict__ dst, size_t n8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint2 v = reinterpret_cast<const uint2*>(q)[i];
    const float f = __half2float(sc[i >> 2]);
    const char4 c0 = *reinterpret_cast<const char4*>(&v.x), c1 = *reinterpret_cast<const char4*>(&v.y);
    __half2* d = reinterpret_cast<__half2*>(dst + 8 * i);
    d[0] = __floats2half2_rn(c0.x * f, c0.y * f); d[1] = __floats2half2_rn(c0.z * f, c0.w * f);
    d[2] = __floats2half2_rn(c1.x * f, c1.y * f); d[3] = __floats2half2_rn(c1.z * f, c1.w * f);
}

// y = rms(x) (* w if w): one block (optional duplicate write y2)
__global__ void k_rms(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y, int n,
                      float* __restrict__ y2 = nullptr) {
    x += (size_t) blockIdx.x * n;
    y += (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += x[i] * x[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / n + EPS);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = w ? w[i] * (x[i] * r) : x[i] * r;
        y[i] = v;
        if (y2) y2[(size_t) blockIdx.x * n + i] = v;
    }
}

// attention residual: stack [S][H] (contiguous), NQ queries [NQ][H] -> out [NQ][H] = sum_j softmax_j(q . n_j / sqrt H)
// n_j, n_j = rms(stack_j) (unweighted); q . n_j = rinv_j * (q . stack_j).  One block of 256 threads (9 columns each),
// S and NQ compile-time (registers only).  With `outn`, also outn[k] = rms(out[k]) * nw[k] (nw[k] null: unweighted);
// `out` may then be null.
constexpr int AR_T = 256, AR_C = H / AR_T;
template <int S, int NQ, bool GROUPS = false>
__global__ void k_attnres(const float* __restrict__ stack, size_t sstride, const float* __restrict__ queries,
                          float* __restrict__ out, const float* nw0, const float* nw1, const float* nw2,
                          float* __restrict__ outn) {
    const int group = GROUPS ? blockIdx.y : 0;
    stack += (size_t) blockIdx.x * H;   // a grid of T tokens: stack entry j of token t at stack + j * sstride + t * H
    queries += (size_t) group * NQ * H;
    if (out) out += (size_t) group * gridDim.x * NQ * H + (size_t) blockIdx.x * NQ * H;
    if (outn) outn += (size_t) group * gridDim.x * NQ * H + (size_t) blockIdx.x * NQ * H;
    constexpr int NV = S + NQ * S;
    __shared__ float red[AR_T / 32][NV + NQ];
    __shared__ float p[NQ][S], rinv[S], onorm[NQ];
    const int t = threadIdx.x, w = t / 32, l = t & 31;
    float v[S][AR_C];
    float acc[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int c = 0; c < AR_C; ++c) {
        const int i = c * AR_T + t;
        float q[NQ];
#pragma unroll
        for (int k = 0; k < NQ; ++k) q[k] = queries[(size_t) k * H + i];
#pragma unroll
        for (int j = 0; j < S; ++j) {
            v[j][c] = stack[j * sstride + i];
            acc[j] += v[j][c] * v[j][c];
#pragma unroll
            for (int k = 0; k < NQ; ++k) acc[S + k * S + j] += q[k] * v[j][c];
        }
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        const float r = warp_sum(acc[i]);
        if (!l) red[w][i] = r;
    }
    __syncthreads();
    if (t < NV) {
        float r = 0.0f;
#pragma unroll
        for (int k = 0; k < AR_T / 32; ++k) r += red[k][t];
        red[0][t] = r;
    }
    __syncthreads();
    if (t < S) rinv[t] = rsqrtf(red[0][t] / H + EPS);
    __syncthreads();
    if (t < NQ) {
        float lg[S], mx = -INFINITY, z = 0.0f;
#pragma unroll
        for (int j = 0; j < S; ++j) { lg[j] = red[0][S + t * S + j] * rinv[j] * rsqrtf((float) H); mx = fmaxf(mx, lg[j]); }
#pragma unroll
        for (int j = 0; j < S; ++j) { lg[j] = expf(lg[j] - mx); z += lg[j]; }
#pragma unroll
        for (int j = 0; j < S; ++j) p[t][j] = lg[j] / z * rinv[j];
    }
    __syncthreads();
    float o[NQ][AR_C], ss[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        ss[k] = 0.0f;
#pragma unroll
        for (int c = 0; c < AR_C; ++c) {
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < S; ++j) a += p[k][j] * v[j][c];
            o[k][c] = a;
            ss[k] += a * a;
            if (out) out[(size_t) k * H + c * AR_T + t] = a;
        }
    }
    if (!outn) return;
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const float r = warp_sum(ss[k]);
        if (!l) red[w][NV + k] = r;
    }
    __syncthreads();
    if (t < NQ) {
        float r = 0.0f;
#pragma unroll
        for (int k = 0; k < AR_T / 32; ++k) r += red[k][NV + t];
        onorm[t] = rsqrtf(r / H + EPS);
    }
    __syncthreads();
    const float* nw[3] = {nw0, nw1, nw2};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const float* wk = k < 3 ? nw[k] : nullptr;
#pragma unroll
        for (int c = 0; c < AR_C; ++c) {
            const int i = c * AR_T + t;
            outn[(size_t) k * H + i] = wk ? wk[i] * (o[k][c] * onorm[k]) : o[k][c] * onorm[k];
        }
    }
}

// rms of two vectors at once (blockIdx.x 0: x, 1: m), unweighted: gate j's [rms(x), rms(m)] into cat[j] [2H]
__global__ void k_rms2(GateArgs g, float* __restrict__ cat) {
    const int j = blockIdx.y;
    const float* a = blockIdx.x ? g.m[j] : g.x[j];
    float* b = cat + (size_t) (2 * j + blockIdx.x) * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += a[i] * a[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) b[i] = a[i] * r;
}

// small-N matrix-vector product: one block per row (BF16 W [N, K]), for N too small to fill the GPU warp-per-row
__device__ __forceinline__ float rowblock_dot(const uint16_t* __restrict__ W, const float* __restrict__ x, int K) {
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) blockIdx.x * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) {
        const uint4 v = __ldg(w + i);
        const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
        acc += bf16lo(v.x) * a.x + bf16hi(v.x) * a.y + bf16lo(v.y) * a.z + bf16hi(v.y) * a.w +
               bf16lo(v.z) * b.x + bf16hi(v.z) * b.y + bf16lo(v.w) * b.z + bf16hi(v.w) * b.w;
    }
    return block_sum(acc);
}
__global__ void k_gemv_bf16_rowblock(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y,
                                     int K) {
    const float acc = rowblock_dot(W, x, K);
    if (!threadIdx.x) y[blockIdx.x] = acc;
}
// gate j's down projection: gdown[j] [GATE_RANK] = down_j . cat[j]; grid (GATE_RANK, gates)
__global__ void k_gate_down(GateArgs g, const float* __restrict__ cat, float* __restrict__ gdown, int K) {
    const int j = blockIdx.y;
    const float acc = rowblock_dot(g.down[j], cat + (size_t) j * 2 * H, K);
    if (!threadIdx.x) gdown[(size_t) j * GATE_RANK + blockIdx.x] = acc;
}

// message gate tail + the following norm: y = (1 - tanh f) * x + tanh g * m; yn = rms(y) * w.  One block per gate.
__global__ void k_gate_mix_rms(GateArgs ga, const float* gfg) {
    const int j = blockIdx.x;
    const float *x = ga.x[j], *m = ga.m[j], *f = gfg + (size_t) j * 2 * H, *g = f + H, *w = ga.nw[j];
    float *y = ga.y[j], *yn = ga.yn[j];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float a = (1.0f - tanhf(f[i])) * x[i] + tanhf(g[i]) * m[i];
        y[i] = a;
        ss += a * a;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) yn[i] = w[i] * (y[i] * r);
}


__device__ __forceinline__ float log_scale_at(int pos) {
    return 1.0f + LOG_ALPHA * logf(fmaxf((float) (pos + 1) / LOG_FLOOR, 1.0f));
}

// head hd of v: v *= scale; L2 clip to thr; (log scale on full layers).  block = 128 threads, dim <= 128
__device__ __forceinline__ void head_clip1(float* v, const float* scale, int dim, float thr, int log_scaled, int pos,
                                           int hd) {
    float* x = v + (size_t) hd * dim;
    const int i = threadIdx.x;
    float a = i < dim ? x[i] * (scale ? scale[(size_t) hd * dim + i] : 1.0f) : 0.0f;
    const float norm = sqrtf(block_sum(a * a));
    a *= fminf(thr / (norm + 1e-6f), 1.0f);
    if (log_scaled) a *= log_scale_at(pos);
    if (i < dim) x[i] = a;
}

// Inkling2LoopShortConvolution: hist = HR rows, row p % HR holds position p's input.  HR > 3 + the longest verify block
// (8): positions written by a rejected draft never overwrite a row an accepted position still reads, so a rollback is
// only the position going back.
constexpr int HR = 16;
__device__ __forceinline__ float short_conv1(float xc, float* __restrict__ hist, const float* __restrict__ w, int C, int c,
                                             int p) {
    float acc = w[(size_t) c * KC + KC - 1] * xc;
    for (int j = 1; j < KC; ++j)
        if (p - j >= 0) acc += w[(size_t) c * KC + KC - 1 - j] * hist[(size_t) ((p - j) % HR) * C + c];
    hist[(size_t) (p % HR) * C + c] = xc;
    return __fmul_rn(acc + xc, rsqrtf((float) (KC + 1)));   // _rn: no FMA contraction with the caller's residual add
}
// attention tail: conv of the attention output, then either (block boundary) r = y also stored as the next block state,
// or r = h + y also stored over the layer's stack entry
__global__ void k_attn_tail(const float* __restrict__ x, float* __restrict__ hist, const float* __restrict__ w,
                            const float* __restrict__ h, float* __restrict__ r, float* __restrict__ r_copy, int boundary,
                            const int* d_pos) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= H) return;
    const float y = short_conv1(x[c], hist, w, H, c, *d_pos);
    const float v = boundary ? y : h[c] + y;
    r[c] = v;
    r_copy[c] = v;
}
// MoE tail: combine the TOPK expert outputs, conv, residual: out = r + conv(sum_k y_k w_k)
__global__ void k_moe_tail(const float* __restrict__ ey, const float* __restrict__ wts, float* __restrict__ hist,
                           const float* __restrict__ w, const float* __restrict__ r, float* __restrict__ out,
                           const int* d_pos, float* __restrict__ out2 = nullptr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= H) return;
    float a = 0.0f;
    for (int k = 0; k < TOPK; ++k) a += ey[(size_t) k * H + i] * wts[k];
    const float v = r[i] + short_conv1(a, hist, w, H, i, *d_pos);
    out[i] = v;
    if (out2) out2[i] = v;
}

// Inkling2LoopDynamicShortConvolution: taps static_w[lag][c] + dw[(c / 128) * 4 + lag]
__device__ __forceinline__ float dyn_conv1(float xc, const float* __restrict__ dw, float* __restrict__ hist,
                                           const float* __restrict__ static_w, int C, int c, int p) {
    const int head = c / (C / NKV);
    float acc = 0.0f;
    for (int lag = 0; lag < KC; ++lag) {
        const float tap = static_w[(size_t) lag * C + c] + dw[head * KC + lag];
        if (lag == 0) acc += tap * xc;
        else if (p - lag >= 0) acc += tap * hist[(size_t) ((p - lag) % HR) * C + c];
    }
    hist[(size_t) (p % HR) * C + c] = xc;
    return __fmul_rn(acc + xc, rsqrtf((float) (2 * KC + 1)));
}

// KV cache cells [cap][KVD], format c_kvm (--kv): 0 fp32; 1 fp16 (round to nearest); 2 int8
// (kv_q8.hpp): codes + one fp16 scale per 64 values [cap][KVD / 64] (ksc / vsc); scale = fp16(max|x| / 127),
// code = clamp(rint(x / scale), -127, 127).  K is L2-clipped and V RMS-normalized per head before the store.
constexpr int KVG = 64;
constexpr int V4G = 32;   // --kv k8v4: V values per fp16 scale
__constant__ int c_kvm;   // 3 = int8 with Walsh-Hadamard rotation: K, V, q rotated per head,
                          // the attention output rotated back (H orthonormal and symmetric: scores unchanged);
                          // 4 = k8v4: K as in 2, V rotated as in 3 and stored as 4-bit codes [cap][KVD / 2] (low nibble
                          // first) with one fp16 scale per 32 values [cap][KVD / 32]; q is not rotated (K is not)
                          // 5 = k8v8: K as in 2, V rotated as in 3 and stored int8 as in 2; q not rotated
__host__ __device__ constexpr bool kv_rot_v(int kvm) { return kvm >= 3; }   // the output is rotated back
// orthonormal Walsh-Hadamard transform of one 128-vector held one value per thread by a 128-thread block
__device__ __forceinline__ float wht128(float x) {
    __shared__ float r[128];
    const int t = threadIdx.x;
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, x, st);
        x = (t & st) ? o - x : x + o;
    }
    __syncthreads();   // r reused across calls
    r[t] = x;
    __syncthreads();
    x = (t & 32) ? r[t ^ 32] - r[t] : r[t] + r[t ^ 32];
    __syncthreads();
    r[t] = x;
    __syncthreads();
    x = (t & 64) ? r[t ^ 64] - r[t] : r[t] + r[t ^ 64];
    return x * 0.08838834764831845f;   // 1 / sqrt(128)
}
// VV: the V cache (k8v4 differs between K and V)
template <bool VV>
__device__ __forceinline__ float4 kv_ld4(const void* B, const __half* sc, size_t row, int e) {
    if (VV && c_kvm == 4) {   // 4 nibbles (e % 4 == 0): 2 bytes, low nibble first
        const uint32_t u = *reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(B) + row * (KVD / 2) + e / 2);
        const float f = __half2float(sc[row * (KVD / V4G) + e / V4G]);
        return make_float4((float) ((int) (u & 15u) - 8) * f, (float) ((int) ((u >> 4) & 15u) - 8) * f,
                           (float) ((int) ((u >> 8) & 15u) - 8) * f, (float) ((int) (u >> 12) - 8) * f);
    }
    if (c_kvm == 0) return *reinterpret_cast<const float4*>(static_cast<const float*>(B) + row * KVD + e);
    if (c_kvm == 1) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __half*>(B) + row * KVD + e);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    const char4 c = *reinterpret_cast<const char4*>(static_cast<const int8_t*>(B) + row * KVD + e);
    const float f = __half2float(sc[row * (KVD / KVG) + e / KVG]);
    return make_float4(c.x * f, c.y * f, c.z * f, c.w * f);
}
template <bool VV>
__device__ __forceinline__ float kv_ld1(const void* B, const __half* sc, size_t row, int e) {
    if (VV && c_kvm == 4) {
        const uint32_t b = static_cast<const uint8_t*>(B)[row * (KVD / 2) + e / 2];
        return (float) ((int) ((e & 1) ? b >> 4 : b & 15u) - 8) * __half2float(sc[row * (KVD / V4G) + e / V4G]);
    }
    if (c_kvm == 0) return static_cast<const float*>(B)[row * KVD + e];
    if (c_kvm == 1) return __half2float(static_cast<const __half*>(B)[row * KVD + e]);
    return static_cast<const int8_t*>(B)[row * KVD + e] * __half2float(sc[row * (KVD / KVG) + e / KVG]);
}
// one cell value, called by every thread of a 128-thread block, thread i holding element e = g * HD + i (warps 0-1:
// first group of 64, warps 2-3: second)
template <bool VV>
__device__ __forceinline__ void kv_st(void* B, __half* sc, size_t row, int e, float x) {
    if (c_kvm == 0) { static_cast<float*>(B)[row * KVD + e] = x; return; }
    if (c_kvm == 1) { static_cast<__half*>(B)[row * KVD + e] = __float2half_rn(x); return; }
    if (c_kvm == 3 || (VV && c_kvm >= 4)) x = wht128(x);
    if (VV && c_kvm == 4) {   // a warp holds one group of 32: scale = fp16(max|x| / 7), code = clamp(rint(x / s), -7, 7) + 8
        const float m = warp_max(fabsf(x));
        const __half sh = __float2half_rn(m / 7.0f);
        const float f = __half2float(sh);
        const int q = f > 0.0f ? max(-7, min(7, __float2int_rn(x / f))) : 0;
        const int qn = __shfl_down_sync(0xffffffffu, q, 1);
        if (!(threadIdx.x & 1)) static_cast<uint8_t*>(B)[row * (KVD / 2) + e / 2] = (uint8_t) ((q + 8) | ((qn + 8) << 4));
        if (!(threadIdx.x & (V4G - 1))) sc[row * (KVD / V4G) + e / V4G] = sh;
        return;
    }
    __shared__ float gm[4];
    const float m = warp_max(fabsf(x));
    __syncthreads();   // gm is reused by the next call
    if (!(threadIdx.x & 31)) gm[threadIdx.x >> 5] = m;
    __syncthreads();
    const int w = threadIdx.x >> 5;
    const __half sh = __float2half_rn(fmaxf(gm[w & ~1], gm[w | 1]) / 127.0f);
    const float f = __half2float(sh);
    const int q = f > 0.0f ? max(-127, min(127, __float2int_rn(x / f))) : 0;
    static_cast<int8_t*>(B)[row * KVD + e] = (int8_t) q;
    if (!(threadIdx.x & (KVG - 1))) sc[row * (KVD / KVG) + e / KVG] = sh;
}

// keys: L2 clip per KV head; values: unweighted RMS per head; stored at position pos (ring: pos % cap)
// k / v convolutions (static or dynamic taps) fused with the store; grid NKV, block HD
template <bool DYN>
__device__ __forceinline__ void conv_kv_store1(const float* k, const float* v, float* khist, float* vhist, const float* kw,
                                               const float* vw, void* K, void* V, __half* ksc, __half* vsc, int cap,
                                               const int* d_pos, int g) {
    const int i = threadIdx.x, c = g * HD + i, p = *d_pos;
    const float kv = DYN ? dyn_conv1(k[c], k + KVD, khist, kw, KVD, c, p) : short_conv1(k[c], khist, kw, KVD, c, p);
    const float vv = DYN ? dyn_conv1(v[c], v + KVD, vhist, vw, KVD, c, p) : short_conv1(v[c], vhist, vw, KVD, c, p);
    const float kn = sqrtf(block_sum(kv * kv));
    const float vr = rsqrtf(block_sum(vv * vv) / HD + EPS);
    const size_t row = (size_t) ((*d_pos) % cap);
    kv_st<false>(K, ksc, row, c, kv * fminf(QK_CLIP / (kn + 1e-6f), 1.0f));
    kv_st<true>(V, vsc, row, c, vv * vr);
}

// Attention prep, one launch (block = 128): blocks [0, NQ) clip q head b; [NQ, 2 NQ) clip rs head h then
// rel[h][d] = sum_r rs[h][r] proj[r][d]; [2 NQ, 2 NQ + NKV) conv + clip/rms + store of k / v group g.  Same arithmetic as
// the former four kernels (k_head_clip x2, k_rel_logits, k_conv_kv_store).
template <bool DYN>
__global__ void k_attn_prep(float* q, const float* q_scale, float* rs, const float* rel_scale, const float* rel_proj,
                            float* rel, int log_scaled, const float* k, const float* v, float* khist, float* vhist,
                            const float* kw, const float* vw, void* K, void* V, __half* ksc, __half* vsc, int cap,
                            const int* d_pos) {
    const int b = blockIdx.x;
    if (b < NQ) {
        head_clip1(q, q_scale, HD, QK_CLIP, log_scaled, *d_pos, b);
        if (c_kvm == 3) q[b * HD + threadIdx.x] = wht128(q[b * HD + threadIdx.x]);
    } else if (b < 2 * NQ) {
        const int h = b - NQ;
        head_clip1(rs, rel_scale, DREL, REL_CLIP, log_scaled, *d_pos, h);
        __syncthreads();   // the clipped rs of head h, written by this block
        for (int d = threadIdx.x; d < EXTENT; d += blockDim.x) {
            float a = 0.0f;
#pragma unroll
            for (int r = 0; r < DREL; ++r) a += rs[h * DREL + r] * rel_proj[r * EXTENT + d];
            rel[h * EXTENT + d] = a;
        }
    } else {
        conv_kv_store1<DYN>(k, v, khist, vhist, kw, vw, K, V, ksc, vsc, cap, d_pos, b - 2 * NQ);
    }
}

__device__ __forceinline__ void block_max3(float v[3]) {
    __shared__ float red[4][3];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 3; ++i) v[i] = warp_max(v[i]);
    if (!l) { red[w][0] = v[0]; red[w][1] = v[1]; red[w][2] = v[2]; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        float t = red[l & 3][i];
        t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, 2));
        v[i] = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, 1));
    }
}
__device__ __forceinline__ void block_sum3(float v[3]) {
    __shared__ float red[4][3];
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 3; ++i) v[i] = warp_sum(v[i]);
    __syncthreads();
    if (!l) { red[w][0] = v[0]; red[w][1] = v[1]; red[w][2] = v[2]; }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        float t = red[l & 3][i];
        t += __shfl_xor_sync(0xffffffffu, t, 2);
        v[i] = t + __shfl_xor_sync(0xffffffffu, t, 1);
    }
}

// partial attention over the NREP q heads of one KV head: the K / V rows are loaded once per block
template <int CH, bool BATCH = false>
__global__ void k_attn_partial_gqa(const float* __restrict__ q, const void* __restrict__ K, const void* __restrict__ V,
                                   const __half* __restrict__ ksc, const __half* __restrict__ vsc, const float* __restrict__ rel,
                                   int cap, int window, const int* d_pos, float* __restrict__ pm, float* __restrict__ pl,
                                   float* __restrict__ po, int q_stride = 0) {
    __shared__ __align__(16) float qs[NREP][HD];
    __shared__ float lg[NREP][CH];
    __shared__ float4 red[NREP][4][HD / 4];
    const int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid / 32;
    const int h0 = g * NREP;
    const int t = BATCH ? blockIdx.z : 0;
    const int pos = *d_pos + t;
    const int span = window > 0 ? min(pos + 1, window) : pos + 1;
    const int d0 = c * CH, n = min(CH, span - d0);
    const size_t nch = gridDim.y;
    if constexpr (BATCH) {
        q += (size_t) t * q_stride;
        rel += (size_t) t * NQ * EXTENT;
        pm += (size_t) t * NQ * nch;
        pl += (size_t) t * NQ * nch;
        po += (size_t) t * NQ * nch * HD;
    }
    if (n <= 0) {
        if (!tid)
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                const size_t part = (size_t) (h0 + ri) * nch + c;
                pm[part] = -INFINITY;
                pl[part] = 0.0f;
            }
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) po[((size_t) (h0 + ri) * nch + c) * HD + tid] = 0.0f;
        return;
    }
#pragma unroll
    for (int ri = 0; ri < NREP; ++ri) qs[ri][tid] = q[(h0 + ri) * HD + tid];
    __syncthreads();
    const float scale = rsqrtf((float) HD);
    // ring slot of distance d0 + k: r0 - k, wrapped once (k < CH <= cap)
    const int r0 = (pos - d0) % cap;
    // q.k: 8 lanes per position (4 positions per warp, 16 per block step), each lane 4 float4 of the row
    {
        const int sub = lane & 7;
        for (int k0 = wp * 4; k0 < n; k0 += 16) {
            const int k = k0 + (lane >> 3);
            float a[NREP] = {};
            if (k < n) {
                const int row = r0 - k < 0 ? r0 - k + cap : r0 - k;
                float4 kv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) kv[u] = kv_ld4<false>(K, ksc, (size_t) row, g * HD + 4 * (sub + 8 * u));
#pragma unroll
                for (int ri = 0; ri < NREP; ++ri) {
                    const float4* q4 = reinterpret_cast<const float4*>(qs[ri]);
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const float4 qv = q4[sub + 8 * u];
                        a[ri] += qv.x * kv[u].x + qv.y * kv[u].y + qv.z * kv[u].z + qv.w * kv[u].w;
                    }
                }
            }
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 4);
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 2);
                a[ri] += __shfl_xor_sync(0xffffffffu, a[ri], 1);
            }
            const int dist = d0 + k;
            if (!sub && k < n) {
#pragma unroll
                for (int ri = 0; ri < NREP; ++ri)
                    lg[ri][k] = a[ri] * scale + (dist < EXTENT ? rel[(h0 + ri) * EXTENT + dist] : 0.0f);
            }
        }
    }
    __syncthreads();
    float mx[NREP] = {-INFINITY, -INFINITY, -INFINITY}, s[NREP] = {};
    for (int k = tid; k < n; k += blockDim.x)
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) mx[ri] = fmaxf(mx[ri], lg[ri][k]);
    block_max3(mx);
    for (int k = tid; k < n; k += blockDim.x)
#pragma unroll
        for (int ri = 0; ri < NREP; ++ri) {
            const float e = expf(lg[ri][k] - mx[ri]);
            lg[ri][k] = e;
            s[ri] += e;
        }
    block_sum3(s);
    __syncthreads();
    // p.V: warp wp takes positions wp, wp + 4, ...; lane holds dims 4 lane .. 4 lane + 3; the 4 partial rows summed through smem
    float4 o4[NREP];
#pragma unroll
    for (int ri = 0; ri < NREP; ++ri) o4[ri] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const int ve = g * HD + 4 * lane;
    // k8v4's V loads in a loop of their own: the format test inside the loop is slower
    if (c_kvm == 4) {
#pragma unroll 4
        for (int k = wp; k < n; k += 4) {
            const int row = r0 - k < 0 ? r0 - k + cap : r0 - k;
            const float4 v = kv_ld4<true>(V, vsc, (size_t) row, ve);
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                const float pk = lg[ri][k];
                o4[ri].x += pk * v.x; o4[ri].y += pk * v.y; o4[ri].z += pk * v.z; o4[ri].w += pk * v.w;
            }
        }
    } else {
#pragma unroll 4
        for (int k = wp; k < n; k += 4) {
            const int row = r0 - k < 0 ? r0 - k + cap : r0 - k;
            const float4 v = kv_ld4<false>(V, vsc, (size_t) row, ve);
#pragma unroll
            for (int ri = 0; ri < NREP; ++ri) {
                const float pk = lg[ri][k];
                o4[ri].x += pk * v.x; o4[ri].y += pk * v.y; o4[ri].z += pk * v.z; o4[ri].w += pk * v.w;
            }
        }
    }
#pragma unroll
    for (int ri = 0; ri < NREP; ++ri) red[ri][wp][lane] = o4[ri];
    __syncthreads();
    const float* rf = reinterpret_cast<const float*>(red);
#pragma unroll
    for (int ri = 0; ri < NREP; ++ri) {
        const size_t part = (size_t) (h0 + ri) * nch + c;
        const int base = ri * 4 * HD;
        const float o = rf[base + tid] + rf[base + HD + tid] + rf[base + 2 * HD + tid] + rf[base + 3 * HD + tid];
        if (!tid) { pm[part] = mx[ri]; pl[part] = s[ri]; }
        po[part * HD + tid] = o;
    }
}

// merge the chunks of each head with its sink logit (zero value); out[h][HD]
template <bool BATCH = false>
__global__ void k_attn_merge(const float* pm, const float* pl, const float* po, int nchunk, const float* sink,
                             const float* gate, float* out, int stride = 0) {
    const int h = blockIdx.x, tid = threadIdx.x;
    if constexpr (BATCH) {
        const int t = blockIdx.y;
        const size_t part = (size_t) t * NQ * nchunk;
        pm += part;
        pl += part;
        po += part * HD;
        sink += (size_t) t * stride;
        gate += (size_t) t * stride;
        out += (size_t) t * QD;
    }
    float M = sink[h];
    for (int c = 0; c < nchunk; ++c) M = fmaxf(M, pm[h * nchunk + c]);
    float L = expf(sink[h] - M), o = 0.0f;
    for (int c = 0; c < nchunk; ++c) {
        const float m = pm[h * nchunk + c];
        if (m == -INFINITY) continue;
        const float f = expf(m - M);
        L += f * pl[h * nchunk + c];
        o += f * po[((size_t) h * nchunk + c) * HD + tid];
    }
    float a = o / L;   // then the output gate: a * sigmoid(g)
    if (kv_rot_v(c_kvm)) a = wht128(a);   // rotated V: the output comes back with the same transform
    out[h * HD + tid] = a * (1.0f / (1.0f + expf(-gate[h * HD + tid])));
}


// rotate head blockIdx.x of row blockIdx.y in place (--kv i8r): prefill q before attention, output after; block 128
__global__ void kb_wht(float* x, int stride) {
    float* v = x + (size_t) blockIdx.y * stride + blockIdx.x * HD;
    v[threadIdx.x] = wht128(v[threadIdx.x]);
}

// router: sigmoid scores, top-8 on score + bias, weights score / sum * 8.  one block of NE threads
__global__ void k_router(const float* logits, const float* bias, int* ids, float* wts) {
    logits += (size_t) blockIdx.x * NE;
    ids += blockIdx.x * TOPK;
    wts += blockIdx.x * TOPK;
    __shared__ float sel[NE], sc[NE];
    __shared__ int pick[TOPK];
    const int e = threadIdx.x;
    sc[e] = 1.0f / (1.0f + expf(-logits[e]));
    sel[e] = sc[e] + bias[e];
    if (e < TOPK) pick[e] = e;   // only NaN scores leave a rank unfilled: keep the ids in range then
    __syncthreads();
    // rank of e = number of experts ahead of it (higher score, ties: lower index); ranks 0..TOPK-1 are the picks in
    // the order successive argmaxes (ties to the lowest index) would give them
    const float me = sel[e];
    int rank = 0;
    for (int i = 0; i < NE; ++i) {
        const float o = sel[i];
        rank += (o > me) || (o == me && i < e);
    }
    if (rank < TOPK) pick[rank] = e;
    __syncthreads();
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < TOPK; ++k) sum += sc[pick[k]];
        for (int k = 0; k < TOPK; ++k) { ids[k] = pick[k]; wts[k] = sc[pick[k]] / (sum + 1e-20f) * ROUTE_SCALE; }
    }
}



__global__ void k_softcap(float* x, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

// ---------------------------------------------------------------------------------------------------------------------
// Prefill kernels: T tokens at once (positions pos0 .. pos0 + T - 1), activations row-major [T][dim] with a row stride.
// Same fp32 arithmetic as the one-token kernels; only the summation order of the matrix products differs (cuBLAS SGEMM,
// full FP32, no TF32).

__global__ void kb_bf16_to_f32(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n8) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src) + i);
    float4* d = reinterpret_cast<float4*>(dst) + 2 * i;
    d[0] = make_float4(bf16lo(v.x), bf16hi(v.x), bf16lo(v.y), bf16hi(v.y));
    d[1] = make_float4(bf16lo(v.z), bf16hi(v.z), bf16lo(v.w), bf16hi(v.w));
}

// [rms(x_t), rms(m_t)] -> cat[t][2H]; grid (2, T)
__global__ void kb_rms2(const float* __restrict__ x, int sx, const float* __restrict__ m, int sm, float* __restrict__ cat) {
    const int t = blockIdx.y;
    const float* a = blockIdx.x ? m + (size_t) t * sm : x + (size_t) t * sx;
    float* b = cat + (size_t) t * 2 * H + (size_t) blockIdx.x * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) ss += a[i] * a[i];
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) b[i] = a[i] * r;
}

// yn_t = rms((1 - tanh f) * x + tanh g * m) * w; fg [T][2H]; grid T
__global__ void kb_gate_mix_rms(const float* x, int sx, const float* m, int sm, const float* fg, const float* w,
                                float* yn) {
    const int t = blockIdx.x;
    x += (size_t) t * sx;
    m += (size_t) t * sm;
    const float* f = fg + (size_t) t * 2 * H;
    const float* g = f + H;
    yn += (size_t) t * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float a = (1.0f - tanhf(f[i])) * x[i] + tanhf(g[i]) * m[i];
        ss += a * a;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float a = (1.0f - tanhf(f[i])) * x[i] + tanhf(g[i]) * m[i];
        yn[i] = w[i] * (a * r);
    }
}

// per head and token: v *= scale; L2 clip; (log scale).  grid (heads, T), block 128
// Graph-captured verify / draft blocks: the launches carry pos0 = -1 and the kernels read the block's first position
// from d_vpos (set before each replay); the chunked prefill passes it by value as before.
__device__ int d_vpos;
#define VPOS(p) ((p) < 0 ? d_vpos : (p))
__global__ void kb_head_clip(float* v, int sv, const float* scale, int dim, float thr, int log_scaled, int pos0) {
    pos0 = VPOS(pos0);
    float* x = v + (size_t) blockIdx.y * sv + (size_t) blockIdx.x * dim;
    const int i = threadIdx.x;
    float a = i < dim ? x[i] * (scale ? scale[(size_t) blockIdx.x * dim + i] : 1.0f) : 0.0f;
    const float norm = sqrtf(block_sum(a * a));
    a *= fminf(thr / (norm + 1e-6f), 1.0f);
    if (log_scaled) a *= log_scale_at(pos0 + blockIdx.y);
    if (i < dim) x[i] = a;
}

// causal depthwise conv over the chunk; inputs before the chunk come from hist (row p % HR).  grid (C / 256, T).
// dw (dynamic taps, full layers): per token at dw + t * sx, [NKV][KC]; static_w then [KC][C]; else w [C][KC]
__global__ void kb_conv(const float* __restrict__ x, int sx, const float* __restrict__ hist, const float* __restrict__ w,
                        const float* __restrict__ dw, float* __restrict__ y, int sy, int C, int pos0) {
    pos0 = VPOS(pos0);
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y, p = pos0 + t;
    if (c >= C) return;
    const float xc = x[(size_t) t * sx + c];
    float acc;
    if (dw) {
        const float* d = dw + (size_t) t * sx + (c / (C / NKV)) * KC;
        acc = (w[c] + d[0]) * xc;
        for (int lag = 1; lag < KC; ++lag) {
            if (p - lag < 0) break;
            const float v = t - lag >= 0 ? x[(size_t) (t - lag) * sx + c] : hist[(size_t) ((p - lag) % HR) * C + c];
            acc += (w[(size_t) lag * C + c] + d[lag]) * v;
        }
        y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (2 * KC + 1));
    } else {
        acc = w[(size_t) c * KC + KC - 1] * xc;
        for (int j = 1; j < KC; ++j) {
            if (p - j < 0) break;
            const float v = t - j >= 0 ? x[(size_t) (t - j) * sx + c] : hist[(size_t) ((p - j) % HR) * C + c];
            acc += w[(size_t) c * KC + KC - 1 - j] * v;
        }
        y[(size_t) t * sy + c] = (acc + xc) * rsqrtf((float) (KC + 1));
    }
}
// after kb_conv: the chunk's last (up to HR) inputs into hist.  grid (C / 256, min(HR, T))
__global__ void kb_hist_store(const float* __restrict__ x, int sx, float* __restrict__ hist, int C, int T, int pos0) {
    pos0 = VPOS(pos0);
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = T - 1 - blockIdx.y;
    if (c < C) hist[(size_t) ((pos0 + t) % HR) * C + c] = x[(size_t) t * sx + c];
}

// grid (NKV, T), block HD
__global__ void kb_kv_store(const float* kc, const float* vc, void* K, void* V, __half* ksc, __half* vsc, int cap,
                            int pos0) {
    pos0 = VPOS(pos0);
    const int g = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const float kv = kc[(size_t) t * KVD + g * HD + i], vv = vc[(size_t) t * KVD + g * HD + i];
    const float kn = sqrtf(block_sum(kv * kv));
    const float vr = rsqrtf(block_sum(vv * vv) / HD + EPS);
    const size_t row = (size_t) ((pos0 + t) % cap);
    kv_st<false>(K, ksc, row, g * HD + i, kv * fminf(QK_CLIP / (kn + 1e-6f), 1.0f));
    kv_st<true>(V, vsc, row, g * HD + i, vv * vr);
}

// rel[t][h][d] = sum_r rs_t[h][r] proj[r][d]; grid (NQ, T)
__global__ void kb_rel_logits(const float* rs, int sr, const float* proj, float* rel) {
    const int h = blockIdx.x, t = blockIdx.y;
    const float* r0 = rs + (size_t) t * sr + h * DREL;
    float* o = rel + ((size_t) t * NQ + h) * EXTENT;
    for (int d = threadIdx.x; d < EXTENT; d += blockDim.x) {
        float a = 0.0f;
#pragma unroll
        for (int r = 0; r < DREL; ++r) a += r0[r] * proj[r * EXTENT + d];
        o[d] = a;
    }
}

// Tiled causal attention, fp32: block = (64 queries, one q head), 256 threads; key tiles of 64 from the cache (ring
// index j % cap).  Online softmax started from the sink (m = sink, l = 1, o = 0: its value is zero).
// Thread (ty = tid / 16, tx = tid % 16): queries ty*4 .. +3; scores for keys tx + 16 m; outputs dims tx + 16 m.
constexpr int FQ = 64, FK = 64, FQ_LD = HD + 4, FK_LD = HD + 1, FP_LD = FK + 1;
constexpr size_t FA_SMEM = (size_t) (FQ * FQ_LD + FK * FK_LD + FQ * FP_LD) * 4;
__global__ void __launch_bounds__(256) kb_attn(const float* __restrict__ P, int sp, const void* __restrict__ K,
                                               const void* __restrict__ V, const __half* __restrict__ ksc,
                                               const __half* __restrict__ vsc, const float* __restrict__ rel, int cap,
                                               int window, int pos0, int T, float* __restrict__ out) {
    pos0 = VPOS(pos0);
    extern __shared__ float fsm[];
    float* Qs = fsm;                    // [FQ][FQ_LD]
    float* KVs = Qs + FQ * FQ_LD;       // keys [FK][FK_LD], then values [FK][HD]
    float* Ps = KVs + FK * FK_LD;       // [FQ][FP_LD]
    const int h = blockIdx.y, g = h / NREP, t0 = blockIdx.x * FQ, tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    const int nq = min(FQ, T - t0);
    for (int i = tid; i < FQ * HD; i += 256) {
        const int r = i / HD, d = i % HD;
        Qs[r * FQ_LD + d] = r < nq ? P[(size_t) (t0 + r) * sp + h * HD + d] : 0.0f;
    }
    float m[4], l[4], o[4][8];
    const float scale = rsqrtf((float) HD);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = ty * 4 + i;
        m[i] = r < nq ? P[(size_t) (t0 + r) * sp + OFF_SINK + h] : 0.0f;
        l[i] = 1.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) o[i][j] = 0.0f;
    }
    const int pa = pos0 + t0, pb = pos0 + t0 + nq - 1;   // first / last query position
    const int lo = window > 0 ? max(0, pa - window + 1) : 0;
    for (int k0 = lo; k0 <= pb; k0 += FK) {
        __syncthreads();
        for (int i = tid; i < FK * HD; i += 256) {
            const int r = i / HD, d = i % HD, j = k0 + r;
            KVs[r * FK_LD + d] = j <= pb ? kv_ld1<false>(K, ksc, (size_t) (j % cap), g * HD + d) : 0.0f;
        }
        __syncthreads();
        float s[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int c = 0; c < 4; ++c) s[i][c] = 0.0f;
#pragma unroll 4
        for (int d = 0; d < HD; ++d) {
            float q[4], k[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = Qs[(ty * 4 + i) * FQ_LD + d];
#pragma unroll
            for (int c = 0; c < 4; ++c) k[c] = KVs[(tx + 16 * c) * FK_LD + d];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c) s[i][c] += q[i] * k[c];
        }
        // bias, mask, online softmax (a query row lives in the 16 threads of a half warp)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty * 4 + i, p = pos0 + t0 + r;
            float mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int j = k0 + tx + 16 * c, dist = p - j;
                const bool ok = r < nq && j <= p && (window == 0 || dist < window);
                s[i][c] = ok ? s[i][c] * scale + (dist < EXTENT ? rel[((size_t) (t0 + r) * NQ + h) * EXTENT + dist] : 0.0f)
                             : -INFINITY;
                mx = fmaxf(mx, s[i][c]);
            }
            for (int w = 8; w; w >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, w));
            const float mn = fmaxf(m[i], mx), f = expf(m[i] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float e = expf(s[i][c] - mn);
                Ps[r * FP_LD + tx + 16 * c] = e;
                sum += e;
            }
            for (int w = 8; w; w >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, w);
            l[i] = l[i] * f + sum;
            m[i] = mn;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[i][j] *= f;
        }
        __syncthreads();
        for (int i = tid; i < FK * HD; i += 256) {
            const int r = i / HD, d = i % HD, j = k0 + r;
            KVs[r * HD + d] = j <= pb ? kv_ld1<true>(V, vsc, (size_t) (j % cap), g * HD + d) : 0.0f;
        }
        __syncthreads();
        const int kn = min(FK, pb - k0 + 1);
        for (int k = 0; k < kn; ++k) {
            float pv[4], v[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) pv[i] = Ps[(ty * 4 + i) * FP_LD + k];
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = KVs[k * HD + tx + 16 * j];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) o[i][j] += pv[i] * v[j];
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = ty * 4 + i;
        if (r >= nq) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[(size_t) (t0 + r) * QD + h * HD + tx + 16 * j] = o[i][j] / l[i];
    }
}

// att[t][i] *= sigmoid(gate_t[i]); grid (QD / 256, T)
__global__ void kb_mul_sigmoid(float* att, const float* gate, int sg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    att[(size_t) t * QD + i] *= 1.0f / (1.0f + expf(-gate[(size_t) t * sg + i]));
}

// MoE plan (one block, thread = expert): rows of the grouped products sorted by expert then (token, k);
// rows[r] = token, slot[t * TOPK + k] = r; tiles of FM rows within one expert.
constexpr int FM = 64, FN = 64, FKK = 32;
// (one block of 1024 threads; the order of the rows within an expert is not deterministic and does not matter: each
// output row depends only on its own input row)
__global__ void kb_moe_plan(const int* __restrict__ ids, int T, int* rows, int* slot, int* tile_e, int* tile_r0,
                            int* ntiles, int* eoff, int* ecnt, unsigned long long* route_counts, int layer,
                            unsigned long long* verify_core = nullptr) {
    __shared__ int cnt[NE], off[NE], cur[NE];
    const int n = T * TOPK;
    for (int e = threadIdx.x; e < NE; e += blockDim.x) { cnt[e] = 0; cur[e] = 0; }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int e = ids[i];
        atomicAdd(&cnt[e], 1);
        if (route_counts) atomicAdd(route_counts + (size_t) layer * NE + e, 1ull);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int o = 0, nt = 0;
        for (int j = 0; j < NE; ++j) {
            off[j] = o;
            for (int r = 0; r < cnt[j]; r += FM) { tile_e[nt] = j; tile_r0[nt] = o + r; ++nt; }
            o += cnt[j];
        }
        *ntiles = nt;
        if (verify_core) {
            verify_core[0] += n;
            verify_core[1] += nt;
            verify_core[2] += n;
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < NE; e += blockDim.x) { eoff[e] = off[e]; ecnt[e] = cnt[e]; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int e = ids[i], r = off[e] + atomicAdd(&cur[e], 1);
        rows[r] = i / TOPK;
        slot[i] = r;
    }
}

// Grouped expert product with the weights decoded on the fly (exact: e2m1 * e4m3 and e4m3 * 2^k are exact in fp32):
// C[r][n] = (factor_e) * sum_k A[arow(r)][k] W_e[n][k] for the rows r of a tile (expert e).  grid (max tiles, N / FN),
// 256 threads, 4x4 outputs per thread.  arow = rows[r] (gather) or r.
template <bool NV>
__global__ void __launch_bounds__(256) kb_moe_gemm(const float* __restrict__ A, int lda, const int* __restrict__ rows,
                                                   const uint8_t* const* __restrict__ tab,
                                                   const float* __restrict__ factors, const int* __restrict__ tile_e,
                                                   const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
                                                   const int* __restrict__ eoff, const int* __restrict__ ecnt,
                                                   float* __restrict__ C, int N, int K) {
    __shared__ __align__(16) float As[FKK][FM + 4], Ws[FKK][FN + 4];
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * FN;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    // A loads: 2 float4 per thread (row idx / 8, float4 idx % 8)
    const float* asrc[2];
    int arow_l[2], akq[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + 256 * u, row = idx / 8, r = r0 + row;
        arow_l[u] = row;
        akq[u] = idx % 8;
        asrc[u] = r < rend ? A + (size_t) (rows ? rows[r] : r) * lda + akq[u] * 4 : nullptr;
    }
    const int wn = tid / 4, wq = tid % 4;   // W loads: row n0 + wn, 8 columns from wq * 8
    const size_t wrow = (size_t) n0 + wn;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += FKK) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float4 v = asrc[u] ? *reinterpret_cast<const float4*>(asrc[u] + k0) : make_float4(0, 0, 0, 0);
            const int kk = akq[u] * 4, row = arow_l[u];
            As[kk][row] = v.x; As[kk + 1][row] = v.y; As[kk + 2][row] = v.z; As[kk + 3][row] = v.w;
        }
        const int kc = k0 + wq * 8;
        if (NV) {
            const uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(W + wrow * (K / 2) + kc / 2));
            const float sc = e4m3_decode(__ldg(S + wrow * (K / 16) + kc / 16)) * 16384.0f;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float2 p = e2m1x2((v >> (8 * b)) & 0xff);
                Ws[wq * 8 + 2 * b][wn] = p.x * sc;
                Ws[wq * 8 + 2 * b + 1][wn] = p.y * sc;
            }
        } else {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(W + wrow * K + kc));
            const float sc = exp2f((float) __ldg(S + wrow * (K / 32) + k0 / 32) - 119.0f);
            const uint32_t wd[2] = {v.x, v.y};
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float2 p01 = e4m3x2((wd[b] & 0xffu) | ((wd[b] & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((wd[b] >> 16) & 0xffu) | ((wd[b] & 0xff000000u) >> 8));
                Ws[wq * 8 + 4 * b][wn] = p01.x * sc;
                Ws[wq * 8 + 4 * b + 1][wn] = p01.y * sc;
                Ws[wq * 8 + 4 * b + 2][wn] = p23.x * sc;
                Ws[wq * 8 + 4 * b + 3][wn] = p23.y * sc;
            }
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < FKK; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    const float f = NV ? factors[e] : 1.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r < rend)
            *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + tx * 4) =
                make_float4(acc[i][0] * f, acc[i][1] * f, acc[i][2] * f, acc[i][3] * f);
    }
}

// --- small T (speculative verification, T <= SMALL_T tokens): weights read once for all T vectors.  Per (row, token)
// the same operations in the same order as the decode GEMVs (gemv_bf16_dot, k_gemv_nvfp4_sel, k_gemv_mxfp8_sel: a
// lane walks words lane, lane + 32, ...), so a verified token's products match its decode products bit for bit.
constexpr int SMALL_T = 8;
constexpr int VERIFY_GRAPH_MARGIN_MIB = 96;
#include "ink2_verify_experts.cuh"
// dense: Y[t][row] (row stride ldy) = W[row] . X[t] (row stride ldx), t < T <= SMALL_T; R rows per warp.  The T input
// rows are read straight from global memory (L1 / L2: T x K x 4 B <= 147 KB, reused by every warp of an SM): no
// shared-memory staging, no barrier, the weight loads of consecutive words pipelined (unroll 2).
template <int R>
__global__ void __launch_bounds__(256) k_gemv_bf16_multi(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                         int ldx, float* __restrict__ Y, int ldy, int N, int K, int T) {
    constexpr int TV = SMALL_T;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const uint4* w[R];
#pragma unroll
    for (int r = 0; r < R; ++r) w[r] = reinterpret_cast<const uint4*>(W + (size_t) min(row0 + r, N - 1) * K);
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int i = lane; i < K / 8; i += 32) {
        uint4 v[R];
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = __ldg(w[r] + i);
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float4* x4 = reinterpret_cast<const float4*>(X + (size_t) t * ldx);
            const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
#pragma unroll
            for (int r = 0; r < R; ++r)
                acc[r][t] += bf16lo(v[r].x) * a.x + bf16hi(v[r].x) * a.y + bf16lo(v[r].y) * a.z + bf16hi(v[r].y) * a.w +
                             bf16lo(v[r].z) * b.x + bf16hi(v[r].z) * b.y + bf16lo(v[r].w) * b.z + bf16hi(v[r].w) * b.w;
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}
template <int R>
__global__ void __launch_bounds__(256) k_gemv_fp8_multi(const uint8_t* __restrict__ W, const float* __restrict__ S,
                                                        const float* __restrict__ X, int ldx, float* __restrict__ Y,
                                                        int ldy, int N, int K, int T) {
    constexpr int TV = SMALL_T;
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const uint8_t* w[R];
    float scale[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, N - 1);
        w[r] = W + (size_t) row * K;
        scale[r] = __ldg(S + row);
    }
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float wt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) wt[r] = e4m3_decode(__ldg(w[r] + i)) * scale[r];
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float x = __ldg(X + (size_t) t * ldx + i);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][t] += wt[r] * x;
        }
    }
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane && row0 + r < N) Y[(size_t) t * ldy + row0 + r] = x;
        }
    }
}
// short matrices (N <= 256: router, gate down): one block per row, the K words split over 256 threads, block
// reduction per vector (latency-bound otherwise: a warp per row walks K alone)
__global__ void __launch_bounds__(256) k_gemv_bf16_multi_rows(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                              int ldx, float* __restrict__ Y, int ldy, int K, int T, bool decode_reduce = false) {
    constexpr int TV = SMALL_T;
    __shared__ float red[8][TV];
    const uint4* w = reinterpret_cast<const uint4*>(W + (size_t) blockIdx.x * K);
    float acc[TV];
#pragma unroll
    for (int t = 0; t < TV; ++t) acc[t] = 0.0f;
    for (int i = threadIdx.x; i < K / 8; i += 256) {
        const uint4 v = __ldg(w + i);
#pragma unroll
        for (int t = 0; t < TV; ++t) {
            if (t >= T) break;
            const float4* x4 = reinterpret_cast<const float4*>(X + (size_t) t * ldx);
            const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
            acc[t] += bf16lo(v.x) * a.x + bf16hi(v.x) * a.y + bf16lo(v.y) * a.z + bf16hi(v.y) * a.w + bf16lo(v.z) * b.x +
                      bf16hi(v.z) * b.y + bf16lo(v.w) * b.z + bf16hi(v.w) * b.w;
        }
    }
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        const float x = warp_sum(acc[t]);
        if (!lane) red[wp][t] = x;
    }
    __syncthreads();
    if (threadIdx.x < T) {
        const int t = threadIdx.x;
        float x = 0.0f;
        if (decode_reduce) {
            x = ((red[0][t] + red[4][t]) + (red[2][t] + red[6][t])) +
                ((red[1][t] + red[5][t]) + (red[3][t] + red[7][t]));
        } else {
            for (int u = 0; u < 8; ++u) x += red[u][t];
        }
        Y[(size_t) threadIdx.x * ldy + blockIdx.x] = x;
    }
}
// K = 64 (the gates' fg): 8 lanes per row (one word each), 4 rows per warp; the 8-lane butterfly is the decode's
// 32-lane warp_sum minus its zero steps (bit-identical)
__global__ void __launch_bounds__(256) k_gemv_bf16_multi_k64(const uint16_t* __restrict__ W, const float* __restrict__ X,
                                                             int ldx, float* __restrict__ Y, int ldy, int N, int T) {
    constexpr int TV = SMALL_T;
    __shared__ __align__(16) float xs[TV][64];
    for (int i = threadIdx.x; i < T * 64; i += 256) xs[i / 64][i % 64] = X[(size_t) (i / 64) * ldx + i % 64];
    __syncthreads();
    const int lane = threadIdx.x & 31, j = lane & 7, row = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 4 + (lane >> 3);
    const uint4 v = row < N ? __ldg(reinterpret_cast<const uint4*>(W + (size_t) row * 64) + j) : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= T) break;
        const float4 a = *reinterpret_cast<const float4*>(&xs[t][8 * j]), b = *reinterpret_cast<const float4*>(&xs[t][8 * j + 4]);
        float x = bf16lo(v.x) * a.x + bf16hi(v.x) * a.y + bf16lo(v.y) * a.z + bf16hi(v.y) * a.w + bf16lo(v.z) * b.x +
                  bf16hi(v.z) * b.y + bf16lo(v.w) * b.z + bf16hi(v.w) * b.w;
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        x += __shfl_xor_sync(0xffffffffu, x, 2);
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        if (j == 0 && row < N) Y[(size_t) t * ldy + row] = x;
    }
}
// grouped experts: the rows of one expert (blockIdx.y = tile of kb_moe_plan; with T <= SMALL_T an expert has at most
// SMALL_T rows, one tile) times its weights, read once.  C[r][n] = factor_e * W_e[n] . A[arow(r)], arow = rows[r] or r.
// R rows per warp; each word's weights decoded once for all the tile's rows; inputs read from L1 / L2.
#ifndef GRP_UNROLL
#define GRP_UNROLL 2
#endif
#ifndef GRP_MINB
#define GRP_MINB 2
#endif
constexpr int GRP_UNR = GRP_UNROLL;   // (a pragma argument is not macro-expanded)
template <bool NV, int R>
__global__ void __launch_bounds__(256, GRP_MINB) k_moe_gemv_grp(const float* __restrict__ A, int lda, const int* __restrict__ rows,
                                                      const uint8_t* const* __restrict__ tab,
                                                      const float* __restrict__ factors, const int* __restrict__ tile_e,
                                                      const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
                                                      const int* __restrict__ eoff, const int* __restrict__ ecnt,
                                                      float* __restrict__ C, int N, int K,
                                                      const uint8_t* resident = nullptr, bool want_hit = false) {
    constexpr int TV = SMALL_T, CPW = NV ? 8 : 4;
    __shared__ float e4[256];
    if ((int) blockIdx.y >= *ntiles) return;
    const int e = tile_e[blockIdx.y], r0 = tile_r0[blockIdx.y], nr = min(eoff[e] + ecnt[e] - r0, TV);
    if (resident && (resident[e] != 0) != want_hit) return;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    if (NV) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) e4[i] = e4m3_decode(i) * 16384.0f;
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const float* xr[TV];
#pragma unroll
    for (int t = 0; t < TV; ++t) xr[t] = A + (size_t) (t < nr ? (rows ? rows[r0 + t] : r0 + t) : 0) * lda;
    const int kw = K / CPW;   // words per row
    float acc[R][TV];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < TV; ++t) acc[r][t] = 0.0f;
#pragma unroll GRP_UNR
    for (int i = lane; i < kw; i += 32) {
        uint32_t v[R];
        uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = row0 + r;
            v[r] = __ldg(reinterpret_cast<const uint32_t*>(W + row * kw * 4) + i);
            sc[r] = NV ? __ldg(S + row * (K / 16) + (i >> 1)) : __ldg(S + row * (K / 32) + (i >> 3));
        }
        if (NV) {   // weights decoded once per word, then every row of the tile
            float wd[R][8], ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p0 = e2m1x2(vv & 0xff), p1 = e2m1x2((vv >> 8) & 0xff), p2 = e2m1x2((vv >> 16) & 0xff),
                             p3 = e2m1x2(vv >> 24);
                wd[r][0] = p0.x; wd[r][1] = p0.y; wd[r][2] = p1.x; wd[r][3] = p1.y;
                wd[r][4] = p2.x; wd[r][5] = p2.y; wd[r][6] = p3.x; wd[r][7] = p3.y;
                ws[r] = e4[sc[r]];
            }
#pragma unroll
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i),
                             b = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i + 1);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float part = wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w + wd[r][4] * b.x +
                                       wd[r][5] * b.y + wd[r][6] * b.z + wd[r][7] * b.w;
                    acc[r][t] += part * ws[r];
                }
            }
        } else {
            float wd[R][4], ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p01 = e4m3x2((vv & 0xffu) | ((vv & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((vv >> 16) & 0xffu) | ((vv & 0xff000000u) >> 8));
                wd[r][0] = p01.x; wd[r][1] = p01.y; wd[r][2] = p23.x; wd[r][3] = p23.y;
                ws[r] = exp2f((float) sc[r] - 119.0f);
            }
#pragma unroll
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + i);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float part = wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w;
                    acc[r][t] += part * ws[r];
                }
            }
        }
    }
    const float f = NV ? factors[e] : 1.0f;
#pragma unroll
    for (int t = 0; t < TV; ++t) {
        if (t >= nr) break;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane) C[(size_t) (r0 + t) * N + row0 + r] = NV ? x * f : x;
        }
    }
}

// --- tensor-core variant (--tc 1): FP16 inputs, FP32 accumulation.  NVFP4 expert weights are exact in fp16
// (e2m1 * e4m3 <= 2688, >= 2^-10, <= 6 significant bits; the per-expert factor stays an fp32 multiplier); the
// activations are rounded to fp16 (2^-11 relative).  Residual stream, norms, router, gates, attention stay fp32.
// MXFP8 (layers 20-23): e4m3 * 2^(s-127) with s in [113, 118] in this checkpoint (measured, mx_range.py): multiples of
// 2^-23 below 1, exact in fp16; stored * 2^10 (clear of the subnormals), the 2^-10 back as the output factor.
constexpr int TM = 64, TN = 128, TK = 32, TLD = TK + 8, TCLD = TN + 4;
template <bool NV, bool PACK = false, int BN = TN, typename T = half, bool FUSED = false>
__global__ void __launch_bounds__(BN * 2) kb_moe_gemm_tc(const T* __restrict__ A, int lda,
                                                      const uint8_t* const* __restrict__ tab,
                                                      const float* __restrict__ factors, const int* __restrict__ tile_e,
                                                      const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
                                                      const int* __restrict__ eoff, const int* __restrict__ ecnt,
                                                      float* __restrict__ C, int N, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if constexpr (!std::is_same_v<T, half>) {
        return;
    } else {
#endif
    constexpr bool FP16 = std::is_same_v<T, half>, TF32 = std::is_same_v<T, float>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    using Operand = half;
#else
    using Operand = std::conditional_t<TF32, wmma::precision::tf32, T>;
#endif
    constexpr int NW = BN / 32, NT = BN * 2, LD = BN + 4, AK = TF32 ? 8 : 16;
    constexpr int AB = TM * 4 / NT, AV = TF32 ? 2 : 1;
    static_assert(BN == 64 || BN == 128);
    constexpr size_t operand_bytes = (TM + BN) * TLD * sizeof(T);
    constexpr size_t output_bytes = TM * LD * sizeof(float);
    __shared__ __align__(32) unsigned char smraw[operand_bytes > output_bytes ? operand_bytes : output_bytes];
    T* As = reinterpret_cast<T*>(smraw);
    T* Bs = As + TM * TLD;
    float* Cs = reinterpret_cast<float*>(smraw);
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * BN;
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    const int tid = threadIdx.x, warp = tid / 32, wm = warp / NW, wn = warp % NW;
    const T* asrc[AB];
#pragma unroll
    for (int i = 0; i < AB; ++i) {
        const int row = (tid + NT * i) / 4;
        asrc[i] = r0 + row < rend ? A + (size_t) (r0 + row) * lda + (tid % 4) * 8 : nullptr;
    }
    wmma::fragment<wmma::accumulator, 16, 16, AK, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    // register prefetch: tile k0 + TK is loaded from global while tile k0 (in smem) goes through the MMAs.
    const bool live[2] = {r0 + wm * 32 < rend, r0 + wm * 32 + 16 < rend};
    uint4 av[AB][AV];
    uint2 wv[2];
    uint8_t sv[2];
    auto gload = [&](int k0) {
#pragma unroll
        for (int i = 0; i < AB; ++i)
#pragma unroll
            for (int j = 0; j < AV; ++j)
                av[i][j] = asrc[i] ? reinterpret_cast<const uint4*>(asrc[i] + k0)[j] : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int idx = tid + NT * u;
            const size_t wrow = (size_t) n0 + idx / 4;
            const int kc = k0 + (idx % 4) * 8;
            if (NV) {
                wv[u].x = __ldg(reinterpret_cast<const uint32_t*>(W + wrow * (K / 2) + kc / 2));
                sv[u] = __ldg(S + wrow * (K / 16) + kc / 16);
            } else {
                wv[u] = __ldg(reinterpret_cast<const uint2*>(W + wrow * K + kc));
                sv[u] = __ldg(S + wrow * (K / 32) + k0 / 32);
            }
        }
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
#pragma unroll
        for (int i = 0; i < AB; ++i)
#pragma unroll
            for (int j = 0; j < AV; ++j)
                reinterpret_cast<uint4*>(As + ((tid + NT * i) / 4) * TLD + (tid % 4) * 8)[j] = av[i][j];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            T* dst = Bs + ((tid + NT * u) / 4) * TLD + (tid % 4) * 8;
            if constexpr (!FP16) {
                const float scale = NV ? e4m3_scale(sv[u]) * 16384.0f : exp2f((float) sv[u] - 119.0f);
                const uint2 bytes = NV ? e2m1_half_bytes(wv[u].x) : uint2{};
                const float2 values[4] = {
                    __half22float2(NV ? e2m1_half2<0>(bytes) : e4m3_half2<0>(wv[u].x)),
                    __half22float2(NV ? e2m1_half2<1>(bytes) : e4m3_half2<1>(wv[u].x)),
                    __half22float2(NV ? e2m1_half2<2>(bytes) : e4m3_half2<0>(wv[u].y)),
                    __half22float2(NV ? e2m1_half2<3>(bytes) : e4m3_half2<1>(wv[u].y)),
                };
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float x = values[b].x * scale, y = values[b].y * scale;
                    if constexpr (TF32) {
                        dst[2 * b] = x;
                        dst[2 * b + 1] = y;
                    } else {
                        reinterpret_cast<__nv_bfloat162*>(dst)[b] = __floats2bfloat162_rn(x, y);
                    }
                }
                continue;
            }
            half2 h[4];
            if constexpr (FUSED && NV) {
                const uint2 lo = e2m1_half_lut_bytes(wv[u].x);
                const uint2 hi = e2m1_half_lut_bytes(wv[u].x >> 16);
                const half2 scale = __float2half2_rn(e4m3_scale(sv[u]));
                h[0] = __hmul2(*reinterpret_cast<const half2*>(&lo.x), scale);
                h[1] = __hmul2(*reinterpret_cast<const half2*>(&lo.y), scale);
                h[2] = __hmul2(*reinterpret_cast<const half2*>(&hi.x), scale);
                h[3] = __hmul2(*reinterpret_cast<const half2*>(&hi.y), scale);
            } else if constexpr (PACK && NV) {
                const uint2 bytes = e2m1_half_bytes(wv[u].x);
                const half2 bias = __float2half2_rn(16384.0f);
                const half2 scale = __float2half2_rn(e4m3_scale(sv[u]));
                h[0] = __hmul2(__hmul2(e2m1_half2<0>(bytes), bias), scale);
                h[1] = __hmul2(__hmul2(e2m1_half2<1>(bytes), bias), scale);
                h[2] = __hmul2(__hmul2(e2m1_half2<2>(bytes), bias), scale);
                h[3] = __hmul2(__hmul2(e2m1_half2<3>(bytes), bias), scale);
            } else if (PACK && sv[u] >= 85 && sv[u] <= 124) {
                const half2 scale = __float2half2_rn(__uint_as_float((sv[u] + 18u) << 23));
                if constexpr (FUSED) {
                    const uint2 lo = e4m3_half_bytes(wv[u].x), hi = e4m3_half_bytes(wv[u].y);
                    h[0] = __hmul2(e4m3_half2<0>(lo), scale);
                    h[1] = __hmul2(e4m3_half2<1>(lo), scale);
                    h[2] = __hmul2(e4m3_half2<0>(hi), scale);
                    h[3] = __hmul2(e4m3_half2<1>(hi), scale);
                } else {
                    h[0] = __hmul2(e4m3_half2<0>(wv[u].x), scale);
                    h[1] = __hmul2(e4m3_half2<1>(wv[u].x), scale);
                    h[2] = __hmul2(e4m3_half2<0>(wv[u].y), scale);
                    h[3] = __hmul2(e4m3_half2<1>(wv[u].y), scale);
                }
            } else if (NV) {
                const uint32_t v = wv[u].x;
                const float sc = e4m3_decode(sv[u]) * 16384.0f;
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const float2 p = e2m1x2((v >> (8 * b)) & 0xff);
                    h[b] = __floats2half2_rn(p.x * sc, p.y * sc);
                }
            } else {
                const float sc = exp2f((float) sv[u] - 109.0f);   // 2^(s-127) 2^8 2^10
                const uint32_t wd[2] = {wv[u].x, wv[u].y};
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const float2 p01 = e4m3x2((wd[b] & 0xffu) | ((wd[b] & 0xff00u) << 8));
                    const float2 p23 = e4m3x2(((wd[b] >> 16) & 0xffu) | ((wd[b] & 0xff000000u) >> 8));
                    h[2 * b] = __floats2half2_rn(p01.x * sc, p01.y * sc);
                    h[2 * b + 1] = __floats2half2_rn(p23.x * sc, p23.y * sc);
                }
            }
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<uint4*>(h);
        }
        __syncthreads();
        if (k0 + TK < K) gload(k0 + TK);
#pragma unroll
        for (int kk = 0; kk < TK; kk += AK) {
            if (FUSED && !live[0]) continue;
            wmma::fragment<wmma::matrix_a, 16, 16, AK, Operand, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, AK, Operand, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (!FUSED || live[i]) wmma::load_matrix_sync(a[i], As + (wm * 32 + i * 16) * TLD + kk, TLD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs + (wn * 32 + j * 16) * TLD + kk, TLD);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (FUSED && !live[i]) continue;
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            if (!FUSED || live[i]) wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * LD + wn * 32 + j * 16, c[i][j], LD, wmma::mem_row_major);
    __syncthreads();
    const float f = NV ? factors[e] : FP16 ? 1.0f / 1024.0f : 1.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int idx = tid + NT * u, row = idx / (BN / 4), c4 = idx % (BN / 4), r = r0 + row;
        if (r >= rend) continue;
        const float4 v = *reinterpret_cast<const float4*>(Cs + row * LD + c4 * 4);
        *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + c4 * 4) = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    }
#endif
}

// Grouped expert products for GGUF experts (prompt): as kb_moe_gemm / kb_moe_gemm_tc, the weights decoded by gg_ld8
// (no per-expert factor), output column n of w13 read from row gg_perm(n) (PERM)
template <int T, bool PERM>
__global__ void __launch_bounds__(256) kb_moe_gemm_gg(const float* __restrict__ A, int lda, const int* __restrict__ rows,
                                                      const uint8_t* const* __restrict__ tab, size_t rb,
                                                      const int* __restrict__ tile_e, const int* __restrict__ tile_r0,
                                                      const int* __restrict__ ntiles, const int* __restrict__ eoff,
                                                      const int* __restrict__ ecnt, float* __restrict__ C, int N, int K) {
    __shared__ __align__(16) float As[FKK][FM + 4], Ws[FKK][FN + 4];
    __shared__ uint32_t grid[512];
    __shared__ int8_t kv[16];
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * FN;
    const uint8_t* W = tab[e];
    if (!W) return;   // not in this batch (offload): another launch has it
    gg_tables(grid, kv);
    const int tid = threadIdx.x, ty = tid / 16, tx = tid % 16;
    const float* asrc[2];
    int arow_l[2], akq[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + 256 * u, row = idx / 8, r = r0 + row;
        arow_l[u] = row;
        akq[u] = idx % 8;
        asrc[u] = r < rend ? A + (size_t) (rows ? rows[r] : r) * lda + akq[u] * 4 : nullptr;
    }
    const int wn = tid / 4, wq = tid % 4, nrow = n0 + wn;
    const uint8_t* wp = W + (size_t) (PERM ? gg_perm(nrow, N) : nrow) * rb;
    float acc[4][4] = {};
    __syncthreads();   // the tables
    for (int k0 = 0; k0 < K; k0 += FKK) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float4 v = asrc[u] ? *reinterpret_cast<const float4*>(asrc[u] + k0) : make_float4(0, 0, 0, 0);
            const int kk = akq[u] * 4, row = arow_l[u];
            As[kk][row] = v.x; As[kk + 1][row] = v.y; As[kk + 2][row] = v.z; As[kk + 3][row] = v.w;
        }
        float w[8];
        gg_ld8<T>(wp, k0 + wq * 8, w, grid, kv);
#pragma unroll
        for (int j = 0; j < 8; ++j) Ws[wq * 8 + j][wn] = w[j];
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < FKK; ++kk) {
            const float4 a = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&Ws[kk][tx * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = r0 + ty * 4 + i;
        if (r < rend)
            *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + tx * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

template <int T, bool PERM>
__global__ void __launch_bounds__(256) kb_moe_gemm_tc_gg(const half* __restrict__ A, int lda,
                                                         const uint8_t* const* __restrict__ tab, size_t rb,
                                                         const int* __restrict__ tile_e, const int* __restrict__ tile_r0,
                                                         const int* __restrict__ ntiles, const int* __restrict__ eoff,
                                                         const int* __restrict__ ecnt, float* __restrict__ C, int N, int K) {
    __shared__ __align__(32) unsigned char smraw[TM * TCLD * 4];
    __shared__ uint32_t grid[512];
    __shared__ int8_t kv[16];
    half* As = reinterpret_cast<half*>(smraw);
    half* Bs = As + TM * TLD;
    float* Cs = reinterpret_cast<float*>(smraw);
    if ((int) blockIdx.x >= *ntiles) return;
    const int e = tile_e[blockIdx.x], r0 = tile_r0[blockIdx.x], rend = eoff[e] + ecnt[e], n0 = blockIdx.y * TN;
    const uint8_t* W = tab[e];
    if (!W) return;   // not in this batch (offload): another launch has it
    gg_tables(grid, kv);
    const int tid = threadIdx.x, warp = tid / 32, wm = warp / 4, wn = warp % 4;
    const int arow = tid / 4, akq = tid % 4;
    const half* asrc = r0 + arow < rend ? A + (size_t) (r0 + arow) * lda + akq * 8 : nullptr;
    int wn_[2], wq_[2];
    const uint8_t* wp[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + 256 * u;
        wn_[u] = idx / 4;
        wq_[u] = idx % 4;
        const int nrow = n0 + wn_[u];
        wp[u] = W + (size_t) (PERM ? gg_perm(nrow, N) : nrow) * rb;
    }
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.0f);
    __syncthreads();   // the tables
    uint4 av;
    float wv[2][8];
    auto gload = [&](int k0) {
        av = asrc ? *reinterpret_cast<const uint4*>(asrc + k0) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int u = 0; u < 2; ++u) gg_ld8<T>(wp[u], k0 + wq_[u] * 8, wv[u], grid, kv);
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += TK) {
        *reinterpret_cast<uint4*>(As + arow * TLD + akq * 8) = av;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            half2 h[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) h[b] = __floats2half2_rn(wv[u][2 * b], wv[u][2 * b + 1]);
            *reinterpret_cast<uint4*>(Bs + wn_[u] * TLD + wq_[u] * 8) = *reinterpret_cast<uint4*>(h);
        }
        __syncthreads();
        if (k0 + TK < K) gload(k0 + TK);
#pragma unroll
        for (int kk = 0; kk < TK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As + (wm * 32 + i * 16) * TLD + kk, TLD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs + (wn * 32 + j * 16) * TLD + kk, TLD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(Cs + (wm * 32 + i * 16) * TCLD + wn * 32 + j * 16, c[i][j], TCLD, wmma::mem_row_major);
    __syncthreads();
#pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int idx = tid + 256 * u, row = idx / 32, c4 = idx % 32, r = r0 + row;
        if (r >= rend) continue;
        *reinterpret_cast<float4*>(C + (size_t) r * N + n0 + c4 * 4) = *reinterpret_cast<const float4*>(Cs + row * TCLD + c4 * 4);
    }
}

// big prompt chunks (INK2_DQ_MIN tokens, --tc): an expert's weights decoded once to fp16 [N][K] (row gg_perm(n) for
// PERM), then a cuBLAS tensor-core GEMM per expert over its rows (the tile GEMMs decode the weights per 64-row tile)
template <int T, bool PERM>
__global__ void kb_dequant_gg(const uint8_t* const* __restrict__ tab, int e, size_t rb, half* __restrict__ out, int N, int K) {
    __shared__ uint32_t grid[512];
    __shared__ int8_t kv[16];
    gg_tables(grid, kv);
    __syncthreads();
    const uint8_t* W = tab[e];
    const size_t n8 = (size_t) N * (K / 8);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const int n = (int) (i / (K / 8)), kc = (int) (i % (K / 8)) * 8;
        float w[8];
        gg_ld8<T>(W + (size_t) (PERM ? gg_perm(n, N) : n) * rb, kc, w, grid, kv);
        half2 h[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) h[b] = __floats2half2_rn(w[2 * b], w[2 * b + 1]);
        *reinterpret_cast<uint4*>(out + (size_t) n * K + kc) = *reinterpret_cast<uint4*>(h);
    }
}
// fp32 [T][K] (row stride ld) -> fp16 [T][K]; bf16 -> fp16 (dense weights: exact for |w| >= 2^-14, the rare smaller
// ones lose low bits as fp16 subnormals)
__global__ void kb_f32_to_f16(const float* __restrict__ x, int ld, int K, half* __restrict__ y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t t = i / K, k = i % K;
    y[i] = __float2half_rn(x[t * ld + k]);
}
__global__ void kb_bf16_to_f16(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(__uint_as_float((uint32_t) src[i] << 16));
}

// Tensor-core attention (--tc 1): block = 64 queries x one q head, 4 warps (16 query rows each), key tiles of 32.
// Q (fp16, prepared in qh [T][QD]) stays in matrix_a fragments; K / V tiles converted fp32 -> fp16 into smem;
// S = Q K^T (fp32 accumulation) goes through smem for scale + bias + mask + online softmax (fp32), P in fp16;
// O stays in accumulator fragments, rescaled per row with a row map of the fragment elements found at start
// (store_matrix_sync of known values: the element -> row mapping is not specified by the API, so it is measured).
constexpr int AQ = 64, AK = 32, ALD = HD + 8, SLD = AK + 4, PLD = AK + 8, AW = 4 * NREP;
static_assert(16 * PLD * 2 <= 16 * SLD * 4, "P aliases S");
__global__ void __launch_bounds__(128 * NREP, 1) kb_attn_tc(const half* __restrict__ qh, const float* __restrict__ P, int sp,
                                                  const void* __restrict__ K, const void* __restrict__ V,
                                                  const __half* __restrict__ ksc, const __half* __restrict__ vsc,
                                                  const float* __restrict__ rel, int cap, int window, int pos0, int T,
                                                  float* __restrict__ out, int nsplit, float* __restrict__ spm,
                                                  float* __restrict__ spl, float* __restrict__ spo) {
    // nsplit > 1 (verify blocks, T <= AQ): blockIdx.z = key split, partial (max, sum, unnormalized out) per split into
    // spm / spl / spo, merged by kb_attn_merge_split; the sink counts in split 0 only.
    pos0 = VPOS(pos0);
    // GQA group per block: the NREP q heads of kv head g share each K / V tile (loaded and converted once);
    // warp w: head g * NREP + w / 4, query rows t0 + (w % 4) * 16.  Per warp the computation is unchanged.
    // P (fp16) overwrites the warp's own S rows once read; the row map lives in the K / V tile before the loop.
    __shared__ __align__(32) half KVs[2 * AK * ALD];
    __shared__ __align__(32) float Ss[AW][16 * SLD];
    __shared__ float ms[AW][16], ls[AW][16], fs[AW][16];
    static_assert(AW * 256 * 4 <= 2 * AK * ALD * 2, "row map fits in the K / V tile");
    half* Ks = KVs;
    half* Vs = KVs + AK * ALD;
    const int g = blockIdx.y, t0 = blockIdx.x * AQ, tid = threadIdx.x, w = tid / 32, lane = tid % 32;
    const int h = g * NREP + w / 4;
    const int tw = t0 + (w % 4) * 16;   // this warp's first query row
    half* Pw = reinterpret_cast<half*>(Ss[w]);
    int* rmw = reinterpret_cast<int*>(KVs) + w * 256;
    using FA = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using FBc = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
    using FBr = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major>;
    using FC = wmma::fragment<wmma::accumulator, 16, 16, 16, float>;
    // row map of accumulator elements
    FC probe;
    const int ne = probe.num_elements;
    for (int i = 0; i < ne; ++i) probe.x[i] = (float) (lane * ne + i);
    wmma::store_matrix_sync(Ss[w], probe, SLD, wmma::mem_row_major);
    __syncwarp();
    for (int cell = lane; cell < 256; cell += 32) {
        const int v = (int) Ss[w][(cell / 16) * SLD + cell % 16];
        rmw[v] = cell / 16;
    }
    __syncwarp();
    int rowof[8];
    for (int i = 0; i < ne && i < 8; ++i) rowof[i] = rmw[lane * ne + i];
    FA qa[HD / 16];
#pragma unroll
    for (int kd = 0; kd < HD / 16; ++kd) wmma::load_matrix_sync(qa[kd], qh + (size_t) tw * QD + h * HD + kd * 16, QD);
    FC o[HD / 16];
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) wmma::fill_fragment(o[n], 0.0f);
    const int split = blockIdx.z;
    if (lane < 16) {
        const int r = tw + lane;
        ms[w][lane] = split > 0 ? -INFINITY : r < T ? P[(size_t) r * sp + OFF_SINK + h] : 0.0f;
        ls[w][lane] = split > 0 ? 0.0f : 1.0f;
    }
    const float scale = rsqrtf((float) HD);
    const int nq = min(AQ, T - t0);
    const int pa = pos0 + t0, pb = pos0 + t0 + nq - 1;
    const int lo = window > 0 ? max(0, pa - window + 1) : 0;
    const int per = nsplit > 1 ? ((pb - lo + 1 + nsplit - 1) / nsplit + AK - 1) / AK * AK : pb - lo + 1;
    const int kb = lo + split * per, ke = min(pb, kb + per - 1);
    for (int k0 = kb; k0 <= ke; k0 += AK) {
        __syncthreads();
        for (int i = tid; i < AK * HD / 4; i += 128 * NREP) {   // float4 units
            const int r = i / (HD / 4), d = (i % (HD / 4)) * 4, j = k0 + r;
            float4 kv = make_float4(0, 0, 0, 0), vv = kv;
            if (j <= pb) {
                kv = kv_ld4<false>(K, ksc, (size_t) (j % cap), g * HD + d);
                vv = kv_ld4<true>(V, vsc, (size_t) (j % cap), g * HD + d);
            }
            half2 a[2] = {__floats2half2_rn(kv.x, kv.y), __floats2half2_rn(kv.z, kv.w)};
            half2 b[2] = {__floats2half2_rn(vv.x, vv.y), __floats2half2_rn(vv.z, vv.w)};
            *reinterpret_cast<uint2*>(Ks + r * ALD + d) = *reinterpret_cast<uint2*>(a);
            *reinterpret_cast<uint2*>(Vs + r * ALD + d) = *reinterpret_cast<uint2*>(b);
        }
        __syncthreads();
        if (tw >= T) continue;   // whole warp past the chunk (still joins the block barriers)
        FC s[AK / 16];
#pragma unroll
        for (int n = 0; n < AK / 16; ++n) {
            wmma::fill_fragment(s[n], 0.0f);
#pragma unroll
            for (int kd = 0; kd < HD / 16; ++kd) {
                FBc kb;
                wmma::load_matrix_sync(kb, Ks + n * 16 * ALD + kd * 16, ALD);
                wmma::mma_sync(s[n], qa[kd], kb, s[n]);
            }
            wmma::store_matrix_sync(Ss[w] + n * 16, s[n], SLD, wmma::mem_row_major);
        }
        __syncwarp();
        {
            const int r = lane / 2, c0 = (lane % 2) * 16, t = tw + r, p = pos0 + t;
            float sv[16], mx = -INFINITY;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int j = k0 + c0 + c, dist = p - j;
                const bool ok = t < T && j <= p && (window == 0 || dist < window);
                sv[c] = ok ? Ss[w][r * SLD + c0 + c] * scale +
                                 (dist < EXTENT ? rel[((size_t) t * NQ + h) * EXTENT + dist] : 0.0f)
                           : -INFINITY;
                mx = fmaxf(mx, sv[c]);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            // (-inf only in a split > 0 with every key so far masked for this row: nothing to rescale, e = 0)
            const float mo = ms[w][r], mn = fmaxf(mo, mx), f = mn == -INFINITY ? 1.0f : expf(mo - mn);
            float sum = 0.0f;
            __syncwarp();   // every S value of the warp read before P overwrites them
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const float e = mn == -INFINITY ? 0.0f : expf(sv[c] - mn);
                sum += e;
                Pw[r * PLD + c0 + c] = __float2half_rn(e);
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1);
            __syncwarp();
            if (!(lane % 2)) { ms[w][r] = mn; ls[w][r] = ls[w][r] * f + sum; fs[w][r] = f; }
        }
        __syncwarp();
        float fr[8];
        for (int i = 0; i < ne && i < 8; ++i) fr[i] = fs[w][rowof[i]];
#pragma unroll
        for (int n = 0; n < HD / 16; ++n)
            for (int i = 0; i < ne && i < 8; ++i) o[n].x[i] *= fr[i];
#pragma unroll
        for (int ks = 0; ks < AK / 16; ++ks) {
            FA pa_;
            wmma::load_matrix_sync(pa_, Pw + ks * 16, PLD);
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                FBr vb;
                wmma::load_matrix_sync(vb, Vs + ks * 16 * ALD + n * 16, ALD);
                wmma::mma_sync(o[n], pa_, vb, o[n]);
            }
        }
    }
    if (tw >= T) return;
    __syncwarp();
    if (nsplit > 1) {   // T <= AQ: rows tw.. of split `split`, [nsplit][AQ][...]
        if (lane < 16 && tw + lane < T) {
            const size_t i = ((size_t) split * AQ + tw + lane) * NQ + h;
            spm[i] = ms[w][lane];
            spl[i] = ls[w][lane];
        }
#pragma unroll
        for (int n = 0; n < HD / 16; ++n)
            wmma::store_matrix_sync(spo + ((size_t) split * AQ + tw) * QD + h * HD + n * 16, o[n], QD, wmma::mem_row_major);
        return;
    }
    float il[8];
    for (int i = 0; i < ne && i < 8; ++i) il[i] = 1.0f / ls[w][rowof[i]];
#pragma unroll
    for (int n = 0; n < HD / 16; ++n) {
        for (int i = 0; i < ne && i < 8; ++i) o[n].x[i] *= il[i];
        wmma::store_matrix_sync(out + (size_t) tw * QD + h * HD + n * 16, o[n], QD, wmma::mem_row_major);
    }
}

// merge of kb_attn_tc's key splits: grid (NQ, T), block HD
__global__ void kb_attn_merge_split(const float* __restrict__ spm, const float* __restrict__ spl,
                                    const float* __restrict__ spo, int nsplit, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < nsplit; ++s) M = fmaxf(M, spm[((size_t) s * AQ + t) * NQ + h]);
    float L = 0.0f, O = 0.0f;
    for (int s = 0; s < nsplit; ++s) {
        const size_t i = ((size_t) s * AQ + t) * NQ + h;
        if (spm[i] == -INFINITY) continue;
        const float f = expf(spm[i] - M);
        L += spl[i] * f;
        O += spo[((size_t) s * AQ + t) * QD + h * HD + d] * f;
    }
    out[(size_t) t * QD + h * HD + d] = O / L;
}

// SoftcappedSwiGLU on nr rows: gu [nr][2FF] -> act [nr][FF]
__global__ void kb_swiglu(const float* gu, float* act, int nr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nr * FF) return;
    const size_t k = i / FF, j = i % FF;
    const float g = gu[k * 2 * FF + 2 * j], u = gu[k * 2 * FF + 2 * j + 1];
    act[i] = (tanhf(g / GATE_CAP) * GATE_CAP) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / UP_CAP) * UP_CAP);
}

// expert-ordered fp16 copy of the MoE input: ah[r][k] = fp16(x[rows[r]][k]) (the rounding the TC GEMM applied per tile)
template <typename T>
__global__ void kb_gather_h(const float* __restrict__ x, const int* __restrict__ rows, T* __restrict__ ah) {
    const int r = blockIdx.x, src = rows[r];
    for (int k = threadIdx.x * 2; k < H; k += blockDim.x * 2) {
        const float* in = x + (size_t) src * H + k;
        T* out = ah + (size_t) r * H + k;
        if constexpr (std::is_same_v<T, half>) {
            *reinterpret_cast<half2*>(out) = __floats2half2_rn(in[0], in[1]);
        } else {
            *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(in[0], in[1]);
        }
    }
}
// kb_swiglu with an fp16 output (the down GEMM's A, same values as converting the fp32 act per tile)
template <typename T>
__global__ void kb_swiglu_h(const float* gu, T* act, int nr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nr * FF) return;
    const size_t k = i / FF, j = i % FF;
    const float g = gu[k * 2 * FF + 2 * j], u = gu[k * 2 * FF + 2 * j + 1];
    const float value = swiglu1(g, u);
    if constexpr (std::is_same_v<T, half>) {
        act[i] = __float2half_rn(value);
    } else {
        act[i] = __float2bfloat16_rn(value);
    }
}

// out[t][i] = sum_k wts[t][k] ey[slot[t][k]][i] (k in routing order, as k_moe_tail); grid (H / 256, T)
__global__ void kb_combine(const float* ey, const int* slot, const float* wts, float* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    float a = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
        const int r = t * TOPK + k;
        a += ey[(size_t) (slot ? slot[r] : r) * H + i] * wts[r];
    }
    out[(size_t) t * H + i] = a;
}

// Routing record by visit and token position.
__global__ void k_rec_ids(const int* ids, int* rec, const int* d_pos) {
    rec[(size_t) (*d_pos) * TOPK + threadIdx.x] = ids[threadIdx.x];
}
__global__ void kb_rec_ids(const int* ids, int* rec, int T, int pos0) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (size_t) T * TOPK) rec[((size_t) VPOS(pos0) + i / TOPK) * TOPK + i % TOPK] = ids[i];
}
// Expert cache (offload, --vram-reserve-mib).  Per pool: owner[slot] = l * NE + e or -1, stamp[slot] = last use (one
// clock for both pools); slot_of[l * NE + e] = slot or -1.  k_cache_plan (one block) stamps every id of the call
// first, then gives each miss the least recently used slot (ties: lowest index), so a call never evicts its own
// experts; it points the tables at the slot and queues the copy, which k_fetch does from mapped pinned host memory.
// n ids, duplicates allowed (n = TOPK in decode; T x TOPK for a multi-token verify).
// CBA: 32-bit clock, wraps after ~10M decoded tokens (LRU order then wrong for one pass, results still exact).
struct CacheArgs {
    int *slot_of, *owner;
    unsigned *stamp, *clock;
    int nslot;
    const uint8_t **tabA, **tabB;
    uint8_t* pool;
    size_t eb, partA;
    const uint8_t* const* host;   // device views of layer l's experts in mapped host memory ([NE])
    const uint8_t* fetch_ok = nullptr;
    int* fetch_stats = nullptr;
    const uint8_t** fsrc;
    uint8_t** fdst;
    int* nfetch;
    unsigned long long* fbytes;
    float* cnt = nullptr;
    int* hit_ids = nullptr;
    int* miss_ids = nullptr;
    int lfu = 0;
    int slot_min = 0;
    uint32_t* pf_pin = nullptr;
    const uint32_t* cur_gen = nullptr;
    int local_li = 0;
    int is_pre_layer = 0;
    const float* oracle_bonus = nullptr;
    unsigned long long* oracle_stats = nullptr;
    unsigned long long* demand_by_layer = nullptr;
    unsigned long long* verify_stats = nullptr;
    uint8_t* verify_hit = nullptr;
    VerifyExpertPlan verify_plan = {};
    int *verify_rows = nullptr, *verify_slot = nullptr;
};
constexpr int FETCH_MAX = 64, FETCH_BLOCKS = 96;
template <bool VERIFY = false, bool COMPACT = false>
__global__ void k_cache_plan(int l, const int* __restrict__ ids, int n, CacheArgs c) {
    static_assert(!COMPACT || VERIFY);
    __shared__ int miss[FETCH_MAX], pin[FETCH_MAX], nm, npin;
    __shared__ unsigned clk;
    __shared__ unsigned long long wmin[32];
    __shared__ uint32_t cur_g;
    __shared__ uint32_t active[(MXFP8_FIRST * NE + 31) / 32];
    __shared__ unsigned long long masks[COMPACT ? NE : 1];
    __shared__ int next_row, next_job[2], histogram[COMPACT ? SMALL_T : 1];
    if constexpr (VERIFY) {
        if (threadIdx.x < sizeof(active) / sizeof(active[0])) active[threadIdx.x] = 0;
        if constexpr (COMPACT) {
            if (threadIdx.x < NE) masks[threadIdx.x] = 0;
            if (threadIdx.x < SMALL_T) histogram[threadIdx.x] = 0;
            if (threadIdx.x == 0) {
                next_row = 0;
                next_job[0] = next_job[1] = 0;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        cur_g = c.cur_gen ? *c.cur_gen : 0u;
        unsigned t = *c.clock;
        int m = 0, np = 0, unique = 0, resident = 0;
        for (int i = 0; i < n; ++i) {
            const int e = ids[i];
            if (c.hit_ids) c.hit_ids[i] = -1;
            if (c.miss_ids) c.miss_ids[i] = -1;
            int dup_hit = -1;
            if constexpr (COMPACT) {
                if (masks[e]) dup_hit = 0;
                masks[e] |= 1ull << i;
            } else {
                for (int j = 0; j < i; ++j) {
                    if (ids[j] == e) { dup_hit = (c.hit_ids && c.hit_ids[j] >= 0) ? 1 : 0; break; }
                }
            }
            if constexpr (VERIFY) {
                if (c.slot_of[l * NE + e] >= 0) ++resident;
            }
            if (dup_hit >= 0) {
                if (dup_hit > 0 && c.hit_ids) c.hit_ids[i] = e;
                else if (c.miss_ids) c.miss_ids[i] = e;
                continue;
            }
            ++unique;
            const int key = l * NE + e;
            const int sl = c.slot_of[key];
            if constexpr (VERIFY) c.verify_hit[e] = sl >= 0;
            else if (c.cnt) c.cnt[key] = fminf(4.0f, c.cnt[key] + 1.0f);
            if (sl >= 0) {
                c.stamp[sl] = ++t;
                if constexpr (VERIFY) active[sl >> 5] |= 1u << (sl & 31);
                else pin[np++] = sl;
                if (c.hit_ids) c.hit_ids[i] = e;
                if (c.fetch_stats) atomicAdd(&c.fetch_stats[1], 1);
                if (c.pf_pin && cur_g != 0u) {
                    const uint32_t p = c.pf_pin[sl];
                    if (((p >> 5) & 0x07ffffffu) == cur_g && !(p & 0x80000000u)) {
                        c.pf_pin[sl] = p | 0x80000000u;
                        if (c.oracle_stats) {
                            const int si = c.is_pre_layer ? 9 : (l < 20 ? 7 : 8);
                            atomicAdd(&c.oracle_stats[si], 1ULL);
                        }
                    }
                }
            } else if (!c.fetch_ok || c.fetch_ok[key]) {
                miss[m++] = e;
                if (c.miss_ids) c.miss_ids[i] = e;
                if (c.oracle_stats) atomicAdd(&c.oracle_stats[l < 20 ? 10 : 11], 1ULL);
            } else if (c.fetch_stats) {
                atomicAdd(&c.fetch_stats[3], 1);
            }
        }
        if constexpr (VERIFY) {
            c.verify_stats[0] += n;
            c.verify_stats[1] += unique;
            c.verify_stats[2] += resident;
        }
        nm = m;
        npin = np;
        clk = t;
    }
    __syncthreads();
    if constexpr (COMPACT) {
        if (threadIdx.x < NE) {
            verify_emit_jobs(threadIdx.x, masks[threadIdx.x], n, c.verify_hit, c.verify_rows, c.verify_slot,
                             c.verify_plan, &next_row, next_job, histogram);
        }
        __syncthreads();
        verify_plan_stats(c.verify_plan, n, false, next_job, histogram);
    }
    const bool use_lfu = c.lfu && c.cnt;
    const int s0 = (c.slot_min > 0 && c.slot_min < c.nslot) ? c.slot_min : 0;
    for (int m = 0; m < nm; ++m) {
        unsigned long long best = ~0ull;
        for (int i = s0 + threadIdx.x; i < c.nslot; i += blockDim.x) {
            const int o = c.owner[i];
            if (o >= LOOP_BEGIN * NE && o < LOOP_END * NE) continue;   // loop core stays resident
            if (c.pf_pin && cur_g != 0u) {
                const uint32_t p = c.pf_pin[i];
                if (((p >> 5) & 0x07ffffffu) == cur_g && (int) (p & 15u) > c.local_li) continue;
            }
            bool busy = false;
            if constexpr (VERIFY) busy = (active[i >> 5] >> (i & 31)) & 1;
            else for (int k = 0; k < npin; ++k) busy |= (i == pin[k]);
            if (busy) continue;
            unsigned long long score;
            if (use_lfu) {
                const float bc = o < 0 ? 0.0f : (c.cnt[o] + (c.oracle_bonus ? c.oracle_bonus[o] : 0.0f));
                const unsigned qcnt = o < 0 ? 0u : (unsigned) min(65535.0f, bc * 256.0f);
                score = ((unsigned long long) qcnt << 48) | ((unsigned long long) c.stamp[i] << 16) | (unsigned) i;
            } else {
                score = ((unsigned long long) c.stamp[i] << 32) | (unsigned) i;
            }
            best = min(best, score);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if ((threadIdx.x & 31) == 0) wmin[threadIdx.x / 32] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int) (blockDim.x / 32); ++w) best = min(best, wmin[w]);
            if (best == ~0ull) {
                nm = m;
            } else {
                const int v = (int) (best & (use_lfu ? 0xffffu : 0xffffffffu)), e = miss[m], key = l * NE + e, old = c.owner[v];
                if (c.fetch_stats) { atomicAdd(&c.fetch_stats[0], 1); if (old >= 0) atomicAdd(&c.fetch_stats[2], 1); }
                if (old >= 0) { c.slot_of[old] = -1; c.tabA[old] = nullptr; c.tabB[old] = nullptr; }
                uint8_t* d = c.pool + (size_t) v * c.eb;
                c.owner[v] = key;
                c.slot_of[key] = v;
                c.stamp[v] = ++clk;
                if constexpr (VERIFY) active[v >> 5] |= 1u << (v & 31);
                else pin[npin++] = v;
                c.tabA[key] = d;
                c.tabB[key] = d + c.partA;
                c.fsrc[m] = c.host[e];
                c.fdst[m] = d;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *c.clock = clk;
        *c.nfetch = nm;
        *c.fbytes += (unsigned long long) nm * c.eb;
        if (c.demand_by_layer) atomicAdd(c.demand_by_layer + l, (unsigned long long) nm);
        if constexpr (VERIFY) c.verify_stats[3] += (unsigned long long) nm * c.eb;
    }
}
// queued copies, host -> slot: grid (FETCH_BLOCKS, max copies), 16 B per thread and step, 4 loads in flight
__global__ void k_fetch(const uint8_t* const* __restrict__ fsrc, uint8_t* const* __restrict__ fdst,
                        const int* __restrict__ nfetch, size_t bytes, size_t off = 0) {
    if ((int) blockIdx.y >= *nfetch) return;
    const uint4* src = reinterpret_cast<const uint4*>(fsrc[blockIdx.y] + off);
    uint4* dst = reinterpret_cast<uint4*>(fdst[blockIdx.y] + off);
    const size_t n = bytes / 16, st = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * st < n; i += 4 * st) {
        const uint4 a = src[i], b = src[i + st], cc = src[i + 2 * st], d = src[i + 3 * st];
        __stwt(dst + i, a); __stwt(dst + i + st, b); __stwt(dst + i + 2 * st, cc); __stwt(dst + i + 3 * st, d);
    }
    for (; i < n; i += st) __stwt(dst + i, src[i]);
}

// --kv-grow: slots [from, to) leave a pool: their experts out of the tables (the next use fetches them again)
__global__ void k_pool_evict(int* owner, int* slot_of, const uint8_t** tabA, const uint8_t** tabB, unsigned* stamp,
                             int from, int to) {
    const int s = from + (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= to) return;
    const int o = owner[s];
    if (o >= 0) { slot_of[o] = -1; tabA[o] = nullptr; tabB[o] = nullptr; owner[s] = -1; }
    stamp[s] = 0;
}

// Forced routing uses the recorded experts and this pass' own scores.
__global__ void kb_router_forced_pos(const float* logits, const int* forced, int* ids, float* wts, int pos0,
                                     const int* d_pos) {
    const int t = blockIdx.x, k = threadIdx.x;
    if (k) return;
    const int base = pos0 == -2 ? *d_pos : VPOS(pos0);
    const int* row = forced + (size_t) (base + t) * TOPK;
    float sc[TOPK], sum = 0.0f;
    for (int j = 0; j < TOPK; ++j) {
        sc[j] = 1.0f / (1.0f + expf(-logits[(size_t) t * NE + row[j]]));
        sum += sc[j];
    }
    for (int j = 0; j < TOPK; ++j) { ids[t * TOPK + j] = row[j]; wts[t * TOPK + j] = sc[j] / (sum + 1e-20f) * ROUTE_SCALE; }
}

__global__ void kb_add(const float* a, const float* b, float* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------------------------------------------------
// Checkpoint and weights

struct ReadOnlyMapping {
    const uint8_t* data = nullptr;
    size_t size = 0;

    ReadOnlyMapping() = default;
    ReadOnlyMapping(const ReadOnlyMapping&) = delete;
    ReadOnlyMapping& operator=(const ReadOnlyMapping&) = delete;

    ~ReadOnlyMapping() {
        if (!data) return;
#ifdef _WIN32
        UnmapViewOfFile(data);
#else
        munmap(const_cast<uint8_t*>(data), size);
#endif
    }

    std::string open(const std::string& path) {
#ifdef _WIN32
        const auto native_path = std::filesystem::path(path);
        HANDLE file = CreateFileW(native_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return "cannot open " + path;
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file, &length) || length.QuadPart <= 0 ||
            (uint64_t) length.QuadPart > std::numeric_limits<size_t>::max()) {
            CloseHandle(file);
            return "cannot stat " + path;
        }
        HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!mapping) return "cannot map " + path;
        data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(mapping);
        if (!data) return "cannot map " + path;
        size = (size_t) length.QuadPart;
#else
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return "cannot open " + path;
        struct stat info{};
        if (fstat(fd, &info) != 0 || info.st_size <= 0 || (uint64_t) info.st_size > std::numeric_limits<size_t>::max()) {
            ::close(fd);
            return "cannot stat " + path;
        }
        const size_t length = (size_t) info.st_size;
        void* view = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) return "cannot map " + path;
        data = static_cast<const uint8_t*>(view);
        size = length;
#endif
        return "";
    }
};

struct Ckpt {
    std::string path;
    StFile st;
    ReadOnlyMapping mapping;
    std::string map_file() { return mapping.open(path); }
    const StTensor& t(const std::string& name) const {
        auto it = st.tensors.find(name);
        if (it == st.tensors.end()) { std::fprintf(stderr, "missing tensor %s\n", name.c_str()); std::exit(1); }
        return it->second;
    }
    const uint8_t* data(const std::string& name) const {
        const StTensor& d = t(name);
        if (!mapping.data || d.end < d.begin || st.data_start > mapping.size || d.end > mapping.size - st.data_start) {
            std::fprintf(stderr, "%s: tensor mapping is unavailable or out of range\n", name.c_str());
            std::exit(1);
        }
        return mapping.data + st.data_start + d.begin;
    }
    std::vector<unsigned char> bytes(const std::string& name) const {
        std::vector<unsigned char> b;
        const std::string e = bel::safetensors::read_tensor(path, st, t(name), b);
        if (!e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); std::exit(1); }
        return b;
    }
    vec f32(const std::string& name) const {
        const StTensor& d = t(name);
        auto b = bytes(name);
        vec out;
        if (d.dtype == "F32") {
            out.resize(b.size() / 4);
            std::memcpy(out.data(), b.data(), b.size());
        } else if (d.dtype == "BF16") {
            out.resize(b.size() / 2);
            for (size_t i = 0; i < out.size(); ++i) {
                uint32_t u = (uint32_t) (b[2 * i] | (b[2 * i + 1] << 8)) << 16;
                std::memcpy(&out[i], &u, 4);
            }
        } else { std::fprintf(stderr, "%s: dtype %s\n", name.c_str(), d.dtype.c_str()); std::exit(1); }
        return out;
    }
};

size_t g_vram = 0;
void vmm_drain_cached();

void* dalloc(size_t bytes) {
    if (!bytes) return nullptr;   // an empty pool (GGUF: no MXFP8 slots)
    vmm_drain_cached();
    void* d = nullptr;
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemset(d, 0, bytes));
    g_vram += bytes;
    return d;
}
float* dfloats(size_t n) { return (float*) dalloc(n * 4); }
void* upload(const void* p, size_t bytes) {
    void* d = dalloc(bytes);
    if (!d) return nullptr;
    CK(cudaMemcpy(d, p, bytes, cudaMemcpyHostToDevice));
    return d;
}
float* dvec(const vec& v) { return (float*) upload(v.data(), v.size() * 4); }
// ---------------------------------------------------------------------------------------------------------------------
// Growable device ranges (CUDA virtual memory): an address range reserved once, physical chunks of the allocation
// granularity mapped and unmapped at its end.  The addresses never move.  Driver entry points resolved at run time
// (no link to libcuda), as in src/core/vmm.cpp.
struct Vmm {
    bool ok = false;
    size_t gran = 0;
    int dev = 0;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) access = nullptr;
};
Vmm g_vmm;
std::vector<CUmemGenericAllocationHandle> g_vmm_cached;
size_t g_vmm_cached_bytes = 0;
size_t g_vmm_reused_bytes = 0;
void vmm_drain_cached() {
    if (!g_vmm.ok || g_vmm_cached.empty()) return;
    for (CUmemGenericAllocationHandle h : g_vmm_cached) {
        if (g_vmm.release(h) != CUDA_SUCCESS) {
            std::fprintf(stderr, "cuMemRelease of cached allocation failed\n");
            std::exit(1);
        }
    }
    g_vram -= g_vmm_cached_bytes;
    g_vmm_cached.clear();
    g_vmm_cached_bytes = 0;
}
template <class F> bool vmm_resolve(const char* name, F& f) {
    cudaDriverEntryPointQueryResult q{};
    void* p = nullptr;
#if CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &p, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint(name, &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) { (void) cudaGetLastError(); return false; }
    f = (F) p;
    return true;
}
void vmm_init() {
    Vmm& a = g_vmm;
    decltype(&cuMemGetAllocationGranularity) granularity = nullptr;
    CK(cudaGetDevice(&a.dev));
    if (!vmm_resolve("cuMemGetAllocationGranularity", granularity) || !vmm_resolve("cuMemAddressReserve", a.reserve) ||
        !vmm_resolve("cuMemCreate", a.create) || !vmm_resolve("cuMemRelease", a.release) || !vmm_resolve("cuMemMap", a.map) ||
        !vmm_resolve("cuMemUnmap", a.unmap) || !vmm_resolve("cuMemSetAccess", a.access)) {
        std::fprintf(stderr, "--kv-grow: the driver's virtual memory entry points are missing\n");
        std::exit(1);
    }
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = a.dev;
    if (granularity(&a.gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || !a.gran) {
        std::fprintf(stderr, "--kv-grow: no allocation granularity\n");
        std::exit(1);
    }
    a.ok = true;
}
struct VRange {
    CUdeviceptr base = 0;
    size_t reserved = 0, mapped = 0;
    std::vector<CUmemGenericAllocationHandle> h;
    void* ptr() const { return (void*) base; }
    static size_t up(size_t b) { return (b + g_vmm.gran - 1) / g_vmm.gran * g_vmm.gran; }
    void init(size_t bytes) {
        reserved = up(std::max<size_t>(bytes, 1));
        if (g_vmm.reserve(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) {
            std::fprintf(stderr, "cuMemAddressReserve of %zu bytes failed\n", reserved);
            std::exit(1);
        }
    }
    size_t need(size_t bytes) const { return std::min(up(bytes), reserved); }   // mapped bytes for `bytes`
    bool map_to(size_t bytes) {   // false: out of memory (what was mapped stays)
        const size_t want = need(bytes);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = g_vmm.dev;
        CUmemAccessDesc acc{};
        acc.location = prop.location;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        while (mapped < want) {
            CUmemGenericAllocationHandle hd = 0;
            if (!g_vmm_cached.empty()) {
                hd = g_vmm_cached.back();
                g_vmm_cached.pop_back();
                g_vmm_cached_bytes -= g_vmm.gran;
                g_vmm_reused_bytes += g_vmm.gran;
            } else {
                if (g_vmm.create(&hd, g_vmm.gran, &prop, 0) != CUDA_SUCCESS) return false;
                g_vram += g_vmm.gran;
            }
            if (g_vmm.map(base + mapped, g_vmm.gran, 0, hd, 0) != CUDA_SUCCESS ||
                g_vmm.access(base + mapped, g_vmm.gran, &acc, 1) != CUDA_SUCCESS) {
                std::fprintf(stderr, "cuMemMap failed\n");
                std::exit(1);
            }
            h.push_back(hd);
            mapped += g_vmm.gran;
        }
        return true;
    }
    void unmap_to(size_t bytes) {
        const size_t want = need(bytes);
        while (mapped > want) {
            mapped -= g_vmm.gran;
            g_vmm.unmap(base + mapped, g_vmm.gran);
            g_vmm_cached.push_back(h.back());
            g_vmm_cached_bytes += g_vmm.gran;
            h.pop_back();
        }
    }
};

struct DMat {
    const uint16_t* d = nullptr;   // BF16 [n][k]
    int n = 0, k = 0;
    const int8_t* q = nullptr;     // or Q8_0 (GGUF / draft): codes [n][k], fp16 scales [n][k / 32]
    const uint32_t* q4 = nullptr;  // draft G32 packed INT4: 8 nibbles (+8 offset) per word [n][k / 8], scales in qs
    const __half* qs = nullptr;
    bool act_i8 = false;           // quantize activation to G32 INT8 for __dp4a dot product
    bool draft = false;            // draft matrix using G32 draft kernels
    const uint8_t* fp8 = nullptr;  // row-scaled E4M3 [n][k]
    const float* fp8s = nullptr;   // one scale per row
};

// Experts live in fixed-size slots of a device pool (one pool per format), each slot one expert as
// [w13 | w13 scales | w2 | w2 scales] (part A = w13 + scales, part B = w2 + scales).  The kernels address an expert
// through tA / tB (device tables, NE part pointers per layer, slices of E.tabA / E.tabB).
struct Experts {
    bool nvfp4 = true;
    const uint8_t* const* tA = nullptr;
    const uint8_t* const* tB = nullptr;
    const float *f13 = nullptr, *f2 = nullptr;
    int gg13 = 0, gg2 = 0;       // GGUF: ggml types of gate_up (part A) and down (part B), 0 = the checkpoint formats
    size_t rb13 = 0, rb2 = 0;    //   bytes per row
};
constexpr size_t NV_A = (size_t) 2 * FF * H / 2 + (size_t) 2 * FF * H / 16, NV_B = (size_t) H * FF / 2 + (size_t) H * FF / 16;
constexpr size_t MX_A = (size_t) 2 * FF * H + (size_t) 2 * FF * H / 32, MX_B = (size_t) H * FF + (size_t) H * FF / 32;
constexpr size_t NV_BYTES = NV_A + NV_B, MX_BYTES = MX_A + MX_B;   // 4478976 / 8211456
static_assert(NV_A % 256 == 0 && NV_BYTES % 256 == 0 && MX_A % 256 == 0 && MX_BYTES % 256 == 0, "slot alignment");

struct Gate { DMat down, fg; };   // fg: [forget; gain] stacked [2H, GATE_RANK]

struct Layer {
    bool full = false, loop = false;
    // proj: [wq 3072; gate_attn 3072; wr 384; sink 24; wk 1024; (k_wproj 32); wv 1024; (v_wproj 32)] stacked, K = H:
    // one launch when the query, key and value inputs are the same vector, three otherwise
    DMat proj, wo, router;
    int off_k = 0, off_v = 0, n_k = 0, n_v = 0;
    const float *q_scale, *rel_scale, *rel_proj, *k_conv = nullptr, *v_conv = nullptr, *k_static = nullptr,
                *v_static = nullptr, *attn_conv, *mlp_conv, *attn_norm = nullptr, *q_norm = nullptr,
                *k_norm = nullptr, *v_norm = nullptr, *mlp_norm, *attn_query = nullptr, *mlp_query, *router_bias;
    Experts ex;
    Gate gates[4];
};

struct Slot {
    void *K, *V;    // [cap][KVD] fp32 / fp16 / int8 codes with ksc / vsc (--kv, see kv_st)
    __half *ksc = nullptr, *vsc = nullptr;   // [cap][KVD / KVG]
    int cap = 0;
    bool full = false;
    float *khist, *vhist, *ahist, *mhist;   // [HR][C]
};

struct Bells { ink2cpu::InkBell* b[2]; };   // device views of the per-node doorbells
constexpr int SYNC_MAX = 2;   // misses of a visit computed on the GPU over PCIe (the PCIe share), at most
struct SyncArgs {             // the PCIe share's state, for k_cache_cpu and k_cpu_wait
    const uint8_t* const* xsrc;   // [NL * NE] device views of the experts in host memory
    const uint8_t** tabA;
    const uint8_t** tabB;
    uint8_t* stage;               // [SYNC_MAX] staging slots of MX_BYTES
    const uint8_t** fsrc;
    uint8_t** fdst;
    int* nfetch;
    int* keys;                    // [SYNC_MAX] the visit's PCIe experts (their table entries point at the staging)
    unsigned long long* fbytes;
    const uint8_t* home;          // [NL * NE] node of each expert
    float us_nv, us_mx;           // one expert over PCIe, us (0: the share off)
    float margin;                 // us the GPU side adds to the copies (its GEMVs, the background copies' PCIe)
};

struct Engine {
    const Ckpt* ck = nullptr;
    int ctx = 8192, nchunk_full = 0, nchunk_slide = WINDOW / CHUNK_SLIDE;
    std::vector<uint16_t> embed;   // host BF16
    std::vector<uint8_t> embed_q8; // or (GGUF) host Q8_0 rows of H / 32 blocks
    const float *embed_norm, *norm, *final_query, *msg_queries;
    DMat unembed;
    Layer L[NL];
    Slot S[NCALLS];
    int* d_pos;
    // activations
    float *h, *out, *Bbuf, *preB, *pre_h, *prev_stack;
    float *a, *t[4], *xq, *xk, *xv, *q, *k, *v, *kc, *vc, *dw, *rs, *rel, *sink, *gate, *att, *attn_out, *att2, *r;
    float *m, *mn, *cat, *gdown, *gf, *gg, *rl, *wts, *gu, *act, *ey, *moe, *y2, *logits;
    float *pm, *pl, *po, *emb_in, *pout, *gfg, *msg_batch;
    int* ids;
    bool graph = true;
    cudaGraphExec_t exec = nullptr;
    int* rec = nullptr;   // routing record / forcing [NCALLS][ctx][TOPK] (verification only)
    int rec_mode = 0;     // 1 record (one-token path), 2 force (prefill)
    unsigned long long* wait_ticks = nullptr; // optional GPU clock ticks spent waiting for CPU experts [NCALLS][ctx]
    bool grow = false;    // --kv-grow 1: the full-attention slots' K/V mapped as the context grows (VRange), the expert
    int grow_step = 8192; //   pools (offload) give memory up and take it back (--kv-grow-step cells)
    int kv_cells = 0;     //   cells mapped now
    int kvm = 1;          // --kv f32 (0) | f16 (1, default) | i8 (2: int8 cells + fp16 scale per 64
                          // layout) | i8r (3: i8 + Walsh-Hadamard rotation)
    // experts: every expert in layout order (NVFP4 layers 0-19 then MXFP8 layers 20-23, NE per layer, one slot
    // each); resident = the device pool holds them all, in that order
    uint8_t *pool_nv = nullptr, *pool_mx = nullptr;
    const uint8_t **tabA = nullptr, **tabB = nullptr;   // device [NL * NE]: part A / part B of expert (l, e)
    std::vector<const uint8_t*> htabA, htabB;            // host mirrors
    // offload (--vram-reserve-mib N: leave N MiB of the card free, the expert pools take what remains): every expert
    // in mapped host memory (xh), the pools hold nslot_nv / nslot_mx of them, LRU (k_cache_plan)
    int reserve_mib = -1;   // < 0: everything resident
    bool offload = false;
    bool lazy_experts = false;          // safetensors experts stay file-backed; CPU reads only routed misses
    bool gpu_fetch = false;             // INK2_GPU_FETCH=1: post-prefill pinned arena GPU fetch
    bool gpu_fetch_active = false;      // arena lives only in the decode phase
    bool nv_core_prefix = false;        // slots [0, LOOP_NV_SLOTS) hold only loop-core experts
    uint8_t fetch_layer[NL] = {};        // layers whose sources are pinned for GPU fetch
    uint8_t* fetch_ok_d = nullptr;       // device [NL * NE]: eligible for GPU fetch
    int* fetch_stats = nullptr;          // [fetches, hits, evictions, cpu-eligible misses]
    std::vector<uint8_t*> xh;            // [NL * NE] host address of expert (l, e) (regions placed per NUMA node)
    std::vector<ink2cpu::ExpertParts> expert_parts; // [NL * NE] source tensor views for lazy offload
    std::vector<ink2cpu::ExpertParts> orig_expert_parts; // mmap views saved before early pin
    uint8_t* pinned_host_experts = nullptr;
    size_t pinned_host_expert_bytes = 0;
    std::vector<uint32_t> expert_freq;   // optional route counts for initial expert placement
    std::vector<uint8_t> home;           // [NL * NE] its node
    const uint8_t** xsrc_d = nullptr;    // device [NL * NE]: its device view (mapped)
    std::vector<std::pair<void*, size_t>> regions;
    int nslot_nv = 0, nslot_mx = 0, mx_target = 0;   // mx_target: configured MXFP8 slots, restored after a prompt
    // CPU experts (--cpu-threads N, with offload): misses of a decode visit computed on the CPU (ink2_cpu), wanted
    // experts promoted into the pools in the background (copied during the next token, committed at its end)
    int cpu_threads = 0;
    bool cpu = false;
    unsigned long long* decode_misses = nullptr;    // optional per-physical-layer miss counts for plain decode
    unsigned long long* audit_demand = nullptr;
    int cpu_nodes = 1;
    // one doorbell per node, in that node's memory: its pool reads and writes local memory only, the GPU crosses
    ink2cpu::InkBell* bell[2] = {};
    Bells bell_d = {};
    const uint8_t* home_d = nullptr;   // [NL * NE] the node holding expert (l, e) (E.home)
    unsigned *d_seq = nullptr, *d_cur = nullptr;
    float* cnt = nullptr;   // [NL * NE] decayed use counts (placement)
    unsigned long long* prefill_routes = nullptr; // [NL * NE] routes observed in the current prompt
    SyncArgs sync = {};     // the PCIe share
    int *want_nv = nullptr, *want_mx = nullptr, *nwant_nv = nullptr, *nwant_mx = nullptr;
    int *pend_nv = nullptr, *pend_mx = nullptr, *npend_nv = nullptr, *npend_mx = nullptr;   // [i] = key, [PMAX + i] = slot
    const uint8_t **psrc_nv = nullptr, **psrc_mx = nullptr;   // promotion copies (k_fetch lists of their own)
    uint8_t **pdst_nv = nullptr, **pdst_mx = nullptr;
    int *pnf_nv = nullptr, *pnf_mx = nullptr;
    std::vector<float> hf13, hf2;        // [NL * NE] host copies of the NVFP4 factors (1 for MXFP8)
    cudaStream_t side = nullptr, fetch_stream = nullptr, pf_stream = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr, ev_fetch_start = nullptr, ev_fetch_partA = nullptr, ev_fetch_done = nullptr;
    cudaEvent_t ev_pf_start = nullptr, ev_pf_done = nullptr;
    cudaEvent_t ev_pre_start = nullptr, ev_pre_done = nullptr;
    VRange vpool_nv, vpool_mx;   // --kv-grow: the pools as growable ranges (owner / stamp sized for every expert)
    int *slot_of = nullptr, *owner_nv = nullptr, *owner_mx = nullptr, *nfetch = nullptr;
    bool oracle_on = false;      // INK2_ORACLE=1: CPU AVX-VNNI INT8 predictive conveyor
    bool oracle_ready = false;
    int oracle_pre_slice = 8192;
    int oracle_fetch_blocks = 4;
    bool oracle_pre2 = false;
    float oracle_pin_mx_tau = 0.0f;
    ink2oracle::OracleHostIO* oracle_io_h = nullptr;
    ink2oracle::OracleHostIO* oracle_io_d = nullptr;
    ink2oracle::OracleBatchIO* oracle_batch_io_h = nullptr;
    ink2oracle::OracleBatchIO* oracle_batch_io_d = nullptr;
    ink2oracle::ConveyorRuntime* oracle_rt = nullptr;
    uint32_t *pf_pin_nv = nullptr, *pf_pin_mx = nullptr, *pf_gen_d = nullptr;
    uint32_t *oracle_coda_seq_d = nullptr, *oracle_pre_seq_d = nullptr, *oracle_pre2_seq_d = nullptr;
    uint8_t* oracle_rec_ids_d = nullptr;   // [12][TOPK] selected ids of current outer layers
    float* oracle_bonus_d = nullptr;       // [NL * NE] eviction bonus from oracle predictions
    const uint8_t** pf_fsrc = nullptr;
    uint8_t** pf_fdst = nullptr;
    uint8_t* pf_is_mx = nullptr;
    int* pf_nfetch = nullptr;
    unsigned long long* oracle_stats_d = nullptr;
    int *hit_ids = nullptr, *miss_ids = nullptr, *d_argmax = nullptr;
    float* h_emb = nullptr;
    int *h_pos = nullptr, *h_argmax = nullptr;
    float* am_v = nullptr;
    int* am_i = nullptr;
    unsigned *stamp_nv = nullptr, *stamp_mx = nullptr, *clock = nullptr;
    const uint8_t** fsrc = nullptr;
    uint8_t** fdst = nullptr;
    unsigned long long* fbytes = nullptr;
    struct OracleStep {
        int32_t tok_in, pos, next_tok, req_id;
        uint16_t h[7][H];
        uint8_t ids[NCALLS][TOPK];
        uint16_t wts[NCALLS][TOPK];
        uint16_t rl[12][NE];
        uint64_t res[12][2];
        uint8_t miss[12];
        uint32_t pad;
    };
    OracleStep* oracle_d = nullptr;
    OracleStep* oracle_h = nullptr;
};
// GGUF (--model FILE.gguf): one format for every layer, its slots in pool_nv: [gate_up rows | down rows]
bool g_is_gguf = false;
size_t g_gg_a = 0, g_gg_b = 0;
bool ex_nv(int l) { return g_is_gguf || l < MXFP8_FIRST; }   // the layer's experts live in pool_nv
size_t ex_bytes(int l) { return g_is_gguf ? g_gg_a + g_gg_b : l < MXFP8_FIRST ? NV_BYTES : MX_BYTES; }
size_t ex_partA(int l) { return g_is_gguf ? g_gg_a : l < MXFP8_FIRST ? NV_A : MX_A; }
size_t ex_layer_off(int l) {   // offset of layer l's first expert in the resident / host layout
    if (g_is_gguf) return (size_t) l * NE * (g_gg_a + g_gg_b);
    return l < MXFP8_FIRST ? (size_t) l * NE * NV_BYTES
                           : (size_t) MXFP8_FIRST * NE * NV_BYTES + (size_t) (l - MXFP8_FIRST) * NE * MX_BYTES;
}
int g_slot = 0;   // the layer application being built (host side, baked into the launches)
int g_visit = 0;  // sequential visit index 0..47 within forward_device()
int g_rpw = 4;    // decode GEMV rows per warp, upper bound (INK2_RPW: 1, 2, 4, 8)
int g_sel_rpw = 2;   // expert (selected) GEMV rows per warp (INK2_SEL_RPW: 1, 2, 4, 8)
int g_grp_r = 4;   // small-T grouped expert GEMV rows per warp (INK2_GRP_R: 1, 2, 4)
int g_gemv_min_blocks = 164;   // bf16 GEMV: R halved until the grid has this many blocks (2 per SM; INK2_GEMV_MINB)

Engine E;

DMat dmat(const std::string& name) {
    const StTensor& t = E.ck->t(name);
    DMat m;
    m.n = (int) t.shape[0];
    m.k = 1;
    for (size_t i = 1; i < t.shape.size(); ++i) m.k *= (int) t.shape[i];
    auto b = E.ck->bytes(name);
    if (t.dtype == "BF16") {
        m.d = (const uint16_t*) upload(b.data(), b.size());
    } else if (t.dtype == "F8_E4M3") {
        if (b.size() != (size_t) m.n * m.k) { std::fprintf(stderr, "%s: bad FP8 size\n", name.c_str()); std::exit(1); }
        const StTensor& st = E.ck->t(name + ".__scale");
        auto sb = E.ck->bytes(name + ".__scale");
        if (st.dtype != "F32" || st.shape.size() != 1 || st.shape[0] != m.n || sb.size() != (size_t) m.n * sizeof(float)) {
            std::fprintf(stderr, "%s: bad FP8 row scales\n", name.c_str()); std::exit(1);
        }
        m.fp8 = (const uint8_t*) upload(b.data(), b.size());
        m.fp8s = (const float*) upload(sb.data(), sb.size());
    } else {
        std::fprintf(stderr, "%s: unsupported matrix dtype %s\n", name.c_str(), t.dtype.c_str());
        std::exit(1);
    }
    return m;
}
const float* fvec(const std::string& name) { return dvec(E.ck->f32(name)); }

DMat dmat_stack(const std::vector<std::string>& names) {   // matrices with the same K, rows concatenated
    std::vector<unsigned char> all;
    std::vector<float> scales;
    DMat m;
    std::string dtype;
    for (const auto& n : names) {
        const StTensor& t = E.ck->t(n);
        int k = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) k *= (int) t.shape[i];
        if (m.k && k != m.k) { std::fprintf(stderr, "%s: K %d != %d\n", n.c_str(), k, m.k); std::exit(1); }
        if (!dtype.empty() && dtype != t.dtype) { std::fprintf(stderr, "%s: mixed matrix dtypes\n", n.c_str()); std::exit(1); }
        dtype = t.dtype;
        m.k = k;
        m.n += (int) t.shape[0];
        auto b = E.ck->bytes(n);
        all.insert(all.end(), b.begin(), b.end());
        if (t.dtype == "F8_E4M3") {
            const StTensor& st = E.ck->t(n + ".__scale");
            auto sb = E.ck->bytes(n + ".__scale");
            if (st.dtype != "F32" || st.shape.size() != 1 || st.shape[0] != t.shape[0] || sb.size() != (size_t) t.shape[0] * sizeof(float)) {
                std::fprintf(stderr, "%s: bad FP8 row scales\n", n.c_str()); std::exit(1);
            }
            const size_t old = scales.size();
            scales.resize(old + (size_t) t.shape[0]);
            std::memcpy(scales.data() + old, sb.data(), sb.size());
        }
    }
    if (dtype == "BF16") m.d = (const uint16_t*) upload(all.data(), all.size());
    else if (dtype == "F8_E4M3") {
        if (all.size() != (size_t) m.n * m.k) { std::fprintf(stderr, "stack: bad FP8 size\n"); std::exit(1); }
        m.fp8 = (const uint8_t*) upload(all.data(), all.size());
        m.fp8s = (const float*) upload(scales.data(), scales.size() * sizeof(float));
    } else {
        std::fprintf(stderr, "stack: unsupported matrix dtype %s\n", dtype.c_str()); std::exit(1);
    }
    return m;
}

// the NUMA node of the GPU (sysfs), -1 when unknown
int gpu_node() {
    char bus[32] = {0};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, 0) != cudaSuccess) return -1;
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
    if (!f) return -1;
    int n = -1;
    if (std::fscanf(f, "%d", &n) != 1) n = -1;
    std::fclose(f);
    return n;
}

// the experts' memory (load / load_gguf, once ex_bytes is known): resident, the device pools; offload, host regions
// per NUMA node (E.xh / E.home / E.xsrc_d); the part tables
void expert_memory() {
    if (E.reserve_mib < 0 && g_is_gguf) {   // GGUF: one format, every layer in pool_nv
        E.pool_nv = (uint8_t*) dalloc(ex_layer_off(NL));
    } else if (E.reserve_mib < 0) {
        E.pool_nv = (uint8_t*) dalloc((size_t) MXFP8_FIRST * NE * NV_BYTES);
        E.pool_mx = (uint8_t*) dalloc((size_t) (NL - MXFP8_FIRST) * NE * MX_BYTES);
    } else {
        // every expert in host memory, registered (mapped) for the copies.  CPU experts on several nodes: each expert
        // whole on one node, alternating (a node's threads read local memory only); else all on the GPU's node.
        E.offload = true;
        E.cpu_nodes = E.cpu ? ink2cpu::nodes() : 1;
        if (E.cpu && !g_is_gguf) {
            E.lazy_experts = true;
            E.home.resize((size_t) NL * NE);
            E.expert_parts.resize((size_t) NL * NE);
            for (int k = 0; k < NL * NE; ++k) E.home[k] = E.cpu_nodes > 1 ? (uint8_t) (k % E.cpu_nodes) : 0;
            std::fprintf(stderr, "expert source: file-backed safetensors, CPU misses read on demand\n");
            E.hf13.assign((size_t) NL * NE, 1.0f);
            E.hf2.assign((size_t) NL * NE, 1.0f);
            E.tabA = (const uint8_t**) dalloc((size_t) NL * NE * sizeof(void*));
            E.tabB = (const uint8_t**) dalloc((size_t) NL * NE * sizeof(void*));
            E.htabA.assign((size_t) NL * NE, nullptr);
            E.htabB.assign((size_t) NL * NE, nullptr);
            return;
        }
        const int gnode = gpu_node();
        E.xh.assign((size_t) NL * NE, nullptr);
        E.home.assign((size_t) NL * NE, 0);
        std::vector<const uint8_t*> dev((size_t) NL * NE, nullptr);
        for (int n = 0; n < E.cpu_nodes; ++n) {
            size_t bytes = 0;
            for (int k = 0; k < NL * NE; ++k) {
                E.home[k] = E.cpu_nodes > 1 ? (uint8_t) (k % E.cpu_nodes) : 0;
                if (E.home[k] == n) bytes += ex_bytes(k / NE);
            }
            const int place = E.cpu_nodes > 1 ? n : std::max(gnode, 0);
            uint8_t* reg = (uint8_t*) ink2cpu::node_alloc(bytes, place);
            if (!reg) { std::fprintf(stderr, "cannot map %.2f GiB of host memory for the experts\n", bytes / 1073741824.0); std::exit(1); }
            CK(cudaHostRegister(reg, bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
            void* dv = nullptr;
            CK(cudaHostGetDevicePointer(&dv, reg, 0));
            E.regions.push_back({reg, bytes});
            size_t off = 0;
            for (int k = 0; k < NL * NE; ++k)
                if (E.home[k] == n) {
                    E.xh[k] = reg + off;
                    dev[k] = (const uint8_t*) dv + off;
                    off += ex_bytes(k / NE);
                }
        }
        E.xsrc_d = (const uint8_t**) upload(dev.data(), dev.size() * sizeof(void*));
    }
    E.hf13.assign((size_t) NL * NE, 1.0f);
    E.hf2.assign((size_t) NL * NE, 1.0f);
    E.tabA = (const uint8_t**) dalloc((size_t) NL * NE * sizeof(void*));
    E.tabB = (const uint8_t**) dalloc((size_t) NL * NE * sizeof(void*));
    E.htabA.assign((size_t) NL * NE, nullptr);
    E.htabB.assign((size_t) NL * NE, nullptr);
}

void load() {
    const Ckpt& ck = *E.ck;
    const std::string p = "model.llm.";
    E.embed_norm = fvec(p + "embed_norm.weight");
    E.norm = fvec(p + "norm.weight");
    E.final_query = fvec(p + "attn_res.output_query");
    {
        auto b = ck.bytes(p + "embed.weight");
        E.embed.resize(b.size() / 2);
        std::memcpy(E.embed.data(), b.data(), b.size());
    }
    E.unembed = dmat(p + "unembed.weight");
    {
        const vec q = ck.f32(p + "middle_cycle_cross_pass_queries"), kv = ck.f32(p + "middle_cycle_cross_pass_kv_queries");
        vec mq((size_t) NLOOP * 4 * H);
        for (int i = 0; i < NLOOP; ++i) {
            const float* src[4] = {&q[(size_t) (2 * i) * H], &kv[(size_t) (2 * i) * H], &kv[(size_t) (2 * i + 1) * H],
                                   &q[(size_t) (2 * i + 1) * H]};
            for (int j = 0; j < 4; ++j) std::memcpy(&mq[((size_t) i * 4 + j) * H], src[j], H * 4);
        }
        E.msg_queries = dvec(mq);
    }
    expert_memory();
    for (int l = 0; l < NL; ++l) {
        Layer& Y = E.L[l];
        const std::string q = p + "layers." + std::to_string(l) + ".";
        Y.full = full_layer(l);
        Y.loop = l >= LOOP_BEGIN && l < LOOP_END;
        {
            std::vector<std::string> parts = {q + "attn.wq_du.weight", q + "attn.gate_attn.weight", q + "attn.wr_du.weight",
                                              q + "attn.attn_sink_proj.weight", q + "attn.wk_dv.weight"};
            if (Y.full) parts.push_back(q + "attn.k_sconv.weight_proj");
            parts.push_back(q + "attn.wv_dv.weight");
            if (Y.full) parts.push_back(q + "attn.v_sconv.weight_proj");
            Y.proj = dmat_stack(parts);
            Y.off_k = OFF_K;
            Y.n_k = KVD + (Y.full ? NKV * KC : 0);
            Y.off_v = Y.off_k + Y.n_k;
            Y.n_v = Y.n_k;
            if (Y.proj.n != Y.off_v + Y.n_v) { std::fprintf(stderr, "layer %d: stacked rows %d\n", l, Y.proj.n); std::exit(1); }
        }
        Y.wo = dmat(q + "attn.wo_ud.weight");
        Y.router = dmat(q + "mlp.gate.weight");
        Y.router_bias = fvec(q + "mlp.gate.bias");
        Y.q_scale = fvec(q + "attn.q_l2_clip.scale");
        Y.rel_scale = fvec(q + "attn.rel_l2_clip.scale");
        Y.rel_proj = fvec(q + "attn.rel_logits_proj.proj");
        Y.attn_conv = fvec(q + "attn_sconv.weight");
        Y.mlp_conv = fvec(q + "mlp_sconv.weight");
        Y.mlp_norm = fvec(q + "mlp_norm.weight");
        if (Y.full) {
            Y.k_static = fvec(q + "attn.k_sconv.static_w");
            Y.v_static = fvec(q + "attn.v_sconv.static_w");
            Y.q_norm = fvec(q + "q_input_norm.weight");
            Y.k_norm = fvec(q + "k_input_norm.weight");
            Y.v_norm = fvec(q + "v_input_norm.weight");
        } else {
            Y.k_conv = fvec(q + "attn.k_sconv.weight");
            Y.v_conv = fvec(q + "attn.v_sconv.weight");
            Y.attn_norm = fvec(q + "attn_norm.weight");
        }
        if (l > 0) Y.attn_query = fvec(p + "attn_res.attn_queries." + std::to_string(l - 1));
        Y.mlp_query = fvec(p + "attn_res.mlp_queries." + std::to_string(l));
        if (Y.loop) {
            const char* names[4] = {"attn", "k", "v", "mlp"};
            for (int g = 0; g < 4; ++g) {
                const std::string c = q + "controllers." + names[g] + ".";
                Y.gates[g] = {dmat(c + "down_weight"), dmat_stack({c + "forget_weight", c + "gain_weight"})};
            }
        }
        Experts& X = Y.ex;
        X.nvfp4 = l < MXFP8_FIRST;
        {   // the four expert tensors interleaved into one slot per expert, then the layer into its pool range
            const std::string n13 = q + "mlp.experts.w13_weight", ns13 = q + "mlp.experts.w13_weight_scale";
            const std::string n2 = q + "mlp.experts.w2_weight", ns2 = q + "mlp.experts.w2_weight_scale";
            const size_t a = (size_t) (ck.t(n13).end - ck.t(n13).begin) / NE;
            const size_t b = (size_t) (ck.t(ns13).end - ck.t(ns13).begin) / NE;
            const size_t c = (size_t) (ck.t(n2).end - ck.t(n2).begin) / NE;
            const size_t d = (size_t) (ck.t(ns2).end - ck.t(ns2).begin) / NE, eb = ex_bytes(l);
            if (a + b + c + d != eb || a + b != ex_partA(l)) { std::fprintf(stderr, "layer %d: expert bytes %zu\n", l, a + b + c + d); std::exit(1); }
            if (E.lazy_experts) {
                const uint8_t* w13 = ck.data(n13), *s13 = ck.data(ns13), *w2 = ck.data(n2), *s2 = ck.data(ns2);
                for (int e = 0; e < NE; ++e)
                    E.expert_parts[(size_t) l * NE + e] = {w13 + (size_t) e * a, s13 + (size_t) e * b,
                                                           w2 + (size_t) e * c, s2 + (size_t) e * d, a, b, c, d};
            } else {
                const auto w13 = ck.bytes(n13), s13 = ck.bytes(ns13), w2 = ck.bytes(n2), s2 = ck.bytes(ns2);
                std::vector<uint8_t> lay(E.offload ? 0 : (size_t) NE * eb);
                for (int e = 0; e < NE; ++e) {
                    uint8_t* o = E.offload ? E.xh[(size_t) l * NE + e] : lay.data() + (size_t) e * eb;
                    std::memcpy(o, w13.data() + (size_t) e * a, a);
                    std::memcpy(o + a, s13.data() + (size_t) e * b, b);
                    std::memcpy(o + a + b, w2.data() + (size_t) e * c, c);
                    std::memcpy(o + a + b + c, s2.data() + (size_t) e * d, d);
                }
                if (!E.offload) {
                    uint8_t* dst = (X.nvfp4 ? E.pool_nv : E.pool_mx) + ex_layer_off(l) - (X.nvfp4 ? 0 : ex_layer_off(MXFP8_FIRST));
                    CK(cudaMemcpy(dst, lay.data(), lay.size(), cudaMemcpyHostToDevice));
                    for (int e = 0; e < NE; ++e) {
                        E.htabA[l * NE + e] = dst + (size_t) e * eb;
                        E.htabB[l * NE + e] = dst + (size_t) e * eb + ex_partA(l);
                    }
                }
            }
            X.tA = E.tabA + (size_t) l * NE;
            X.tB = E.tabB + (size_t) l * NE;
        }
        if (X.nvfp4) {
            const vec a13 = ck.f32(q + "mlp.experts.w13_weight_amax"), d13 = ck.f32(q + "mlp.experts.w13_weight_outer_scale_denominator");
            const vec a2 = ck.f32(q + "mlp.experts.w2_weight_amax"), d2 = ck.f32(q + "mlp.experts.w2_weight_outer_scale_denominator");
            vec f13(NE), f2(NE);
            for (int e = 0; e < NE; ++e) {
                f13[e] = a13[e] / d13[0];
                f2[e] = a2[e] / d2[0];
                E.hf13[(size_t) l * NE + e] = f13[e];
                E.hf2[(size_t) l * NE + e] = f2[e];
            }
            X.f13 = dvec(f13);
            X.f2 = dvec(f2);
        }
        std::fprintf(stderr, "\rloaded layer %d/%d, %.1f GiB in VRAM", l + 1, NL, g_vram / 1073741824.0);
    }
    std::fprintf(stderr, "\n");
    if (!E.offload) {
        CK(cudaMemcpy(E.tabA, E.htabA.data(), E.htabA.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(E.tabB, E.htabB.data(), E.htabB.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }
    if (E.gpu_fetch && std::getenv("INK2_GPU_FETCH_EARLY")) gpu_fetch_enable();
}

// ---------------------------------------------------------------------------------------------------------------------
// GGUF reader (one file, mapped read-only) and the loader for llama.cpp's merged inkling2_loop layout
struct GgTensor { uint32_t type = 0; int64_t ne[4] = {1, 1, 1, 1}; int nd = 0; const uint8_t* data = nullptr; size_t bytes = 0; };
struct Gguf {
    ReadOnlyMapping mapping;
    const uint8_t* base = nullptr;
    size_t size = 0;
    std::map<std::string, GgTensor> t;
    std::map<std::string, int64_t> ints;
    std::string arch;
    const GgTensor& get(const std::string& n) const {
        auto it = t.find(n);
        if (it == t.end()) { std::fprintf(stderr, "GGUF: missing tensor %s\n", n.c_str()); std::exit(1); }
        return it->second;
    }
    bool has(const std::string& n) const { return t.count(n) != 0; }
};
size_t gg_row_bytes(uint32_t type, int64_t ne0) {
    switch (type) {
    case GG_F32: return (size_t) ne0 * 4;
    case GG_F16: case GG_BF16: return (size_t) ne0 * 2;
    case GG_Q8_0: return (size_t) ne0 / 32 * 34;
    case GG_IQ4_NL: return (size_t) ne0 / 32 * 18;
    case GG_IQ3_S: return (size_t) ne0 / 256 * 110;
    default: return 0;
    }
}
std::string gg_open(const std::string& path, Gguf& g) {
    const std::string error = g.mapping.open(path);
    if (!error.empty()) return error;
    g.size = g.mapping.size;
    g.base = g.mapping.data;
    size_t p = 0;
    auto rd = [&](void* dst, size_t n) { if (p + n > g.size) { std::fprintf(stderr, "GGUF: truncated\n"); std::exit(1); } std::memcpy(dst, g.base + p, n); p += n; };
    auto u32 = [&] { uint32_t v; rd(&v, 4); return v; };
    auto u64 = [&] { uint64_t v; rd(&v, 8); return v; };
    auto str = [&] { const uint64_t n = u64(); std::string r((const char*) g.base + p, n); p += n; return r; };
    if (u32() != 0x46554747u) return path + ": not a GGUF file";
    const uint32_t ver = u32();
    if (ver < 2) return path + ": GGUF version 1";
    const uint64_t nt = u64(), nkv = u64();
    const size_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t align = 32;
    std::function<void(uint32_t, const std::string&)> skip = [&](uint32_t ty, const std::string& key) {
        if (ty == 8) { (void) str(); return; }
        if (ty == 9) {
            const uint32_t et = u32();
            const uint64_t n = u64();
            for (uint64_t i = 0; i < n; ++i) skip(et, "");
            return;
        }
        if (ty > 12) { std::fprintf(stderr, "GGUF: value type %u\n", ty); std::exit(1); }
        int64_t v = 0;
        if (ty == 4 || ty == 5) { uint32_t x; rd(&x, 4); v = ty == 5 ? (int32_t) x : x; }
        else if (ty == 10 || ty == 11) { uint64_t x; rd(&x, 8); v = (int64_t) x; }
        else p += sz[ty];
        if (!key.empty() && (ty == 4 || ty == 5 || ty == 10 || ty == 11)) g.ints[key] = v;
    };
    for (uint64_t i = 0; i < nkv; ++i) {
        const std::string key = str();
        const uint32_t ty = u32();
        if (key == "general.architecture" && ty == 8) { g.arch = str(); continue; }
        skip(ty, key);
        if (key == "general.alignment") align = (uint64_t) g.ints[key];
    }
    std::vector<std::pair<std::string, uint64_t>> offs;
    for (uint64_t i = 0; i < nt; ++i) {
        const std::string name = str();
        GgTensor x;
        x.nd = (int) u32();
        for (int d = 0; d < x.nd; ++d) x.ne[d] = (int64_t) u64();
        x.type = u32();
        const uint64_t off = u64();
        const size_t rb = gg_row_bytes(x.type, x.ne[0]);
        if (!rb) return name + ": ggml type " + std::to_string(x.type) + " is not supported";
        x.bytes = rb * (size_t) (x.ne[1] * x.ne[2] * x.ne[3]);
        g.t[name] = x;
        offs.push_back({name, off});
    }
    const size_t data = (p + align - 1) / align * align;
    for (auto& o : offs) {
        GgTensor& x = g.t[o.first];
        if (data + o.second + x.bytes > g.size) return o.first + ": data past the end of the file";
        x.data = g.base + data + o.second;
    }
    return "";
}

const Gguf* g_gg = nullptr;

uint16_t f32_to_bf16(float f) {   // round to nearest even
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// any supported 1-D / 2-D GGUF tensor as fp32 (row-major, ne0 fastest)
vec gg_f32(const std::string& n) {
    const GgTensor& x = g_gg->get(n);
    const size_t ne = (size_t) (x.ne[0] * x.ne[1] * x.ne[2] * x.ne[3]);
    vec out(ne);
    const uint8_t* b = x.data;
    switch (x.type) {
    case GG_F32: std::memcpy(out.data(), b, ne * 4); break;
    case GG_F16: for (size_t i = 0; i < ne; ++i) { uint16_t h; std::memcpy(&h, b + 2 * i, 2); out[i] = __half2float(*reinterpret_cast<__half*>(&h)); } break;
    case GG_BF16: for (size_t i = 0; i < ne; ++i) { uint16_t h; std::memcpy(&h, b + 2 * i, 2); uint32_t u = (uint32_t) h << 16; std::memcpy(&out[i], &u, 4); } break;
    case GG_Q8_0:
        for (size_t j = 0; j < ne / 32; ++j) {
            const uint8_t* q = b + j * 34;
            uint16_t h;
            std::memcpy(&h, q, 2);
            const float d = __half2float(*reinterpret_cast<__half*>(&h));
            for (int i = 0; i < 32; ++i) out[32 * j + i] = d * (float) (int8_t) q[2 + i];
        }
        break;
    default: std::fprintf(stderr, "%s: type %u where a dense tensor was expected\n", n.c_str(), x.type); std::exit(1);
    }
    return out;
}
// BF16 matrix from F32 / BF16 (exact) or another type (rounded; the loop gates, the router if not exact)
DMat gg_bf16_stack(const std::vector<std::string>& names) {
    DMat m;
    std::vector<uint16_t> all;
    size_t inexact = 0;
    for (const auto& n : names) {
        const GgTensor& x = g_gg->get(n);
        if (m.k && x.ne[0] != m.k) { std::fprintf(stderr, "%s: K %lld != %d\n", n.c_str(), (long long) x.ne[0], m.k); std::exit(1); }
        m.k = (int) x.ne[0];
        m.n += (int) (x.ne[1] * x.ne[2]);
        for (float f : gg_f32(n)) {
            const uint16_t h = f32_to_bf16(f);
            uint32_t u = (uint32_t) h << 16;
            float back;
            std::memcpy(&back, &u, 4);
            inexact += back != f;
            all.push_back(h);
        }
    }
    if (inexact && std::getenv("INK2_VERBOSE")) std::fprintf(stderr, "%s: %zu values rounded to BF16\n", names[0].c_str(), inexact);
    m.d = (const uint16_t*) upload(all.data(), all.size() * 2);
    return m;
}
// Q8_0 matrix (rows of the named tensors concatenated) repacked into codes [n][k] + scales [n][k / 32]
DMat gg_q8_stack(const std::vector<std::string>& names) {
    DMat m;
    std::vector<int8_t> q;
    std::vector<__half> sc;
    for (const auto& n : names) {
        const GgTensor& x = g_gg->get(n);
        if (x.type != GG_Q8_0) return gg_bf16_stack(names);   // a part in another type: the whole stack as BF16
        if (m.k && x.ne[0] != m.k) { std::fprintf(stderr, "%s: K differs\n", n.c_str()); std::exit(1); }
        m.k = (int) x.ne[0];
        const int64_t rows = x.ne[1] * x.ne[2];
        m.n += (int) rows;
        const size_t nb = (size_t) rows * (m.k / 32);
        for (size_t j = 0; j < nb; ++j) {
            const uint8_t* b = x.data + j * 34;
            __half h;
            std::memcpy(&h, b, 2);
            sc.push_back(h);
            for (int i = 0; i < 32; ++i) q.push_back((int8_t) b[2 + i]);
        }
    }
    m.q = (const int8_t*) upload(q.data(), q.size());
    m.qs = (const __half*) upload(sc.data(), sc.size() * 2);
    return m;
}
const float* gg_fvec(const std::string& n) { return dvec(gg_f32(n)); }
// a [rows][cols] tensor (ne0 = cols) transposed
vec gg_transpose(const std::string& n) {
    const GgTensor& x = g_gg->get(n);
    const vec a = gg_f32(n);
    const int64_t c = x.ne[0], r = x.ne[1];
    vec o(a.size());
    for (int64_t i = 0; i < r; ++i)
        for (int64_t j = 0; j < c; ++j) o[(size_t) j * r + i] = a[(size_t) i * c + j];
    return o;
}

void load_gguf() {
    const Gguf& g = *g_gg;
    if (g.arch != "inkling2_loop") { std::fprintf(stderr, "GGUF architecture %s, expected inkling2_loop\n", g.arch.c_str()); std::exit(1); }
    auto need = [&](const char* k, int64_t v) {
        auto it = g.ints.find(std::string("inkling2_loop.") + k);
        if (it == g.ints.end() || it->second != v) { std::fprintf(stderr, "GGUF: %s is not %lld\n", k, (long long) v); std::exit(1); }
    };
    need("block_count", NL); need("embedding_length", H); need("expert_count", NE); need("expert_used_count", TOPK);
    need("loop.start", LOOP_BEGIN); need("loop.end", LOOP_END); need("loop.count", PASSES); need("loop.gate_rank", GATE_RANK);
    need("attention.sliding_window", WINDOW); need("expert_feed_forward_length", FF);
    E.embed_norm = gg_fvec("token_embd_norm.weight");
    E.norm = gg_fvec("output_norm.weight");
    E.final_query = gg_fvec("output_res_query.weight");
    {
        const GgTensor& x = g.get("token_embd.weight");
        if (x.type != GG_Q8_0 || x.ne[0] != H) { std::fprintf(stderr, "token_embd: Q8_0 [%d] expected\n", H); std::exit(1); }
        E.embed_q8.assign(x.data, x.data + x.bytes);
    }
    E.unembed = gg_q8_stack({"output.weight"});
    {
        vec mq((size_t) NLOOP * 4 * H);
        for (int i = 0; i < NLOOP; ++i) {
            const vec q = gg_f32("blk." + std::to_string(LOOP_BEGIN + i) + ".loop_msg_query.weight");
            if (q.size() != (size_t) 4 * H) { std::fprintf(stderr, "loop_msg_query: size\n"); std::exit(1); }
            std::memcpy(&mq[(size_t) i * 4 * H], q.data(), q.size() * 4);
        }
        E.msg_queries = dvec(mq);
    }
    {   // expert types: the same in every layer (one pool); slot = [gate_up rows | down rows], 256-byte multiples
        for (int l = 0; l < NL; ++l)
            for (const char* n : {"ffn_gate_up_exps.weight", "ffn_down_exps.weight"}) {
                const GgTensor& x = g.get("blk." + std::to_string(l) + "." + n);
                if (x.type != GG_IQ3_S && x.type != GG_IQ4_NL && x.type != GG_Q8_0) {
                    std::fprintf(stderr, "layer %d: expert type %u (IQ3_S, IQ4_NL or Q8_0)\n", l, x.type);
                    std::exit(1);
                }
            }
        g_gg_a = g.get("blk.0.ffn_gate_up_exps.weight").bytes / NE;
        g_gg_b = g.get("blk.0.ffn_down_exps.weight").bytes / NE;
        if (g_gg_a % 16 || g_gg_b % 16) { std::fprintf(stderr, "GGUF experts: %zu / %zu bytes, not 16-byte multiples\n", g_gg_a, g_gg_b); std::exit(1); }
        expert_memory();
    }
    for (int l = 0; l < NL; ++l) {
        Layer& Y = E.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        Y.full = full_layer(l);
        Y.loop = l >= LOOP_BEGIN && l < LOOP_END;
        {
            std::vector<std::string> parts = {b + "attn_q.weight", b + "attn_gate.weight", b + "attn_rel.weight",
                                              b + "attn_sink_proj.weight", b + "attn_k.weight"};
            if (Y.full) parts.push_back(b + "attn_k_conv_proj.weight");
            parts.push_back(b + "attn_v.weight");
            if (Y.full) parts.push_back(b + "attn_v_conv_proj.weight");
            Y.proj = gg_q8_stack(parts);
            Y.off_k = OFF_K;
            Y.n_k = KVD + (Y.full ? NKV * KC : 0);
            Y.off_v = Y.off_k + Y.n_k;
            Y.n_v = Y.n_k;
            if (Y.proj.n != Y.off_v + Y.n_v) { std::fprintf(stderr, "layer %d: stacked rows %d\n", l, Y.proj.n); std::exit(1); }
        }
        Y.wo = gg_q8_stack({b + "attn_output.weight"});
        Y.router = gg_bf16_stack({b + "ffn_gate_inp.weight"});
        Y.router_bias = gg_fvec(b + "exp_probs_b.bias");
        Y.q_scale = gg_fvec(b + "attn_q_clip.weight");
        Y.rel_scale = gg_fvec(b + "attn_rel_clip.weight");
        Y.rel_proj = dvec(gg_transpose(b + "attn_rel_bias.weight"));   // the converter stored proj^T
        Y.attn_conv = gg_fvec(b + "attn_post_conv.weight");
        Y.mlp_conv = gg_fvec(b + "ffn_post_conv.weight");
        Y.mlp_norm = gg_fvec(b + "ffn_norm.weight");
        if (Y.full) {   // static_w was stored as flip(0).T: transpose back, then flip the taps
            for (int kv = 0; kv < 2; ++kv) {
                vec t = gg_transpose(b + (kv ? "attn_v_conv.weight" : "attn_k_conv.weight"));
                const size_t taps = t.size() / KVD;
                vec f(t.size());
                for (size_t r = 0; r < taps; ++r) std::memcpy(&f[r * KVD], &t[(taps - 1 - r) * KVD], KVD * 4);
                (kv ? Y.v_static : Y.k_static) = dvec(f);
            }
            Y.q_norm = gg_fvec(b + "attn_q_inp_norm.weight");
            Y.k_norm = gg_fvec(b + "attn_k_inp_norm.weight");
            Y.v_norm = gg_fvec(b + "attn_v_inp_norm.weight");
        } else {
            Y.k_conv = gg_fvec(b + "attn_k_conv.weight");
            Y.v_conv = gg_fvec(b + "attn_v_conv.weight");
            Y.attn_norm = gg_fvec(b + "attn_norm.weight");
        }
        if (l > 0) Y.attn_query = gg_fvec(b + "attn_res_query.weight");
        Y.mlp_query = gg_fvec(b + "ffn_res_query.weight");
        if (Y.loop) {
            const char* names[4] = {"q", "k", "v", "ffn"};
            for (int k = 0; k < 4; ++k) {
                const std::string c = b + "loop_" + names[k] + "_ctrl_";
                Y.gates[k] = {gg_bf16_stack({c + "down.weight"}), gg_bf16_stack({c + "forget.weight", c + "gain.weight"})};
            }
        }
        Experts& X = Y.ex;
        const GgTensor& gu = g.get(b + "ffn_gate_up_exps.weight");
        const GgTensor& dn = g.get(b + "ffn_down_exps.weight");
        if (gu.ne[0] != H || gu.ne[1] != 2 * FF || gu.ne[2] != NE || dn.ne[0] != FF || dn.ne[1] != H || dn.ne[2] != NE) {
            std::fprintf(stderr, "layer %d: expert shapes\n", l);
            std::exit(1);
        }
        X.nvfp4 = false;
        X.gg13 = (int) gu.type;
        X.gg2 = (int) dn.type;
        X.rb13 = gg_row_bytes(gu.type, gu.ne[0]);
        X.rb2 = gg_row_bytes(dn.type, dn.ne[0]);
        if (gu.bytes / NE != g_gg_a || dn.bytes / NE != g_gg_b) { std::fprintf(stderr, "layer %d: expert sizes differ\n", l); std::exit(1); }
        {   // one slot per expert: [gate_up rows | down rows], then the layer into its pool range (offload: E.xh)
            const size_t eb = ex_bytes(l);
            std::vector<uint8_t> lay(E.offload ? 0 : (size_t) NE * eb);
            for (int e = 0; e < NE; ++e) {
                uint8_t* o = E.offload ? E.xh[(size_t) l * NE + e] : lay.data() + (size_t) e * eb;
                std::memcpy(o, gu.data + (size_t) e * g_gg_a, g_gg_a);
                std::memcpy(o + g_gg_a, dn.data + (size_t) e * g_gg_b, g_gg_b);
            }
            if (!E.offload) {
                uint8_t* dst = E.pool_nv + ex_layer_off(l);
                CK(cudaMemcpy(dst, lay.data(), lay.size(), cudaMemcpyHostToDevice));
                for (int e = 0; e < NE; ++e) {
                    E.htabA[l * NE + e] = dst + (size_t) e * eb;
                    E.htabB[l * NE + e] = dst + (size_t) e * eb + g_gg_a;
                }
            }
            X.tA = E.tabA + (size_t) l * NE;
            X.tB = E.tabB + (size_t) l * NE;
        }
        std::fprintf(stderr, "\rloaded layer %d/%d, %.1f GiB in VRAM", l + 1, NL, g_vram / 1073741824.0);
    }
    std::fprintf(stderr, "\n");
    if (!E.offload) {
        CK(cudaMemcpy(E.tabA, E.htabA.data(), E.htabA.size() * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(E.tabB, E.htabB.data(), E.htabB.size() * sizeof(void*), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpyToSymbol(d_iq3s_grid, k_iq3s_grid, sizeof(k_iq3s_grid)));
    CK(cudaMemcpyToSymbol(c_iq4nl, k_iq4nl_values, sizeof(k_iq4nl_values)));
}

// offload: once everything else is allocated, the pools take the free VRAM minus --vram-reserve-mib and a margin
// (decode graph, cuBLAS workspaces), split 80 / 20 between NVFP4 and MXFP8 bytes (two-pool LRU replay of corpus12k,
// lru2.py: 0.20 best at 6, 7 and 8 GiB).  Initial content: looped layers first, then the others, expert order.
// CBA: fixed margin and 0.20 split; per-card measurement / a routing profile if the first tokens matter.
// INK2_OFF_MARGIN_MIB: VRAM kept beside --vram-reserve-mib for what is allocated after the pools (decode graph, cuBLAS,
// CPU-expert staging).  Measured on the 3090 at 8 GiB (reserve 15946, nvidia-smi peak): 17-31 MiB used after the pools
// with --tc 0 / 1, --cpu-threads 22, --spec 1, a 6000-token prompt at chunk 1024; 128 leaves ~100 MiB to spare.
int g_off_margin_mib = 128;
float g_off_mx_fraction = -1.0f;
float g_off_mx_evict_frac = 0.48f;
int mx_slots_for_budget(size_t budget) {
    if (g_is_gguf) return 0;
    const size_t mx_cap = (size_t) (NL - MXFP8_FIRST) * NE;
    if (g_off_mx_fraction > 0.0f) {
        return (int) std::min<size_t>((size_t) (budget * g_off_mx_fraction) / MX_BYTES, mx_cap);
    }
    const size_t core = (size_t) LOOP_NV_SLOTS * NV_BYTES;
    const size_t evict = budget > core ? budget - core : 0;
    return (int) std::clamp<size_t>((size_t) (evict * g_off_mx_evict_frac) / MX_BYTES, FETCH_MAX, mx_cap);
}
std::vector<int> expert_placement_order() {
    std::vector<int> order;
    order.reserve((size_t) NL * NE);
    for (int l = LOOP_BEGIN; l < LOOP_END; ++l)
        for (int e = 0; e < NE; ++e) order.push_back(l * NE + e);
    std::vector<int> outside;
    for (int l = 0; l < NL; ++l)
        if (l < LOOP_BEGIN || l >= LOOP_END)
            for (int e = 0; e < NE; ++e) outside.push_back(l * NE + e);
    if (E.expert_freq.size() == (size_t) NL * NE)
        std::stable_sort(outside.begin(), outside.end(), [](int a, int b) {
            return E.expert_freq[a] != E.expert_freq[b] ? E.expert_freq[a] > E.expert_freq[b] : a < b;
        });
    order.insert(order.end(), outside.begin(), outside.end());
    return order;
}
void update_nv_core_prefix(const std::vector<int>& owner) {
    E.nv_core_prefix = !g_is_gguf && E.nslot_nv >= LOOP_NV_SLOTS && (int) owner.size() >= LOOP_NV_SLOTS;
    for (int s = 0; E.nv_core_prefix && s < LOOP_NV_SLOTS; ++s)
        if (owner[s] < LOOP_BEGIN * NE || owner[s] >= LOOP_END * NE) E.nv_core_prefix = false;
}
void setup_offload() {
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t keep = ((size_t) E.reserve_mib << 20) + ((size_t) g_off_margin_mib << 20);
    const size_t budget = fr > keep ? fr - keep : 0;
    if (g_is_gguf) {   // one format, one pool
        E.nslot_mx = 0;
        E.nslot_nv = (int) std::min<size_t>(budget / ex_bytes(0), (size_t) NL * NE);
    } else {
        E.nslot_mx = mx_slots_for_budget(budget);
        E.nslot_nv = (int) std::min<size_t>((budget - (size_t) E.nslot_mx * MX_BYTES) / NV_BYTES, (size_t) MXFP8_FIRST * NE);
    }
    if (E.nslot_nv < FETCH_MAX || (!g_is_gguf && E.nslot_mx < FETCH_MAX)) {
        std::fprintf(stderr, "offload: %.2f GiB free, reserve %d MiB: room for %d + %d expert slots (need >= %d each)\n",
                     fr / 1073741824.0, E.reserve_mib, E.nslot_nv, E.nslot_mx, FETCH_MAX);
        std::exit(1);
    }
    E.mx_target = E.nslot_mx;
    const int cap_nv = g_is_gguf ? NL * NE : MXFP8_FIRST * NE, cap_mx = g_is_gguf ? 0 : (NL - MXFP8_FIRST) * NE;
    if (E.grow) {   // growable: --kv-grow takes slots back as the context grows (pool_resize)
        E.vpool_nv.init((size_t) cap_nv * ex_bytes(0));
        if (!E.vpool_nv.map_to((size_t) E.nslot_nv * ex_bytes(0))) { std::fprintf(stderr, "offload: pool mapping failed\n"); std::exit(1); }
        E.pool_nv = (uint8_t*) E.vpool_nv.ptr();
        if (cap_mx) {
            E.vpool_mx.init((size_t) cap_mx * MX_BYTES);
            if (!E.vpool_mx.map_to((size_t) E.nslot_mx * MX_BYTES)) { std::fprintf(stderr, "offload: pool mapping failed\n"); std::exit(1); }
            E.pool_mx = (uint8_t*) E.vpool_mx.ptr();
        }
    } else {
        E.pool_nv = (uint8_t*) dalloc((size_t) E.nslot_nv * ex_bytes(0));
        if (E.nslot_mx) E.pool_mx = (uint8_t*) dalloc((size_t) E.nslot_mx * MX_BYTES);
    }
    std::vector<int> slot_of((size_t) NL * NE, -1), own_nv(E.grow ? cap_nv : E.nslot_nv, -1),
                     own_mx(E.grow ? cap_mx : E.nslot_mx, -1);
    std::vector<unsigned> st_nv(own_nv.size(), 0), st_mx(own_mx.size(), 0);
    const std::vector<int> order = expert_placement_order();
    int used_nv = 0, used_mx = 0;
    std::vector<uint8_t> packed(E.lazy_experts ? MX_BYTES : 0);
    for (int key : order) {
        const int l = key / NE, e = key % NE;
        const bool nv = ex_nv(l);
        int& used = nv ? used_nv : used_mx;
        const int nslot = nv ? E.nslot_nv : E.nslot_mx;
        if (used >= nslot) continue;
        const size_t eb = ex_bytes(l);
        uint8_t* d = (nv ? E.pool_nv : E.pool_mx) + (size_t) used * eb;
        if (E.lazy_experts) {
            const ink2cpu::ExpertParts& p = E.expert_parts[(size_t) l * NE + e];
            if (p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes != eb) {
                std::fprintf(stderr, "layer %d expert %d: source size mismatch\n", l, e);
                std::exit(1);
            }
            std::memcpy(packed.data(), p.w13, p.w13_bytes);
            std::memcpy(packed.data() + p.w13_bytes, p.s13, p.s13_bytes);
            std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes, p.w2, p.w2_bytes);
            std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes + p.w2_bytes, p.s2, p.s2_bytes);
            CK(cudaMemcpy(d, packed.data(), eb, cudaMemcpyHostToDevice));
        } else {
            CK(cudaMemcpy(d, E.xh[(size_t) l * NE + e], eb, cudaMemcpyHostToDevice));
        }
        slot_of[l * NE + e] = used;
        (nv ? own_nv : own_mx)[used] = l * NE + e;
        // preserve descending placement priority in initial LRU tiebreak
        (nv ? st_nv : st_mx)[used] = (unsigned) (nslot - used);
        E.htabA[l * NE + e] = d;
        E.htabB[l * NE + e] = d + ex_partA(l);
        ++used;
    }
    CK(cudaMemcpy(E.tabA, E.htabA.data(), E.htabA.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.tabB, E.htabB.data(), E.htabB.size() * sizeof(void*), cudaMemcpyHostToDevice));
    update_nv_core_prefix(own_nv);
    auto ints = [](const std::vector<int>& v) { return (int*) upload(v.data(), v.size() * 4); };
    E.slot_of = ints(slot_of);
    E.owner_nv = ints(own_nv);
    E.owner_mx = ints(own_mx);
    E.stamp_nv = (unsigned*) upload(st_nv.data(), st_nv.size() * 4);
    E.stamp_mx = (unsigned*) upload(st_mx.data(), st_mx.size() * 4);
    const unsigned init_clk = (unsigned) std::max(E.nslot_nv, E.nslot_mx) + 1u;
    E.clock = (unsigned*) upload(&init_clk, 4);
    E.nfetch = (int*) dalloc(4);
    E.hit_ids = (int*) dalloc(TOPK * 4);
    E.miss_ids = (int*) dalloc(TOPK * 4);
    if (!E.cnt) E.cnt = dfloats((size_t) NL * NE);
    {
        int low_p = 0, high_p = 0;
        CK(cudaDeviceGetStreamPriorityRange(&low_p, &high_p));
        CK(cudaStreamCreateWithPriority(&E.fetch_stream, cudaStreamNonBlocking, high_p));
        CK(cudaStreamCreateWithPriority(&E.pf_stream, cudaStreamNonBlocking, low_p));
    }
    CK(cudaEventCreateWithFlags(&E.ev_fetch_start, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_fetch_partA, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_fetch_done, cudaEventDisableTiming));
    E.fsrc = (const uint8_t**) dalloc(FETCH_MAX * sizeof(void*));
    E.fdst = (uint8_t**) dalloc(FETCH_MAX * sizeof(void*));
    E.fbytes = (unsigned long long*) dalloc(8);
    std::fprintf(stderr, "offload: %.2f GiB free after the rest, reserve %d MiB -> %d NVFP4 + %d MXFP8 expert slots "
                         "(%.2f GiB, %.0f %% of the experts)\n", fr / 1073741824.0, E.reserve_mib, E.nslot_nv, E.nslot_mx,
                 ((size_t) E.nslot_nv * ex_bytes(0) + (size_t) E.nslot_mx * MX_BYTES) / 1073741824.0,
                 100.0 * ((size_t) E.nslot_nv * ex_bytes(0) + (size_t) E.nslot_mx * MX_BYTES) / ex_layer_off(NL));
    if (E.lazy_experts) {
        std::fprintf(stderr, "expert placement: loop core %d/%d resident; outer NVFP4 %d/%d, MXFP8 %d/%d\n",
                     std::min(E.nslot_nv, LOOP_NV_SLOTS), LOOP_NV_SLOTS, std::max(0, E.nslot_nv - LOOP_NV_SLOTS), (MXFP8_FIRST - NLOOP) * NE,
                     E.nslot_mx, (NL - MXFP8_FIRST) * NE);
    }
}

// bytes per cell of a slot's K (0), V (1), K scales (2), V scales (3) in format E.kvm
size_t kv_cell_bytes(int a) {
    const int m = E.kvm;
    switch (a) {
    case 0: return (size_t) KVD * (m == 0 ? 4 : m == 1 ? 2 : 1);
    case 1: return m == 4 ? KVD / 2 : (size_t) KVD * (m == 0 ? 4 : m == 1 ? 2 : 1);
    case 2: return m >= 2 ? (KVD / KVG) * 2 : 0;
    default: return m >= 2 ? (KVD / (m == 4 ? V4G : KVG)) * 2 : 0;
    }
}
std::vector<VRange> g_kvr;      // --kv-grow: the full slots' arrays
std::vector<size_t> g_kvr_bpc;  // their bytes per cell
size_t kv_mapped_for(int cells) {
    size_t t = 0;
    for (size_t i = 0; i < g_kvr.size(); ++i) t += g_kvr[i].need((size_t) cells * g_kvr_bpc[i]);
    return t;
}

// --kv-grow with offload: a pool's slot count changes.  Nothing may be running on the device; the decode graph (the
// slot count is one of its launch arguments) is rebuilt at the next token.
size_t vram_free() {
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    return std::min(tot, fr + g_vmm_cached_bytes);
}
size_t vram_keep() { return ((size_t) std::max(E.reserve_mib, 0) << 20) + ((size_t) g_off_margin_mib << 20); }   // as setup_offload
void promote_cancel();                   // (CPU experts)
void gpu_fetch_release();                // (phase-aware registered-source fetch)
void gpu_fetch_rebuild();                // (refresh host mirrors after a pool shrink)
cudaGraphExec_t g_vexec[9][2] = {};      // verify graphs indexed by rows and argmax/sampling output
cudaGraphExec_t g_batch_exec = nullptr;
bool g_batch_graph_oom = false;
int g_spec_draft_n_max = 0;
bool g_spec_sequential = false; // unified server route, including its sequential reference
bool g_spec_batch = false;
bool g_spec_ngram_mod = false;
int g_ngram_match = 24;
int g_ngram_min = 1;
int g_ngram_max = 7;
std::unique_ptr<NativeNgramMod> g_ngram_mod;
extern bool g_pf_route_active;
bool g_slide_compact = false;
int g_slide_last_pos = -1;
void sess_rebind();
double now_ms();
__global__ void k_repack_ring(const uint8_t* src, uint8_t* dst, size_t bytes_per_row, int old_cap, int new_cap,
                              int last_pos, int rows) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n = bytes_per_row * rows;
    if (i >= n) return;
    const int j = (int) (i / bytes_per_row);
    const int pos = last_pos - rows + 1 + j;
    const size_t src_i = (size_t) (pos % old_cap) * bytes_per_row + i % bytes_per_row;
    const size_t dst_i = (size_t) (pos % new_cap) * bytes_per_row + i % bytes_per_row;
    dst[dst_i] = src[src_i];
}
void invalidate_engine_graphs() {
    if (E.exec) { CK(cudaGraphExecDestroy(E.exec)); E.exec = nullptr; }
    if (g_batch_exec) { CK(cudaGraphExecDestroy(g_batch_exec)); g_batch_exec = nullptr; }
    for (auto& by_output : g_vexec) for (auto& x : by_output) if (x) { CK(cudaGraphExecDestroy(x)); x = nullptr; }
}
void full_split_fit(int last_pos) {
    const int max_splits = (E.ctx + CHUNK - 1) / CHUNK;
    const int splits = std::max(1, std::min(max_splits, (last_pos + CHUNK) / CHUNK));
    if (splits == E.nchunk_full) return;
    E.nchunk_full = splits;
    std::fprintf(stderr, "attention splits: full %d at populated position %d\n", splits, last_pos);
    invalidate_engine_graphs();
}
void pool_resize(bool nv, int n) {
    int& ns = nv ? E.nslot_nv : E.nslot_mx;
    VRange& r = nv ? E.vpool_nv : E.vpool_mx;
    const size_t eb = nv ? ex_bytes(0) : MX_BYTES;
    n = std::max(0, std::min(n, (int) (r.reserved / eb)));
    const bool shrank = n < ns;
    const int floor = FETCH_MAX;
    if (n < floor) {
        std::fprintf(stderr, "pool resize: refusing %s pool size %d below its %d-slot floor\n", nv ? "NVFP4" : "MXFP8", n, floor);
        std::exit(1);
    }
    if (n < ns) {
        if (E.cpu) promote_cancel();   // planned promotions may hold slots past n
        k_pool_evict<<<(ns - n + 255) / 256, 256>>>(nv ? E.owner_nv : E.owner_mx, E.slot_of, E.tabA, E.tabB,
                                                    nv ? E.stamp_nv : E.stamp_mx, n, ns);
        CK(cudaDeviceSynchronize());
        r.unmap_to((size_t) n * eb);
    } else if (n > ns) {
        if (!r.map_to((size_t) n * eb)) n = std::max(ns, (int) (r.mapped / eb));
    }
    ns = n;
    if (nv && n < LOOP_NV_SLOTS) E.nv_core_prefix = false;
    invalidate_engine_graphs();
    if (shrank && E.gpu_fetch_active) gpu_fetch_rebuild();
}
void refill_lazy_pool() {
    if (!E.lazy_experts) return;
    CK(cudaDeviceSynchronize());
    std::vector<int> slot_of((size_t) NL * NE), owner_nv((size_t) E.nslot_nv), owner_mx((size_t) E.nslot_mx);
    CK(cudaMemcpy(slot_of.data(), E.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(owner_nv.data(), E.owner_nv, owner_nv.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(owner_mx.data(), E.owner_mx, owner_mx.size() * sizeof(int), cudaMemcpyDeviceToHost));
    const std::vector<int> order = expert_placement_order();
    std::vector<uint8_t> packed;
    size_t bytes = 0;
    int filled_nv = 0, filled_mx = 0;
    bool used_async = false;
    auto is_pinned_contiguous = [&](const ink2cpu::ExpertParts& p, size_t eb) {
        return E.pinned_host_experts &&
               p.w13 >= E.pinned_host_experts &&
               p.w13 + eb <= E.pinned_host_experts + E.pinned_host_expert_bytes &&
               p.s13 == p.w13 + p.w13_bytes &&
               p.w2 == p.s13 + p.s13_bytes &&
               p.s2 == p.w2 + p.w2_bytes;
    };
    auto fill = [&](bool nv, std::vector<int>& owners, int& filled) {
        size_t next = 0;
        for (int s = 0; s < (int) owners.size(); ++s) {
            if (owners[s] >= 0) continue;
            int key = -1;
            while (next < order.size()) {
                const int candidate = order[next++], l = candidate / NE;
                if (ex_nv(l) == nv && slot_of[candidate] < 0) { key = candidate; break; }
            }
            if (key < 0) break;
            const int l = key / NE;
            const ink2cpu::ExpertParts& p = E.expert_parts[key];
            const size_t eb = ex_bytes(l);
            if (p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes != eb) {
                std::fprintf(stderr, "layer %d expert %d: source size mismatch during pool refill\n", l, key % NE);
                std::exit(1);
            }
            uint8_t* pool = nv ? E.pool_nv : E.pool_mx;
            uint8_t* dst = pool + (size_t) s * eb;
            if (is_pinned_contiguous(p, eb)) {
                CK(cudaMemcpyAsync(dst, p.w13, eb, cudaMemcpyHostToDevice, cudaStreamPerThread));
                used_async = true;
            } else {
                if (packed.size() < eb) packed.resize(MX_BYTES);
                std::memcpy(packed.data(), p.w13, p.w13_bytes);
                std::memcpy(packed.data() + p.w13_bytes, p.s13, p.s13_bytes);
                std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes, p.w2, p.w2_bytes);
                std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes + p.w2_bytes, p.s2, p.s2_bytes);
                CK(cudaMemcpy(dst, packed.data(), eb, cudaMemcpyHostToDevice));
            }
            slot_of[key] = s;
            owners[s] = key;
            bytes += eb;
            ++filled;
        }
    };
    fill(true, owner_nv, filled_nv);
    fill(false, owner_mx, filled_mx);
    if (used_async) CK(cudaStreamSynchronize(cudaStreamPerThread));
    if (!bytes) return;
    std::fill(E.htabA.begin(), E.htabA.end(), nullptr);
    std::fill(E.htabB.begin(), E.htabB.end(), nullptr);
    for (int key = 0; key < NL * NE; ++key) {
        const int slot = slot_of[key];
        if (slot < 0) continue;
        const int l = key / NE;
        const bool nv = ex_nv(l);
        const int count = nv ? E.nslot_nv : E.nslot_mx;
        if (slot >= count) { std::fprintf(stderr, "layer %d expert %d: invalid slot after pool refill\n", l, key % NE); std::exit(1); }
        uint8_t* pool = nv ? E.pool_nv : E.pool_mx;
        E.htabA[key] = pool + (size_t) slot * ex_bytes(l);
        E.htabB[key] = E.htabA[key] + ex_partA(l);
    }
    CK(cudaMemcpy(E.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.owner_nv, owner_nv.data(), owner_nv.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.owner_mx, owner_mx.data(), owner_mx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.tabA, E.htabA.data(), E.htabA.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.tabB, E.htabB.data(), E.htabB.size() * sizeof(void*), cudaMemcpyHostToDevice));
    update_nv_core_prefix(owner_nv);
    unsigned long long fetched = 0;
    CK(cudaMemcpy(&fetched, E.fbytes, sizeof(fetched), cudaMemcpyDeviceToHost));
    fetched += bytes;
    CK(cudaMemcpy(E.fbytes, &fetched, sizeof(fetched), cudaMemcpyHostToDevice));
    std::fprintf(stderr, "pool refill: restored %d NVFP4 + %d MXFP8 experts (%.2f GiB)\n", filled_nv, filled_mx,
                 bytes / 1073741824.0);
}
// the pools give up `bytes`, in proportion to their sizes
std::vector<int> read_placement_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open expert placement %s\n", path.c_str()); std::exit(1); }
    std::vector<int> keys;
    int l, e;
    while (f >> l >> e) {
        if (l < 0 || l >= NL || e < 0 || e >= NE) {
            std::fprintf(stderr, "invalid expert placement entry %d %d\n", l, e);
            std::exit(1);
        }
        keys.push_back(l * NE + e);
    }
    if (!f.eof() || keys.empty()) {
        std::fprintf(stderr, "invalid or empty expert placement %s\n", path.c_str());
        std::exit(1);
    }
    return keys;
}

void write_placement_file(const std::string& path) {
    if (path.empty()) return;
    std::vector<int> slot_of((size_t) NL * NE);
    CK(cudaMemcpy(slot_of.data(), E.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost));
    std::ofstream f(path);
    if (!f) { std::fprintf(stderr, "cannot write expert placement %s\n", path.c_str()); std::exit(1); }
    size_t bytes = 0;
    for (int key = 0; key < NL * NE; ++key) {
        if (slot_of[key] < 0) continue;
        const int l = key / NE;
        f << l << ' ' << key % NE << '\n';
        bytes += ex_bytes(l);
    }
    if (!f) { std::fprintf(stderr, "failed writing expert placement %s\n", path.c_str()); std::exit(1); }
    std::fprintf(stderr, "INK2_EXPERT_PLACEMENT bytes=%zu nv_slots=%d mx_slots=%d file=%s\n", bytes,
                 E.nslot_nv, E.nslot_mx, path.c_str());
}

void apply_placement_file(const std::string& path) {
    if (path.empty()) return;
    if (!E.cpu || !E.offload || !E.lazy_experts || !E.grow || g_is_gguf) {
        std::fprintf(stderr, "--expert-placement needs lazy safetensors offload and --kv-grow 1\n");
        std::exit(2);
    }
    std::vector<int> keys = read_placement_file(path);
    std::vector<int> seen((size_t) NL * NE, 0);
    int target_nv = 0, target_mx = 0;
    size_t target_bytes = 0;
    for (int key : keys) {
        if (seen[key]++) { std::fprintf(stderr, "duplicate expert placement entry %d %d\n", key / NE, key % NE); std::exit(1); }
        const int l = key / NE;
        if (ex_nv(l)) ++target_nv; else ++target_mx;
        target_bytes += ex_bytes(l);
    }
    const size_t cap_nv = E.vpool_nv.reserved / ex_bytes(0), cap_mx = E.vpool_mx.reserved / MX_BYTES;
    if (target_nv < FETCH_MAX || target_mx < FETCH_MAX || target_nv > cap_nv || target_mx > cap_mx) {
        std::fprintf(stderr,
                     "expert placement must meet pool floors %d/%d and capacities %zu/%zu slots; got %zu bytes and %d/%d slots\n",
                     FETCH_MAX, FETCH_MAX, cap_nv, cap_mx, target_bytes, target_nv, target_mx);
        std::exit(1);
    }
    if (target_mx < E.nslot_mx) pool_resize(false, target_mx);
    if (target_nv < E.nslot_nv) pool_resize(true, target_nv);
    if (target_mx > E.nslot_mx) pool_resize(false, target_mx);
    if (target_nv > E.nslot_nv) pool_resize(true, target_nv);
    if (E.nslot_nv != target_nv || E.nslot_mx != target_mx) {
        std::fprintf(stderr, "expert placement cannot map its exact byte budget (%zu bytes)\n", target_bytes);
        std::exit(1);
    }

    const size_t cap_count = (size_t) NL * NE;
    std::vector<int> slot_of(cap_count, -1);
    std::vector<int> owner_nv(cap_nv, -1), owner_mx(cap_mx, -1);
    std::vector<unsigned> stamp_nv(cap_nv, 0), stamp_mx(cap_mx, 0);
    std::fill(E.htabA.begin(), E.htabA.end(), nullptr);
    std::fill(E.htabB.begin(), E.htabB.end(), nullptr);
    std::vector<uint8_t> packed(MX_BYTES);
    int used_nv = 0, used_mx = 0;
    for (int key : keys) {
        const int l = key / NE;
        const bool nv = ex_nv(l);
        const int slot = nv ? used_nv++ : used_mx++;
        const size_t eb = ex_bytes(l);
        const ink2cpu::ExpertParts& p = E.expert_parts[key];
        if (p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes != eb) {
            std::fprintf(stderr, "layer %d expert %d: source size mismatch in placement replay\n", l, key % NE);
            std::exit(1);
        }
        std::memcpy(packed.data(), p.w13, p.w13_bytes);
        std::memcpy(packed.data() + p.w13_bytes, p.s13, p.s13_bytes);
        std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes, p.w2, p.w2_bytes);
        std::memcpy(packed.data() + p.w13_bytes + p.s13_bytes + p.w2_bytes, p.s2, p.s2_bytes);
        uint8_t* pool = nv ? E.pool_nv : E.pool_mx;
        uint8_t* dst = pool + (size_t) slot * eb;
        CK(cudaMemcpy(dst, packed.data(), eb, cudaMemcpyHostToDevice));
        slot_of[key] = slot;
        (nv ? owner_nv : owner_mx)[slot] = key;
        (nv ? stamp_nv : stamp_mx)[slot] = 1;
        E.htabA[key] = dst;
        E.htabB[key] = dst + ex_partA(l);
    }
    CK(cudaMemcpy(E.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.owner_nv, owner_nv.data(), owner_nv.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.owner_mx, owner_mx.data(), owner_mx.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.stamp_nv, stamp_nv.data(), stamp_nv.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.stamp_mx, stamp_mx.data(), stamp_mx.size() * sizeof(unsigned), cudaMemcpyHostToDevice));
    const unsigned clock = 1;
    CK(cudaMemcpy(E.clock, &clock, sizeof(clock), cudaMemcpyHostToDevice));
    CK(cudaMemset(E.nwant_nv, 0, sizeof(int)));
    CK(cudaMemset(E.nwant_mx, 0, sizeof(int)));
    CK(cudaMemset(E.npend_nv, 0, sizeof(int)));
    CK(cudaMemset(E.npend_mx, 0, sizeof(int)));
    CK(cudaMemcpy(E.tabA, E.htabA.data(), E.htabA.size() * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.tabB, E.htabB.data(), E.htabB.size() * sizeof(void*), cudaMemcpyHostToDevice));
    E.mx_target = target_mx;
    E.nv_core_prefix = false;
    std::fprintf(stderr, "INK2_PLACEMENT_APPLIED bytes=%zu nv_slots=%d mx_slots=%d file=%s\n", target_bytes,
                 E.nslot_nv, E.nslot_mx, path.c_str());
}

struct PoolShrinkPlan {
    int drop_nv = 0;
    int drop_mx = 0;
    bool fits = true;
};
PoolShrinkPlan pool_shrink_plan(double bytes) {
    PoolShrinkPlan p;
    if (bytes <= 0) return p;
    double deficit = bytes + 4.0 * g_vmm.gran;
    for (bool nv : {false, true}) {
        const int ns = nv ? E.nslot_nv : E.nslot_mx;
        if (!ns) continue;
        const size_t eb = nv ? ex_bytes(0) : MX_BYTES;
        const int floor = FETCH_MAX;
        const int drop = std::min(ns - floor, (int) std::ceil(deficit / eb));
        if (nv) p.drop_nv = drop;
        else p.drop_mx = drop;
        deficit -= (double) drop * eb;
    }
    p.fits = deficit <= 0;
    return p;
}
// release outer MXFP8 slots first to preserve the loop-layer NVFP4 pool
void pools_release(double bytes, const char* what) {
    const PoolShrinkPlan p = pool_shrink_plan(bytes);
    if (!p.fits) {
        std::fprintf(stderr, "%s would violate expert pool floors (NVFP4 %d, MXFP8 %d)\n", what,
                     FETCH_MAX, FETCH_MAX);
        std::exit(1);
    }
    if (p.drop_mx) pool_resize(false, E.nslot_mx - p.drop_mx);
    if (p.drop_nv) pool_resize(true, E.nslot_nv - p.drop_nv);
}
// the pools take what is free beyond the margin: first the configured MXFP8 share, then NVFP4
void pools_fill(bool refill = true) {
    if (!E.offload || !E.grow) return;
    const int old_nv = E.nslot_nv, old_mx = E.nslot_mx;
    const size_t keep = vram_keep() + 4 * g_vmm.gran;
    const size_t fr0 = vram_free();
    if (!g_is_gguf && fr0 > keep) {
        const size_t cur_budget = (size_t) E.nslot_nv * ex_bytes(0) + (size_t) E.nslot_mx * MX_BYTES + (fr0 - keep);
        E.mx_target = mx_slots_for_budget(cur_budget);
    }
    if (E.nslot_mx < E.mx_target && E.vpool_mx.reserved) {
        const size_t fr = vram_free();
        if (fr > keep) {
            const int cap = std::min(E.mx_target, (int) (E.vpool_mx.reserved / MX_BYTES));
            const int add = std::min(cap - E.nslot_mx, (int) ((fr - keep) / MX_BYTES));
            if (add > 0) pool_resize(false, E.nslot_mx + add);
        }
    }
    const size_t fr = vram_free();
    if (fr > keep) {
        const int cap = (int) (E.vpool_nv.reserved / ex_bytes(0));
        const int add = std::min(cap - E.nslot_nv, (int) ((fr - keep) / ex_bytes(0)));
        if (add > 0) pool_resize(true, E.nslot_nv + add);
    }
    if (refill && (E.nslot_nv > old_nv || E.nslot_mx > old_mx)) {
        std::fprintf(stderr, "pools: %d NVFP4 + %d MXFP8 slots (%.2f GiB)\n", E.nslot_nv, E.nslot_mx,
                     (E.nslot_nv * (double) ex_bytes(0) + E.nslot_mx * (double) MX_BYTES) / 1073741824.0);
        refill_lazy_pool();
    }
}
size_t slide_bytes(int cap) {
    size_t bytes = 0;
    for (const Slot& S : E.S) if (!S.full)
        for (int a = 0; a < 4; ++a) bytes += (size_t) cap * kv_cell_bytes(a);
    return bytes;
}
void slide_capacity(int cap, int last_pos) {
    if (!E.grow || !E.offload) return;
    int old_cap = -1;
    for (const Slot& S : E.S) if (!S.full) { old_cap = S.cap; break; }
    if (old_cap < 0 || old_cap == cap) return;
    CK(cudaDeviceSynchronize());
    const size_t old_bytes = slide_bytes(old_cap), new_bytes = slide_bytes(cap);
    if (new_bytes > old_bytes) {
        const size_t add = new_bytes - old_bytes, keep = vram_keep(), slack = (size_t) 256 << 20;
        const size_t fr = vram_free();
        if (fr < add + keep + slack) pools_release((double) (add + keep + slack - fr), "the sliding K/V rings");
        vmm_drain_cached();
        size_t actual_free = 0, total = 0;
        CK(cudaMemGetInfo(&actual_free, &total));
        if (actual_free < add + keep) {
            std::fprintf(stderr, "sliding K/V: need %zu MiB, have %zu MiB free after pool release\n",
                         (add + keep) >> 20, actual_free >> 20);
            std::exit(1);
        }
        std::fprintf(stderr, "sliding K/V: reserve %zu MiB, %zu MiB CUDA free\n", add >> 20, actual_free >> 20);
    }
    invalidate_engine_graphs();
    struct Old { void* ptr; size_t bytes; };
    std::vector<Old> old;
    old.reserve((size_t) (NCALLS * 4));
    const int rows = std::min(WINDOW, std::max(0, last_pos + 1));
    for (Slot& S : E.S) if (!S.full) {
        void** arr[4] = {&S.K, &S.V, (void**) &S.ksc, (void**) &S.vsc};
        for (int a = 0; a < 4; ++a) {
            const size_t b = kv_cell_bytes(a);
            if (!b) continue;
            uint8_t* src = (uint8_t*) *arr[a];
            const size_t bytes = (size_t) cap * b;
            // release cached VMM pages only incrementally if needed so pools_fill() reuses the rest
            uint8_t* dst = nullptr;
            if (new_bytes < old_bytes) {
                while (cudaMalloc(&dst, bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (g_vmm_cached.empty()) {
                        dst = (uint8_t*) dalloc(bytes);
                        break;
                    }
                    if (g_vmm.release(g_vmm_cached.back()) != CUDA_SUCCESS) {
                        std::fprintf(stderr, "cuMemRelease of cached allocation failed\n");
                        std::exit(1);
                    }
                    g_vmm_cached.pop_back();
                    g_vmm_cached_bytes -= g_vmm.gran;
                    g_vram -= g_vmm.gran;
                }
                if (dst) { CK(cudaMemset(dst, 0, bytes)); g_vram += bytes; }
            } else {
                dst = (uint8_t*) dalloc(bytes);
            }
            if (rows) k_repack_ring<<<(unsigned) ((b * rows + 255) / 256), 256>>>(src, dst, b, old_cap, cap, last_pos, rows);
            old.push_back({src, (size_t) old_cap * b});
            *arr[a] = dst;
        }
        S.cap = cap;
    }
    CK(cudaDeviceSynchronize());
    for (const Old& x : old) { CK(cudaFree(x.ptr)); g_vram -= x.bytes; }
    sess_rebind();
    g_slide_compact = cap == WINDOW + (g_spec_batch ? SMALL_T : 0);
    std::fprintf(stderr, "sliding K/V: %d -> %d cells, %.1f MiB %s\n", old_cap, cap,
                 std::abs((double) new_bytes - (double) old_bytes) / 1048576.0, g_slide_compact ? "released" : "restored");
}
void slide_compact() {
    if (!g_slide_compact && E.offload && E.grow && PF_RING_EXTRA > 0) slide_capacity(WINDOW + (g_spec_batch ? SMALL_T : 0), g_slide_last_pos);
}
void slide_expand(int last_pos, int req_extra = -1) {
    if (!E.grow || !E.offload || PF_RING_EXTRA <= 0) return;
    const int target_extra = req_extra > 0 ? std::min(PF_RING_EXTRA, req_extra) : PF_RING_EXTRA;
    const int target = WINDOW + target_extra;
    int cur_cap = -1;
    for (const Slot& S : E.S) if (!S.full) { cur_cap = S.cap; break; }
    if (g_slide_compact || (cur_cap > 0 && cur_cap < target)) slide_capacity(target, last_pos);
}
// the full slots hold `need` cells (grown in --kv-grow-step steps, from the expert pools when VRAM is short)
void kv_fit(int need) {
    if (!E.grow || need <= E.kv_cells) return;
    const int nc = std::min(E.ctx, (need + E.grow_step - 1) / E.grow_step * E.grow_step);
    CK(cudaDeviceSynchronize());
    const size_t add = kv_mapped_for(nc) - kv_mapped_for(E.kv_cells), keep = vram_keep(), fr = vram_free();
    if (fr < add + keep && E.offload) pools_release((double) (add + keep - fr), "the K/V");
    for (size_t i = 0; i < g_kvr.size(); ++i)
        if (!g_kvr[i].map_to((size_t) nc * g_kvr_bpc[i])) { std::fprintf(stderr, "--kv-grow: out of VRAM at %d cells\n", nc); std::exit(1); }
    E.kv_cells = nc;
    std::fprintf(stderr, "kv-grow: %d cells (%.2f GiB K/V), expert slots %d + %d\n", nc, kv_mapped_for(nc) / 1073741824.0,
                 E.nslot_nv, E.nslot_mx);
}
// a request that needs only `need` cells: the rest of the mapped K/V back to the pools
void kv_trim(int need) {
    if (!E.grow) return;
    const int nc = std::min(E.ctx, std::max(E.grow_step, (need + E.grow_step - 1) / E.grow_step * E.grow_step));
    if (E.kv_cells <= nc + E.grow_step) return;
    CK(cudaDeviceSynchronize());
    for (size_t i = 0; i < g_kvr.size(); ++i) g_kvr[i].unmap_to((size_t) nc * g_kvr_bpc[i]);
    E.kv_cells = nc;
    pools_fill();
    std::fprintf(stderr, "kv-grow: back to %d cells, expert slots %d + %d\n", nc, E.nslot_nv, E.nslot_mx);
}

bool lat_direct_slot(int slot);
size_t lat_slot_cell_bytes(int slot, int a);
void lat_alloc_decode(int nc);
void lat_alloc_prefill_vmm(size_t T);
void lat_decode_attn(int slot, const Layer& Y, Slot& S, float* P, int nch);
bool cisa_slot_enabled(int slot);
bool cisa_covers_all_visits();
int cisa_min_nch();
void cisa_alloc_decode(int ctx);
void cisa_alloc_prefill_vmm(size_t T);
void cisa_decode_raw(int slot, const Layer& Y, Slot& S, float* P);
void cisa_decode_lat(int slot, const Layer& Y, Slot& S, float* P);

void alloc_state() {
    if (E.grow) {
        g_kvr.reserve(4 * NCALLS + 8);   // VRange addresses are handed out: no reallocation
        g_kvr_bpc.reserve(4 * NCALLS + 8);
    }
    CK(cudaMemcpyToSymbol(c_kvm, &E.kvm, sizeof(int)));
    E.nchunk_full = (E.ctx + CHUNK - 1) / CHUNK;
    for (int s = 0; s < NCALLS; ++s) {
        const int l = s < NL ? s : LOOP_BEGIN + (s - NL) % NLOOP;
        Slot& S = E.S[s];
        S.full = full_layer(l);
        S.cap = S.full ? E.ctx : WINDOW + PF_RING_EXTRA;
        void** arr[4] = {&S.K, &S.V, (void**) &S.ksc, (void**) &S.vsc};
        for (int a = 0; a < 4; ++a) {
            const size_t b = lat_slot_cell_bytes(s, a);
            if (!b) continue;
            if (E.grow && S.full) {
                g_kvr.emplace_back();
                VRange& r = g_kvr.back();
                r.init((size_t) S.cap * b);
                g_kvr_bpc.push_back(b);
                *arr[a] = r.ptr();
            } else {
                *arr[a] = dalloc((size_t) S.cap * b);
            }
        }
        S.khist = dfloats(HR * KVD);
        S.vhist = dfloats(HR * KVD);
        S.ahist = dfloats(HR * H);
        S.mhist = dfloats(HR * H);
    }
    if (E.grow) {
        E.kv_cells = std::min(E.ctx, E.grow_step);
        for (size_t i = 0; i < g_kvr.size(); ++i)
            if (!g_kvr[i].map_to((size_t) E.kv_cells * g_kvr_bpc[i])) { std::fprintf(stderr, "--kv-grow: no VRAM for %d cells\n", E.kv_cells); std::exit(1); }
    }
    E.d_pos = (int*) dalloc(8);
    E.h = dfloats(H); E.out = dfloats(H); E.Bbuf = dfloats(8 * H); E.preB = dfloats(8 * H); E.pre_h = dfloats(H);
    E.prev_stack = dfloats(8 * H); E.msg_batch = dfloats(NLOOP * 4 * H); E.a = dfloats(3 * H);
    for (auto& t : E.t) t = dfloats(H);
    E.xq = dfloats(H); E.xk = dfloats(H); E.xv = dfloats(H);
    E.q = dfloats(QD); E.k = dfloats(KVD); E.v = dfloats(KVD); E.kc = dfloats(KVD); E.vc = dfloats(KVD); E.dw = dfloats(64);
    E.rs = dfloats(NQ * DREL); E.rel = dfloats(NQ * EXTENT); E.sink = dfloats(NQ); E.gate = dfloats(QD);
    E.att = dfloats(QD); E.attn_out = dfloats(H); E.att2 = dfloats(H); E.r = dfloats(H);
    E.m = dfloats(H); E.mn = dfloats(H); E.cat = dfloats(3 * 2 * H); E.gdown = dfloats(3 * GATE_RANK); E.gf = dfloats(H);
    E.gg = dfloats(H); E.rl = dfloats(NE); E.wts = dfloats(TOPK); E.ids = (int*) dalloc(TOPK * 4);
    E.gu = dfloats((size_t) TOPK * 2 * FF); E.act = dfloats((size_t) TOPK * FF); E.ey = dfloats((size_t) TOPK * H);
    E.moe = dfloats(H); E.y2 = dfloats(H); E.logits = dfloats(VOCAB_ROWS); E.emb_in = dfloats(H); E.pout = dfloats(OFF_K + 2 * (KVD + NKV * KC)); E.gfg = dfloats(3 * 2 * H);
    E.d_argmax = (int*) dalloc(4);
    CK(cudaHostAlloc((void**) &E.h_emb, (size_t) H * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_pos, 8, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_argmax, 4, cudaHostAllocDefault));
    E.am_v = dfloats(256);
    E.am_i = (int*) dalloc(256 * 4);
    const int sparse_splits = cisa_min_nch();
    const int dense_splits = cisa_covers_all_visits() && sparse_splits ? 0 : E.nchunk_full;
    const int nc = std::max({E.nchunk_slide, sparse_splits, dense_splits});
    E.pm = dfloats((size_t) NQ * nc); E.pl = dfloats((size_t) NQ * nc); E.po = dfloats((size_t) NQ * nc * HD);
    lat_alloc_decode(nc);
    cisa_alloc_decode(E.ctx);
}

// ---------------------------------------------------------------------------------------------------------------------
// The forward pass (device pointers; the block-state count is static per call, kept on the host)

bool draft_gemv_dispatch(const DMat& W, int first, int n, const float* X, int ldx, float* Y, int ldy, int T);
void gemv(const DMat& W, const float* x, float* y, int rows = -1, int first = 0, bool softcap = false) {   // rows [first, first + rows)
    const int n = rows < 0 ? W.n - first : rows;
    if (draft_gemv_dispatch(W, first, n, x, W.k, y, n, 1)) {
        if (softcap) k_softcap<<<(n + 255) / 256, 256>>>(y, n, LOGIT_CAP);
        return;
    }
    // small N (k / v projections: 1024 rows, wo: 2304) gave 32-72 blocks for 82 SMs at R = 4 (420-670 GB/s): fewer rows
    // per warp there, more blocks; per-row arithmetic is the same whatever R (bit-identical)
    int R = g_rpw;
    while (R > 1 && (n + 8 * R - 1) / (8 * R) < g_gemv_min_blocks) R /= 2;
    const unsigned g = (unsigned) ((n + 8 * R - 1) / (8 * R));
    const size_t sm = (size_t) W.k * 4;
    if (W.q) {
        const int8_t* wq = W.q + (size_t) first * W.k;
        const __half* ws = W.qs + (size_t) first * (W.k / 32);
        switch (R) {
        case 1: k_gemv_q8<1><<<g, 256, sm>>>(wq, ws, x, y, n, W.k); break;
        case 2: k_gemv_q8<2><<<g, 256, sm>>>(wq, ws, x, y, n, W.k); break;
        case 8: k_gemv_q8<8><<<g, 256, sm>>>(wq, ws, x, y, n, W.k); break;
        default: k_gemv_q8<4><<<g, 256, sm>>>(wq, ws, x, y, n, W.k);
        }
        if (softcap) k_softcap<<<(n + 255) / 256, 256>>>(y, n, LOGIT_CAP);
        return;
    }
    const uint16_t* w = W.d + (size_t) first * W.k;
    const int blk = (n <= 4096 && R == 4 && g_gemv_min_blocks <= 64) ? 128 : 256;
    const int wp_blk = blk / 32;
    const unsigned bg = (unsigned) ((n + wp_blk * R - 1) / (wp_blk * R));
    if (softcap) {
        switch (R) {
        case 1: k_gemv_bf16<1, true><<<bg, blk>>>(w, x, y, n, W.k); break;
        case 2: k_gemv_bf16<2, true><<<bg, blk>>>(w, x, y, n, W.k); break;
        case 8: k_gemv_bf16<8, true><<<bg, blk>>>(w, x, y, n, W.k); break;
        default: k_gemv_bf16<4, true><<<bg, blk>>>(w, x, y, n, W.k);
        }
    } else {
        switch (R) {
        case 1: k_gemv_bf16<1><<<bg, blk>>>(w, x, y, n, W.k); break;
        case 2: k_gemv_bf16<2><<<bg, blk>>>(w, x, y, n, W.k); break;
        case 8: k_gemv_bf16<8><<<bg, blk>>>(w, x, y, n, W.k); break;
        default: k_gemv_bf16<4><<<bg, blk>>>(w, x, y, n, W.k);
        }
    }
}
void rms(const float* x, const float* w, float* y, int n = H, float* y2 = nullptr) { k_rms<<<1, 512>>>(x, w, y, n, y2); }
void copy(float* dst, const float* src, size_t n) { CK(cudaMemcpyAsync(dst, src, n * 4, cudaMemcpyDeviceToDevice)); }

// Inkling2LoopMessageGate, then rms(.) * nw into yn (every gated stream is normalized next)
// n (<= 3) independent gates in one launch per stage
void message_gates(int n, const Gate* const g[], const float* const x[], const float* const m[], float* const y[],
                   const float* const nw[], float* const yn[]) {
    GateArgs a{};
    for (int j = 0; j < n; ++j) {
        a.down[j] = g[j]->down.d; a.fg[j] = g[j]->fg.d; a.x[j] = x[j]; a.m[j] = m[j]; a.y[j] = y[j]; a.nw[j] = nw[j];
        a.yn[j] = yn[j];
    }
    k_rms2<<<dim3(2, n), 512>>>(a, E.cat);
    k_gate_down<<<dim3(GATE_RANK, n), 256>>>(a, E.cat, E.gdown, g[0]->down.k);
    const int N = g[0]->fg.n, K = g[0]->fg.k;   // as gemv(): R halved while the grid is short
    if (K == GATE_RANK) {
        k_gemv_bf16_gate_k64<4><<<dim3((unsigned) ((N + 63) / 64), n), 128>>>(a, E.gdown, E.gfg, N);
    } else {
        int R = g_rpw;
        while (R > 1 && (N + 8 * R - 1) / (8 * R) < g_gemv_min_blocks) R /= 2;
        const dim3 grid((unsigned) ((N + 8 * R - 1) / (8 * R)), n);
        switch (R) {
        case 1: k_gemv_bf16_gate<1><<<grid, 256>>>(a, E.gdown, E.gfg, N, K); break;
        case 2: k_gemv_bf16_gate<2><<<grid, 256>>>(a, E.gdown, E.gfg, N, K); break;
        case 8: k_gemv_bf16_gate<8><<<grid, 256>>>(a, E.gdown, E.gfg, N, K); break;
        default: k_gemv_bf16_gate<4><<<grid, 256>>>(a, E.gdown, E.gfg, N, K);
        }
    }
    k_gate_mix_rms<<<n, 512>>>(a, E.gfg);
}

// attnres dispatch on (S, NQ)
void attnres(const float* stack, int S, const float* queries, int nq, float* out, const float* nw0 = nullptr,
             const float* nw1 = nullptr, const float* nw2 = nullptr, float* outn = nullptr, int T = 1) {
    const size_t ss = (size_t) T * H;   // T tokens: entries [S][T][H]
#define AR_CASE(SS, QQ) if (S == SS && nq == QQ) { k_attnres<SS, QQ><<<T, AR_T>>>(stack, ss, queries, out, nw0, nw1, nw2, outn); return; }
    AR_CASE(1, 1) AR_CASE(2, 1) AR_CASE(3, 1) AR_CASE(4, 1) AR_CASE(5, 1) AR_CASE(6, 1)
    AR_CASE(2, 3) AR_CASE(3, 3) AR_CASE(4, 3) AR_CASE(5, 3)
    AR_CASE(2, 4) AR_CASE(3, 4)
#undef AR_CASE
    std::fprintf(stderr, "attnres: no kernel for S=%d nq=%d\n", S, nq);
    std::exit(1);
}
void attnres_groups(const float* stack, int S, const float* queries, int groups, float* out, int T = 1) {
    const size_t ss = (size_t) T * H;
#define AR_GROUP_CASE(SS) if (S == SS) { k_attnres<SS, 4, true><<<dim3(T, groups), AR_T>>>(stack, ss, queries, out, nullptr, nullptr, nullptr, nullptr); return; }
    AR_GROUP_CASE(1) AR_GROUP_CASE(2) AR_GROUP_CASE(3) AR_GROUP_CASE(4) AR_GROUP_CASE(5) AR_GROUP_CASE(6)
#undef AR_GROUP_CASE
    std::fprintf(stderr, "attnres groups: no kernel for S=%d groups=%d\n", S, groups);
    std::exit(1);
}

void attention(const Layer& Y, Slot& S, const float* xq, const float* xk, const float* xv) {
    float* P = E.pout;
    if (xq == xk && xk == xv) {
        gemv(Y.proj, xq, P);
    } else {
        const int N = Y.off_v + Y.n_v, K = Y.proj.k;   // one launch, three inputs (rows: q.. | k | v)
        int R = g_rpw;
        while (R > 1 && ((N + 8 * R - 1) / (8 * R) < g_gemv_min_blocks || Y.off_k % R || Y.off_v % R)) R /= 2;
        const unsigned g = (unsigned) ((N + 8 * R - 1) / (8 * R));
        const size_t sm = (size_t) 3 * K * 4;
        if (Y.proj.q) {
            switch (R) {
            case 1: k_gemv_q8_qkv<1><<<g, 256, sm>>>(Y.proj.q, Y.proj.qs, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
            case 2: k_gemv_q8_qkv<2><<<g, 256, sm>>>(Y.proj.q, Y.proj.qs, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
            case 8: k_gemv_q8_qkv<8><<<g, 256, sm>>>(Y.proj.q, Y.proj.qs, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
            default: k_gemv_q8_qkv<4><<<g, 256, sm>>>(Y.proj.q, Y.proj.qs, xq, xk, xv, Y.off_k, Y.off_v, P, N, K);
            }
        } else switch (R) {
        case 1: k_gemv_bf16_qkv<1><<<g, 256>>>(Y.proj.d, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
        case 2: k_gemv_bf16_qkv<2><<<g, 256>>>(Y.proj.d, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
        case 8: k_gemv_bf16_qkv<8><<<g, 256>>>(Y.proj.d, xq, xk, xv, Y.off_k, Y.off_v, P, N, K); break;
        default: k_gemv_bf16_qkv<4><<<g, 256>>>(Y.proj.d, xq, xk, xv, Y.off_k, Y.off_v, P, N, K);
        }
    }
    float *q = P, *k = P + Y.off_k, *v = P + Y.off_v;
    float *rs = P + OFF_REL, *sink = P + OFF_SINK, *gate = P + OFF_GATE;
    if (Y.full && cisa_slot_enabled(g_slot)) {
        if (lat_direct_slot(g_slot)) cisa_decode_lat(g_slot, Y, S, P);
        else cisa_decode_raw(g_slot, Y, S, P);
        gemv(Y.wo, E.att, E.attn_out);
        return;
    }
    if (Y.full && lat_direct_slot(g_slot)) {
        lat_decode_attn(g_slot, Y, S, P, E.nchunk_full);
        gemv(Y.wo, E.att, E.attn_out);
        return;
    }
    static_assert(HD == 128, "k_attn_prep: 128-thread blocks for q heads, rs heads and k / v groups");
    if (Y.full)
        k_attn_prep<true><<<2 * NQ + NKV, 128>>>(q, Y.q_scale, rs, Y.rel_scale, Y.rel_proj, E.rel, 1, k, v, S.khist, S.vhist,
                                                Y.k_static, Y.v_static, S.K, S.V, S.ksc, S.vsc, S.cap, E.d_pos);
    else
        k_attn_prep<false><<<2 * NQ + NKV, 128>>>(q, Y.q_scale, rs, Y.rel_scale, Y.rel_proj, E.rel, 0, k, v, S.khist,
                                                 S.vhist, Y.k_conv, Y.v_conv, S.K, S.V, S.ksc, S.vsc, S.cap, E.d_pos);
    const int nch = S.full ? E.nchunk_full : E.nchunk_slide;
    if (S.full)
        k_attn_partial_gqa<CHUNK><<<dim3(NKV, nch), 128>>>(q, S.K, S.V, S.ksc, S.vsc, E.rel, S.cap, 0, E.d_pos, E.pm, E.pl, E.po);
    else
        k_attn_partial_gqa<CHUNK_SLIDE><<<dim3(NKV, nch), 128>>>(q, S.K, S.V, S.ksc, S.vsc, E.rel, S.cap, WINDOW, E.d_pos, E.pm, E.pl, E.po);
    k_attn_merge<><<<NQ, HD>>>(E.pm, E.pl, E.po, nch, sink, gate, E.att);
    gemv(Y.wo, E.att, E.attn_out);
}

int g_split_fetch = 2;   // 0 off, 1 whole-expert overlap, 2 partA/partB staged overlap
int g_fetch_blocks = 8;
bool g_fetch_blocks_override = false;
extern bool g_place_freq;
// offload: make layer l's experts ids[0..n) resident (plan + fetch, device side, graph-capturable)
void expert_cache(int l, const int* ids, int n, int split_mode = 0, unsigned long long* stats = nullptr, uint8_t* verify_hit = nullptr,
                  VerifyExpertPlan plan = {}, int* rows = nullptr, int* slot = nullptr) {
    const bool nv = ex_nv(l);
    const bool fetch = E.gpu_fetch_active && E.fetch_layer[l] && E.xsrc_d != nullptr;
    CacheArgs c{};
    c.slot_of = E.slot_of;
    c.owner = nv ? E.owner_nv : E.owner_mx;
    c.stamp = nv ? E.stamp_nv : E.stamp_mx;
    c.clock = E.clock;
    c.nslot = nv ? E.nslot_nv : E.nslot_mx;
    c.tabA = E.tabA; c.tabB = E.tabB;
    c.pool = nv ? E.pool_nv : E.pool_mx;
    c.eb = ex_bytes(l); c.partA = ex_partA(l);
    c.fetch_ok = fetch ? E.fetch_ok_d : nullptr;
    c.fetch_stats = fetch ? E.fetch_stats : nullptr;
    c.host = E.xsrc_d + (size_t) l * NE;
    c.fsrc = E.fsrc; c.fdst = E.fdst; c.nfetch = E.nfetch; c.fbytes = E.fbytes;
    c.cnt = E.cnt;
    c.hit_ids = split_mode && !verify_hit ? E.hit_ids : nullptr;
    c.miss_ids = split_mode && !verify_hit ? E.miss_ids : nullptr;
    c.verify_hit = verify_hit;
    c.lfu = g_place_freq ? 1 : 0;
    c.slot_min = (nv && E.nv_core_prefix && c.nslot > LOOP_NV_SLOTS) ? LOOP_NV_SLOTS : 0;
    if (E.oracle_ready) {
        c.pf_pin = nv ? E.pf_pin_nv : E.pf_pin_mx;
        c.cur_gen = E.pf_gen_d;
        c.is_pre_layer = (l < LOOP_BEGIN) ? 1 : 0;
        c.local_li = (l < LOOP_BEGIN) ? l : (l - LOOP_END);
        c.oracle_bonus = E.oracle_bonus_d;
        c.oracle_stats = E.oracle_stats_d;
    }
    c.verify_stats = stats;
    c.demand_by_layer = E.audit_demand;
    if (plan.jobs) {
        c.verify_plan = plan;
        c.verify_rows = rows;
        c.verify_slot = slot;
        k_cache_plan<true, true><<<1, 1024>>>(l, ids, n, c);
    } else if (verify_hit) k_cache_plan<true><<<1, 1024>>>(l, ids, n, c);
    else k_cache_plan<><<<1, 1024>>>(l, ids, n, c);
    if (split_mode && E.fetch_stream) {
        const int blocks = plan.jobs && n == 4 * TOPK && !g_fetch_blocks_override ? 2 : g_fetch_blocks;
        const dim3 grid(blocks, std::min(n, FETCH_MAX));
        CK(cudaEventRecord(E.ev_fetch_start, cudaStreamPerThread));
        CK(cudaStreamWaitEvent(E.fetch_stream, E.ev_fetch_start, 0));
        if (split_mode >= 2 && (c.partA & 15) == 0 && ((c.eb - c.partA) & 15) == 0) {
            k_fetch<<<grid, 256, 0, E.fetch_stream>>>(
                E.fsrc, E.fdst, E.nfetch, c.partA, 0);
            CK(cudaEventRecord(E.ev_fetch_partA, E.fetch_stream));
            k_fetch<<<grid, 256, 0, E.fetch_stream>>>(
                E.fsrc, E.fdst, E.nfetch, c.eb - c.partA, c.partA);
        } else {
            k_fetch<<<grid, 256, 0, E.fetch_stream>>>(
                E.fsrc, E.fdst, E.nfetch, c.eb, 0);
        }
        CK(cudaEventRecord(E.ev_fetch_done, E.fetch_stream));
    } else {
        k_fetch<<<dim3(FETCH_BLOCKS, std::min(n, FETCH_MAX)), 256>>>(E.fsrc, E.fdst, E.nfetch, c.eb, 0);
    }
}

// ---- CPU experts (--cpu-threads).  A decode visit: k_cache_cpu stamps the resident experts, hands the others to the
// CPU (one bell per node: jobs, x, ring = sequence number) and notes them as wanted; the GEMVs skip them (null table entries);
// k_cpu_wait waits for every node's ack and copies the CPU outputs into ey.  At the end of a token k_promote_commit
// makes the experts copied during this token resident, then k_promote_plan promotes up to PROMOTE_NV / PROMOTE_MX
// wanted experts (victims unmapped at once, so nothing reads them while the next token copies into them).
// Placement (INK2_PLACE=freq, default): a count per (layer, expert), +1 per routed use (each loop pass counts), times
// INK2_DECAY (0.97) per token; the token's misses are taken most counted first, each against the resident expert of
// the pool with the lowest count, and only if it beats it by INK2_GAIN (1.0).  Replay of the corpus routing at 8 GiB
// (place/simeng.py): 2.25 -> 1.42 CPU experts per visit, 14.7 -> 8.6 promotions per token; a route-aware cache with
// a per-token decay, its victims from the whole pool (experts of a pool are all one size).  INK2_PLACE=lru: the
// least recently used slot, misses in visit order (the previous policy).
// PCIe share (INK2_PCIE=0: off): k_cache_cpu moves a visit's misses one by one, the busiest node's lowest-ranked
// first, from the CPU to a GPU staging slot over PCIe while that shortens the visit (each node's us per job measured
// by its pool, one copy's us measured at start, plus INK2_PCIE_MARGIN us for the GPU side: 120, from a sweep of
// 0 / 60 / 120 / 200); k_cpu_wait takes them out of the tables.  q1 chat at 8 GiB, one node: 4 threads 37.2 -> 40.6
// tok/s, 8 threads 52.4 -> 52.8; the 2 x 22-thread box 66.4 -> 65-66 (it rarely fires there).
constexpr int WANT_MAX = 64, PMAX = 32;
bool g_place_freq = true;
float g_decay = 0.96f, g_gain = 1.0f;
int g_bg_blocks = 4;   // INK2_BG_BLOCKS (12 GiB, q1 chat: 4 and 8 blocks 69.8 / 68.9 tok/s, 16: 65.8)
int g_promote_nv = 12, g_promote_mx = 3;   // per token (INK2_PROMOTE=nv,mx): ~54 + 25 MB of PCIe in the background
__global__ void k_cache_cpu(int l, const int* __restrict__ ids, const float* __restrict__ x, int* slot_of, unsigned* stamp,
                            unsigned* clock, int* want, int* nwant, Bells bells, int nodes, unsigned* seq, unsigned* cur,
                            float* cnt, SyncArgs sa, unsigned long long* decode_misses,
                            const uint8_t* __restrict__ fetch_ok) {
    __shared__ int nj;
    if (threadIdx.x == 0) {
        unsigned t = *clock;
        int n = 0, nw = *nwant, jk[TOPK], je[TOPK];
        for (int k = 0; k < TOPK; ++k) {
            const int e = ids[k], key = l * NE + e, sl = slot_of[key];
            if (fetch_ok && fetch_ok[key]) continue;   // GPU fetch owns this expert
            cnt[key] = fminf(4.0f, cnt[key] + 1.0f);
            if (sl >= 0) { stamp[sl] = ++t; continue; }
            jk[n] = k;
            je[n] = e;
            ++n;
            bool have = false;
            for (int i = 0; i < nw; ++i) have |= want[i] == key;
            if (!have && nw < WANT_MAX) want[nw++] = key;
        }
        if (decode_misses && n) decode_misses[l] += (unsigned long long) n;
        *clock = t;
        *nwant = nw;
        // PCIe share: while it shortens the visit, the busiest node's lowest-ranked miss is copied to a staging slot
        // and computed on the GPU instead: visit ~ max(node jobs x the node's us per job, copies x one copy's us)
        const bool nv = l < MXFP8_FIRST;
        const float tp = nv ? sa.us_nv : sa.us_mx;
        int ns = 0;
        if (tp > 0.0f && n) {
            const float u[2] = {bells.b[0]->us_job, nodes > 1 ? bells.b[1]->us_job : 0.0f};
            int c[2] = {0, 0};
            for (int j = 0; j < n; ++j) ++c[nodes > 1 ? sa.home[l * NE + je[j]] : 0];
            while (ns < SYNC_MAX) {
                const float t0 = c[0] * u[0], t1 = c[1] * u[1];
                const int m = t1 > t0 ? 1 : 0;
                if (!c[m]) break;
                const float now = fmaxf(fmaxf(t0, t1), ns ? ns * tp + sa.margin : 0.0f);
                const float after = fmaxf(fmaxf((c[m] - 1) * u[m], m ? t0 : t1), (ns + 1) * tp + sa.margin);
                if (after >= now) break;
                int j = n - 1;
                while ((nodes > 1 ? sa.home[l * NE + je[j]] : 0) != m) --j;
                const int key = l * NE + je[j];
                uint8_t* st = sa.stage + (size_t) ns * MX_BYTES;
                sa.fsrc[ns] = sa.xsrc[key];
                sa.fdst[ns] = st;
                sa.tabA[key] = st;
                sa.tabB[key] = st + (nv ? NV_A : MX_A);
                sa.keys[ns] = key;
                for (int i = j; i + 1 < n; ++i) { jk[i] = jk[i + 1]; je[i] = je[i + 1]; }
                --n;
                --c[m];
                ++ns;
            }
            *sa.fbytes += (unsigned long long) ns * (nv ? NV_BYTES : MX_BYTES);
        }
        *sa.nfetch = ns;
        for (int j = 0; j < n; ++j)
            for (int b = 0; b < nodes; ++b) {
                bells.b[b]->k[j] = jk[j];
                bells.b[b]->e[j] = je[j];
                bells.b[b]->count[j] = 1;
                bells.b[b]->row[j][0] = 0;
                bells.b[b]->slot[j][0] = jk[j];
            }
        nj = n;
    }
    __syncthreads();
    if (!nj) {
        if (threadIdx.x == 0) *cur = 0;
        return;
    }
    for (int b = 0; b < nodes; ++b)
        for (int i = threadIdx.x; i < H; i += blockDim.x) bells.b[b]->x[0][i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int b = 0; b < nodes; ++b) {
            bells.b[b]->layer = l;
            bells.b[b]->n = nj;
            bells.b[b]->t = 1;
        }
        __threadfence_system();
        const unsigned s = ++*seq;
        for (int b = 0; b < nodes; ++b) bells.b[b]->ring = s;
        __threadfence_system();
        *cur = s;
    }
}
// Queue each routed nonresident expert once, with all verification rows that select it.
__global__ void k_cache_cpu_batch(int l, int T, const int* __restrict__ ids, const int* __restrict__ slot,
                                  const float* __restrict__ x,
                                  const uint8_t* const* __restrict__ tab, Bells bells, int nodes, unsigned* seq,
                                  unsigned* cur, unsigned* miss_unique, unsigned* miss_rows) {
    __shared__ int nj, experts[ink2cpu::BELL_K], count[ink2cpu::BELL_K];
    __shared__ int rows[ink2cpu::BELL_K][ink2cpu::BELL_T], slots[ink2cpu::BELL_K][ink2cpu::BELL_T];
    if (threadIdx.x == 0) {
        int n = 0;
        for (int r = 0; r < T; ++r) {
            for (int k = 0; k < TOPK; ++k) {
                const int e = ids[(size_t) r * TOPK + k];
                if (tab[e]) continue;
                int j = 0;
                while (j < n && experts[j] != e) ++j;
                if (j == n) { experts[n] = e; count[n] = 0; ++n; }
                const int ri = count[j]++;
                rows[j][ri] = r;
                slots[j][ri] = slot[(size_t) r * TOPK + k];
            }
        }
        nj = n;
    }
    __syncthreads();
    if (!nj) {
        if (threadIdx.x == 0) *cur = 0;
        return;
    }
    if (threadIdx.x == 0) {
        int nr = 0;
        for (int j = 0; j < nj; ++j) nr += count[j];
        if (miss_unique) atomicAdd(miss_unique + l, (unsigned) nj);
        if (miss_rows) atomicAdd(miss_rows + l, (unsigned) nr);
    }
    for (int b = 0; b < nodes; ++b)
        for (int j = threadIdx.x; j < nj; j += blockDim.x) {
            bells.b[b]->e[j] = experts[j];
            bells.b[b]->count[j] = count[j];
            bells.b[b]->k[j] = slots[j][0];
            for (int ri = 0; ri < count[j]; ++ri) {
                bells.b[b]->row[j][ri] = rows[j][ri];
                bells.b[b]->slot[j][ri] = slots[j][ri];
            }
        }
    __syncthreads();
    for (int b = 0; b < nodes; ++b)
        for (int r = 0; r < T; ++r)
            for (int i = threadIdx.x; i < H; i += blockDim.x)
                bells.b[b]->x[r][i] = x[(size_t) r * H + i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int b = 0; b < nodes; ++b) {
            bells.b[b]->layer = l;
            bells.b[b]->n = nj;
            bells.b[b]->t = T;
        }
        __threadfence_system();
        const unsigned s = ++*seq;
        for (int b = 0; b < nodes; ++b) bells.b[b]->ring = s;
        __threadfence_system();
        *cur = s;
    }
}
// grid TOPK: block j copies job j's output, from the doorbell of the node holding its expert, once every node has acked
// (a stuck pool traps after ~4 s: an error, not a hang)
__global__ void k_cpu_wait(Bells bells, const uint8_t* __restrict__ home, const unsigned* cur, int nodes, float* ey,
                           SyncArgs sa, unsigned long long* wait_ticks, const int* d_pos, int slot, int ctx) {
    const volatile ink2cpu::InkBell* b0 = bells.b[0];
    const volatile ink2cpu::InkBell* b1 = bells.b[nodes > 1 ? 1 : 0];
    if (blockIdx.x == 0 && threadIdx.x == 0)   // the GEMVs are done: the PCIe share's experts leave the tables
        for (int i = 0; i < *sa.nfetch; ++i) sa.tabA[sa.keys[i]] = sa.tabB[sa.keys[i]] = nullptr;
    const unsigned s = *cur;
    if (!s) {
        if (wait_ticks && blockIdx.x == 0 && threadIdx.x == 0)
            wait_ticks[(size_t) slot * ctx + *d_pos] = 0;
        return;
    }
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const long long t0 = clock64();
        while (b0->ack[0] != s || (nodes > 1 && b1->ack[1] != s))
            if (clock64() - t0 > 8000000000ll) __trap();
        if (wait_ticks && blockIdx.x == 0)
            wait_ticks[(size_t) slot * ctx + *d_pos] = (unsigned long long) (clock64() - t0);
        ok = (int) blockIdx.x < b0->n;
    }
    __syncthreads();
    if (!ok) return;
    const int j = blockIdx.x;
    const int node = nodes > 1 ? home[b0->layer * NE + b0->e[j]] : 0;
    for (int ri = 0; ri < b0->count[j]; ++ri) {
        const int k = b0->slot[j][ri];
        const float4* src = reinterpret_cast<const float4*>(bells.b[node]->y[k]);
        float4* dst = reinterpret_cast<float4*>(ey + (size_t) k * H);
        for (int i = threadIdx.x; i < H / 4; i += blockDim.x) dst[i] = __ldcv(src + i);   // not through the caches
    }
}
struct PromoteArgs {
    int *slot_of, *owner;
    unsigned *stamp, *clock;
    int nslot;
    const uint8_t **tabA, **tabB;
    uint8_t* pool;
    size_t eb, partA;
    const uint8_t* const* xsrc;   // [NL * NE] device views
    int *want, *nwant, *pend, *npend;
    const uint8_t** fsrc;
    uint8_t** fdst;
    int* nfetch;
    unsigned long long* fbytes;
    int maxn;
    const float* cnt;   // [NL * NE] decayed use counts
    int freq;           // 1: victims by count, candidates by count, admission margin; 0: LRU, visit order
    float gain;
};
__global__ void k_promote_commit(PromoteArgs c) {
    if (threadIdx.x) return;
    unsigned t = *c.clock;
    for (int i = 0; i < *c.npend; ++i) {
        const int key = c.pend[i], v = c.pend[PMAX + i];
        c.owner[v] = key;
        c.slot_of[key] = v;
        c.stamp[v] = ++t;
        c.tabA[key] = c.pool + (size_t) v * c.eb;
        c.tabB[key] = c.pool + (size_t) v * c.eb + c.partA;
    }
    *c.clock = t;
    *c.npend = 0;
    *c.nfetch = 0;
}
__global__ void k_promote_plan(PromoteArgs c) {
    __shared__ unsigned long long wmin[32];
    __shared__ int n, np, stop;
    if (threadIdx.x == 0) {
        n = *c.nwant;
        np = 0;
        stop = c.maxn <= 0;
        if (c.freq)   // candidates most counted first (n <= WANT_MAX: insertion sort)
            for (int i = 1; i < n; ++i) {
                const int k = c.want[i];
                int j = i;
                for (; j > 0 && c.cnt[c.want[j - 1]] < c.cnt[k]; --j) c.want[j] = c.want[j - 1];
                c.want[j] = k;
            }
        else
            n = min(n, c.maxn);
    }
    __syncthreads();
    for (int m = 0; m < n && !stop; ++m) {
        // victim: the lowest (count or stamp, slot); an empty slot first, a slot in flight never
        unsigned long long best = ~0ull;
        for (int i = threadIdx.x; i < c.nslot; i += blockDim.x) {
            const int o = c.owner[i];
            if (o >= LOOP_BEGIN * NE && o < LOOP_END * NE) continue;   // loop core stays resident
            const unsigned key = c.stamp[i] == 0xffffffffu ? 0xffffffffu
                                 : !c.freq                 ? c.stamp[i]
                                 : o < 0                   ? 0u
                                                           : __float_as_uint(c.cnt[o]);   // counts >= 0: ordered as uints
            best = min(best, ((unsigned long long) key << 32) | (unsigned) i);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if ((threadIdx.x & 31) == 0) wmin[threadIdx.x / 32] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int) (blockDim.x / 32); ++w) best = min(best, wmin[w]);
            if (best == ~0ull) {
                stop = 1;
            } else {
                const int v = (int) (best & 0xffffffffu), key = c.want[m], old = c.owner[v];
                const bool admit = !c.freq || old < 0 || c.cnt[key] >= c.cnt[old] + c.gain;
                if (c.xsrc && c.xsrc[key] && c.slot_of[key] < 0 && c.stamp[v] != 0xffffffffu && admit) {   // (resident meanwhile: a prefill's cache)
                    if (old >= 0) { c.slot_of[old] = -1; c.tabA[old] = nullptr; c.tabB[old] = nullptr; }
                    c.owner[v] = -1;
                    c.stamp[v] = 0xffffffffu;   // in flight: never a victim before its commit
                    c.pend[np] = key;
                    c.pend[PMAX + np] = v;
                    c.fsrc[np] = c.xsrc[key];
                    c.fdst[np] = c.pool + (size_t) v * c.eb;
                    ++np;
                    stop = np >= c.maxn;
                } else if (!admit) {
                    stop = 1;   // the next candidates are counted less: none beats this victim either
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *c.npend = np;
        *c.nfetch = np;
        *c.fbytes += (unsigned long long) np * c.eb;
        *c.nwant = 0;
    }
}
__global__ void k_decay(float* cnt, int n, float f) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) cnt[i] *= f;
}
PromoteArgs promote_args(bool nv) {
    return {E.slot_of, nv ? E.owner_nv : E.owner_mx, nv ? E.stamp_nv : E.stamp_mx, E.clock, nv ? E.nslot_nv : E.nslot_mx,
            E.tabA, E.tabB, nv ? E.pool_nv : E.pool_mx, nv ? NV_BYTES : MX_BYTES, nv ? NV_A : MX_A, E.xsrc_d,
            nv ? E.want_nv : E.want_mx, nv ? E.nwant_nv : E.nwant_mx, nv ? E.pend_nv : E.pend_mx, nv ? E.npend_nv : E.npend_mx,
            nv ? E.psrc_nv : E.psrc_mx, nv ? E.pdst_nv : E.pdst_mx, nv ? E.pnf_nv : E.pnf_mx, E.fbytes,
            E.xsrc_d ? (nv ? (E.nslot_nv >= LOOP_NV_SLOTS + FETCH_MAX ? g_promote_nv : 0) : g_promote_mx) : 0,
            E.cnt, g_place_freq ? 1 : 0, g_gain};
}
// start of a decode token: the copies planned at the end of the previous one, on a side stream (few blocks: the
// token's own kernels keep the SMs)
// BG_BLOCKS blocks in all, one expert after the other: blocks waiting on PCIe reads hold SM slots, so few of them
__global__ void k_fetch_bg(const uint8_t* const* __restrict__ src_nv, uint8_t* const* __restrict__ dst_nv, const int* nnv,
                           const uint8_t* const* __restrict__ src_mx, uint8_t* const* __restrict__ dst_mx, const int* nmx) {
    const int a = *nnv, b = *nmx;
    for (int m = 0; m < a + b; ++m) {
        const bool nv = m < a;
        const uint4* src = reinterpret_cast<const uint4*>(nv ? src_nv[m] : src_mx[m - a]);
        uint4* dst = reinterpret_cast<uint4*>(nv ? dst_nv[m] : dst_mx[m - a]);
        const size_t n = (nv ? NV_BYTES : MX_BYTES) / 16, st = (size_t) gridDim.x * blockDim.x;
        size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
        for (; i + 3 * st < n; i += 4 * st) {
            const uint4 x0 = src[i], x1 = src[i + st], x2 = src[i + 2 * st], x3 = src[i + 3 * st];
            dst[i] = x0; dst[i + st] = x1; dst[i + 2 * st] = x2; dst[i + 3 * st] = x3;
        }
        for (; i < n; i += st) dst[i] = src[i];
    }
}
void promote_fork() {
    CK(cudaEventRecord(E.ev_fork, cudaStreamPerThread));
    CK(cudaStreamWaitEvent(E.side, E.ev_fork, 0));
    k_fetch_bg<<<g_bg_blocks, 256, 0, E.side>>>(E.psrc_nv, E.pdst_nv, E.pnf_nv, E.psrc_mx, E.pdst_mx, E.pnf_mx);
    CK(cudaEventRecord(E.ev_join, E.side));
}
// --kv-grow shrinking a pool: the promotions planned at the end of the last token are dropped (resizes run between
// tokens with the device idle: their copies have not started), their slots empty again; later misses want them again
__global__ void k_promote_cancel(const int* pend, int* npend, int* pnf, unsigned* stamp) {
    if (threadIdx.x) return;
    for (int i = 0; i < *npend; ++i) stamp[pend[PMAX + i]] = 0;
    *npend = 0;
    *pnf = 0;
}
void promote_cancel() {
    k_promote_cancel<<<1, 32>>>(E.pend_nv, E.npend_nv, E.pnf_nv, E.stamp_nv);
    k_promote_cancel<<<1, 32>>>(E.pend_mx, E.npend_mx, E.pnf_mx, E.stamp_mx);
}
// end of a decode token: join the copies, commit them, plan the next ones
void promote_join() {
    CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_join, 0));
    for (int nv = 1; nv >= 0; --nv) {
        k_promote_commit<<<1, 32>>>(promote_args(nv));
        k_promote_plan<<<1, 1024>>>(promote_args(nv));
    }
}
void expert_cpu_ring(int l, const float* x) {
    const bool nv = l < MXFP8_FIRST;
    k_cache_cpu<<<1, 256>>>(l, E.ids, x, E.slot_of, nv ? E.stamp_nv : E.stamp_mx, E.clock, nv ? E.want_nv : E.want_mx,
                            nv ? E.nwant_nv : E.nwant_mx, E.bell_d, E.cpu_nodes, E.d_seq, E.d_cur, E.cnt, E.sync, E.decode_misses,
                            E.fetch_ok_d);
    if (E.sync.us_nv > 0.0f) k_fetch<<<dim3(FETCH_BLOCKS, SYNC_MAX), 256>>>(E.fsrc, E.fdst, E.nfetch, ex_bytes(l));
}
void warm_cpu_workers(int pos0, int npos) {
    if (!E.cpu) return;
    std::vector<float> x(H, 0.0f);
    CK(cudaMemcpy(E.emb_in, x.data(), (size_t) H * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<std::vector<int>> routed(NL);
    if (E.rec_mode == 2) {
        std::vector<int> rec((size_t) NCALLS * E.ctx * TOPK);
        CK(cudaMemcpy(rec.data(), E.rec, rec.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (int slot = 0; slot < NCALLS; ++slot) {
            const int layer = slot < NL ? slot : LOOP_BEGIN + (slot - NL) % NLOOP;
            auto& experts = routed[layer];
            for (int pos = pos0; pos < pos0 + npos; ++pos)
                for (int k = 0; k < TOPK; ++k)
                    experts.push_back(rec[((size_t) slot * E.ctx + pos) * TOPK + k]);
        }
    } else {
        std::vector<unsigned long long> prompt((size_t) NL * NE, 0);
        if (E.prefill_routes)
            CK(cudaMemcpy(prompt.data(), E.prefill_routes, prompt.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        for (int layer = 0; layer < NL; ++layer)
            for (int e = 0; e < NE; ++e) {
                const size_t key = (size_t) layer * NE + e;
                const bool profiled = E.expert_freq.size() == (size_t) NL * NE && E.expert_freq[key] > 0;
                if (!E.htabA[key] && (prompt[key] || profiled)) routed[layer].push_back(e);
            }
    }
    for (int layer = 0; layer < NL; ++layer) {
        auto& experts = routed[layer];
        std::sort(experts.begin(), experts.end());
        experts.erase(std::unique(experts.begin(), experts.end()), experts.end());
        experts.erase(std::remove_if(experts.begin(), experts.end(), [&](int e) {
            return E.htabA[(size_t) layer * NE + e] != nullptr;
        }), experts.end());
        for (size_t first = 0; first < experts.size(); first += TOPK) {
            int ids[TOPK], n = 0;
            for (; n < TOPK && first + (size_t) n < experts.size(); ++n) ids[n] = experts[first + n];
            for (int pass = 0; pass < 2 && n < TOPK; ++pass)
                for (int e = 0; e < NE && n < TOPK; ++e) {
                    bool used = false;
                    for (int k = 0; k < n; ++k) used |= ids[k] == e;
                    if (!used && (pass || E.htabA[(size_t) layer * NE + e])) ids[n++] = e;
                }
            CK(cudaMemcpy(E.ids, ids, sizeof(ids), cudaMemcpyHostToDevice));
            expert_cpu_ring(layer, E.emb_in);
            k_cpu_wait<<<TOPK, 256>>>(E.bell_d, E.home_d, E.d_cur, E.cpu_nodes, E.ey, E.sync, nullptr, E.d_pos, layer, E.ctx);
            CK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    for (int n = 0; n < E.cpu_nodes; ++n) if (E.bell[n]) {
        for (int layer = 0; layer < ink2cpu::BELL_LAYERS; ++layer) E.bell[n]->us_job_layer[layer] = 0.0f;
    }
    CK(cudaMemset(E.nwant_nv, 0, sizeof(int)));
    CK(cudaMemset(E.nwant_mx, 0, sizeof(int)));
    if (E.cnt) CK(cudaMemset(E.cnt, 0, (size_t) NL * NE * sizeof(float)));
    if (E.decode_misses) CK(cudaMemset(E.decode_misses, 0, (size_t) NL * sizeof(unsigned long long)));
}
size_t host_pin_budget(size_t requested) {
    std::ifstream cg("/proc/self/cgroup");
    std::string line, rel;
    while (std::getline(cg, line)) {
        if (line.rfind("0::", 0) == 0) { rel = line.substr(3); break; }
    }
    if (rel.empty()) return requested;
    const std::filesystem::path dir = std::filesystem::path("/sys/fs/cgroup") / rel.substr(1);
    auto read_value = [](const std::filesystem::path& path) -> size_t {
        std::ifstream f(path);
        std::string value;
        if (!(f >> value) || value == "max") return 0;
        try { return (size_t) std::stoull(value); } catch (...) { return 0; }
    };
    size_t limit = read_value(dir / "memory.high");
    if (!limit) limit = read_value(dir / "memory.max");
    const size_t current = read_value(dir / "memory.current");
    if (!limit || !current) return requested;
    constexpr size_t reserve = (size_t) 768 << 20;
    if (limit <= current || limit - current <= reserve) return 0;
    return std::min(requested, limit - current - reserve);
}
void pin_host_experts(size_t requested) {
    if (!E.lazy_experts || requested == 0) return;
    const size_t budget = host_pin_budget(requested);
    if (budget < NV_BYTES) {
        std::fprintf(stderr, "host expert pin pool: skipped, safe budget is %zu MiB\n", budget >> 20);
        return;
    }
    std::vector<int> selected;
    size_t bytes = 0;
    const std::vector<int> order = expert_placement_order();
    for (int key : order) {
        if (E.htabA[key]) continue;
        const ink2cpu::ExpertParts& p = E.expert_parts[key];
        const size_t expert_bytes = p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes;
        const size_t aligned = (expert_bytes + 255) & ~(size_t) 255;
        if (bytes + aligned > budget) continue;
        selected.push_back(key);
        bytes += aligned;
    }
    if (selected.empty()) return;
    uint8_t* pool = nullptr;
    const cudaError_t alloc_err = cudaHostAlloc((void**) &pool, bytes, cudaHostAllocDefault);
    if (alloc_err != cudaSuccess) {
        std::fprintf(stderr, "host expert pin pool: allocation of %zu MiB failed: %s\n", bytes >> 20,
                     cudaGetErrorString(alloc_err));
        (void) cudaGetLastError();
        return;
    }
    size_t off = 0;
    for (int key : selected) {
        off = (off + 255) & ~(size_t) 255;
        const ink2cpu::ExpertParts src = E.expert_parts[key];
        uint8_t* dst = pool + off;
        std::memcpy(dst, src.w13, src.w13_bytes);
        std::memcpy(dst + src.w13_bytes, src.s13, src.s13_bytes);
        std::memcpy(dst + src.w13_bytes + src.s13_bytes, src.w2, src.w2_bytes);
        std::memcpy(dst + src.w13_bytes + src.s13_bytes + src.w2_bytes, src.s2, src.s2_bytes);
        E.expert_parts[key] = {dst, dst + src.w13_bytes, dst + src.w13_bytes + src.s13_bytes,
                               dst + src.w13_bytes + src.s13_bytes + src.w2_bytes,
                               src.w13_bytes, src.s13_bytes, src.w2_bytes, src.s2_bytes};
        off += (src.w13_bytes + src.s13_bytes + src.w2_bytes + src.s2_bytes + 255) & ~(size_t) 255;
    }
    E.pinned_host_experts = pool;
    E.pinned_host_expert_bytes = bytes;
    std::fprintf(stderr, "host expert pin pool: %zu MiB across %zu route-ranked experts; remaining sources use safetensors mmap\n",
                 bytes >> 20, selected.size());
}
// Phase-aware GPU fetch.  At the prefill->decode boundary we map a writable private alias of the
// checkpoint and register only the route-ranked nonresident experts that fit the budget.  No expert
// bytes are duplicated into anonymous RAM.  The four packed parts stay in their original mmap
// tensors; k_fetch_parts copies each part straight into a GPU pool slot.
// Decode-phase-only GPU fetch: reproduce the successful Strata mechanism.  After prefill we pack
// every evictable outer expert into one pinned host arena and hand its device pointers to the
// original k_fetch path.  Nothing is pinned during prefill; the arena is freed before the next
// substantial prompt.  The recurrent core (6-17) stays in VRAM and the CPU path remains the
// fallback whenever this allocation cannot be made.
void gpu_fetch_release() {
    if (!E.gpu_fetch_active) return;   // the prefill host pin pool is not a fetch arena
    CK(cudaDeviceSynchronize());
    if (E.fetch_ok_d) CK(cudaMemset(E.fetch_ok_d, 0, (size_t) NL * NE));
    if (E.fetch_stats) CK(cudaMemset(E.fetch_stats, 0, 4 * sizeof(int)));
    if (E.xsrc_d) CK(cudaMemset(E.xsrc_d, 0, (size_t) NL * NE * sizeof(void*)));
    if (E.pinned_host_experts) { cudaFreeHost(E.pinned_host_experts); E.pinned_host_experts = nullptr; }
    if (!E.orig_expert_parts.empty()) { E.expert_parts = E.orig_expert_parts; E.orig_expert_parts.clear(); }
    E.pinned_host_expert_bytes = 0;
    std::memset(E.fetch_layer, 0, sizeof(E.fetch_layer));
    E.gpu_fetch_active = false;
    invalidate_engine_graphs();
}
void gpu_fetch_rebuild() {
    if (!E.gpu_fetch_active) return;
    CK(cudaDeviceSynchronize());
    // k_pool_evict cleared the evicted slots in the device pointer tables.  Refresh the host
    // mirrors so placement/refill sees the same state, then recapture the decode graph safely.
    E.htabA.assign((size_t) NL * NE, nullptr);
    E.htabB.assign((size_t) NL * NE, nullptr);
    CK(cudaMemcpy(E.htabA.data(), E.tabA, E.htabA.size() * sizeof(void*), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(E.htabB.data(), E.tabB, E.htabB.size() * sizeof(void*), cudaMemcpyDeviceToHost));
    if (E.fetch_ok_d) {
        const bool allow_nv_fetch = E.nslot_nv >= LOOP_NV_SLOTS + FETCH_MAX;
        std::vector<uint8_t> ok((size_t) NL * NE, 0);
        for (int l = 0; l < NL; ++l) {
            const bool en = !(l >= LOOP_BEGIN && l < LOOP_END) && (!ex_nv(l) || allow_nv_fetch);
            E.fetch_layer[l] = en ? 1 : 0;
            if (en) std::fill(ok.begin() + (size_t) l * NE, ok.begin() + (size_t) (l + 1) * NE, 1);
        }
        CK(cudaMemcpy(E.fetch_ok_d, ok.data(), ok.size(), cudaMemcpyHostToDevice));
    }
    if (E.fetch_stats) CK(cudaMemset(E.fetch_stats, 0, 4 * sizeof(int)));
    invalidate_engine_graphs();
}
void gpu_fetch_enable() {
    if (!E.gpu_fetch || !E.lazy_experts || !E.ck || E.gpu_fetch_active) return;
    const size_t count = (size_t) NL * NE;
    size_t bytes = 0;
    std::vector<size_t> item_off(count, 0);
    std::vector<size_t> active_keys;
    active_keys.reserve(count);
    for (size_t k = 0; k < count; ++k) {
        const int l = (int) (k / NE);
        if (l >= LOOP_BEGIN && l < LOOP_END) continue;
        const ink2cpu::ExpertParts& p = E.expert_parts[k];
        item_off[k] = bytes;
        active_keys.push_back(k);
        bytes += (p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes + 255) & ~(size_t) 255;
    }
    void* arena = nullptr;
    const cudaError_t er = cudaHostAlloc(&arena, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (er != cudaSuccess || !arena) {
        std::fprintf(stderr, "gpu fetch: pinned arena of %zu MiB failed (%s); using CPU experts\n",
                     bytes >> 20, cudaGetErrorString(er));
        (void) cudaGetLastError();
        return;
    }
    if (!E.xsrc_d) E.xsrc_d = (const uint8_t**) dalloc(count * sizeof(void*));
    if (!E.fetch_ok_d) E.fetch_ok_d = (uint8_t*) dalloc(count);
    if (!E.fetch_stats) E.fetch_stats = (int*) dalloc(4 * sizeof(int));
    CK(cudaMemset(E.xsrc_d, 0, count * sizeof(void*)));
    CK(cudaMemset(E.fetch_ok_d, 0, count));
    CK(cudaMemset(E.fetch_stats, 0, 4 * sizeof(int)));
    E.orig_expert_parts = E.expert_parts;
    const int nthreads = std::min<int>((int) active_keys.size(), std::max(1, E.cpu_threads > 0 ? E.cpu_threads : 5));
    std::vector<std::thread> workers;
    workers.reserve((size_t) nthreads);
    for (int t = 0; t < nthreads; ++t) {
        workers.emplace_back([&, t]() {
            const size_t i0 = (active_keys.size() * (size_t) t) / (size_t) nthreads;
            const size_t i1 = (active_keys.size() * (size_t) (t + 1)) / (size_t) nthreads;
            for (size_t idx = i0; idx < i1; ++idx) {
                const size_t k = active_keys[idx];
                const ink2cpu::ExpertParts p = E.orig_expert_parts[k];
                uint8_t* d = (uint8_t*) arena + item_off[k];
                std::memcpy(d, p.w13, p.w13_bytes);
                std::memcpy(d + p.w13_bytes, p.s13, p.s13_bytes);
                std::memcpy(d + p.w13_bytes + p.s13_bytes, p.w2, p.w2_bytes);
                std::memcpy(d + p.w13_bytes + p.s13_bytes + p.w2_bytes, p.s2, p.s2_bytes);
                E.expert_parts[k] = {d, d + p.w13_bytes, d + p.w13_bytes + p.s13_bytes,
                                     d + p.w13_bytes + p.s13_bytes + p.w2_bytes,
                                     p.w13_bytes, p.s13_bytes, p.w2_bytes, p.s2_bytes};
            }
        });
    }
    for (auto& w : workers) w.join();
    std::vector<const uint8_t*> dev(count, nullptr);
    std::vector<uint8_t> ok(count, 0);
    const bool allow_nv_fetch = E.nslot_nv >= LOOP_NV_SLOTS + FETCH_MAX;
    for (size_t k : active_keys) {
        const int l = (int) (k / NE);
        uint8_t* d = (uint8_t*) arena + item_off[k];
        void* dv = nullptr;
        CK(cudaHostGetDevicePointer(&dv, d, 0));
        dev[k] = (const uint8_t*) dv;
        const bool en = !ex_nv(l) || allow_nv_fetch;
        ok[k] = en ? 1 : 0;
        E.fetch_layer[l] = en ? 1 : 0;
    }
    CK(cudaMemcpy(E.xsrc_d, dev.data(), count * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(E.fetch_ok_d, ok.data(), count, cudaMemcpyHostToDevice));
    E.pinned_host_experts = (uint8_t*) arena;
    E.pinned_host_expert_bytes = bytes;
    E.gpu_fetch_active = true;
    if (E.oracle_on && !E.oracle_ready) {
        auto zi32 = [](size_t n) { uint32_t* p = (uint32_t*) dalloc(n * 4); CK(cudaMemset(p, 0, n * 4)); return p; };
        if (g_spec_batch) {
            CK(cudaHostAlloc((void**) &E.oracle_batch_io_h, sizeof(ink2oracle::OracleBatchIO),
                             cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(E.oracle_batch_io_h, 0, sizeof(ink2oracle::OracleBatchIO));
            void* bio_dv = nullptr;
            CK(cudaHostGetDevicePointer(&bio_dv, E.oracle_batch_io_h, 0));
            E.oracle_batch_io_d = (ink2oracle::OracleBatchIO*) bio_dv;
        } else {
            CK(cudaHostAlloc((void**) &E.oracle_io_h, sizeof(ink2oracle::OracleHostIO),
                             cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(E.oracle_io_h, 0, sizeof(ink2oracle::OracleHostIO));
            void* io_dv = nullptr;
            CK(cudaHostGetDevicePointer(&io_dv, E.oracle_io_h, 0));
            E.oracle_io_d = (ink2oracle::OracleHostIO*) io_dv;
        }
        E.pf_pin_nv = zi32((size_t) MXFP8_FIRST * NE);
        E.pf_pin_mx = zi32((size_t) (NL - MXFP8_FIRST) * NE);
        E.pf_gen_d = zi32(1);
        E.oracle_coda_seq_d = zi32(1);
        E.oracle_pre_seq_d = zi32(1);
        E.oracle_pre2_seq_d = zi32(1);
        E.oracle_rec_ids_d = (uint8_t*) dalloc(12 * TOPK);
        CK(cudaMemset(E.oracle_rec_ids_d, 0, 12 * TOPK));
        E.oracle_bonus_d = dfloats((size_t) NL * NE);
        CK(cudaMemset(E.oracle_bonus_d, 0, (size_t) NL * NE * 4));
        E.pf_fsrc = (const uint8_t**) dalloc(ink2oracle::ORACLE_PF_MAX * sizeof(void*));
        E.pf_fdst = (uint8_t**) dalloc(ink2oracle::ORACLE_PF_MAX * sizeof(void*));
        E.pf_is_mx = (uint8_t*) dalloc(ink2oracle::ORACLE_PF_MAX);
        E.pf_nfetch = (int*) dalloc(4);
        CK(cudaMemset(E.pf_nfetch, 0, 4));
        E.oracle_stats_d = (unsigned long long*) dalloc(16 * sizeof(unsigned long long));
        CK(cudaMemset(E.oracle_stats_d, 0, 16 * sizeof(unsigned long long)));
        CK(cudaEventCreateWithFlags(&E.ev_pf_start, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&E.ev_pf_done, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&E.ev_pre_start, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&E.ev_pre_done, cudaEventDisableTiming));

        std::vector<float> h_rb(12 * NE, 0.0f);
        for (int oi = 0; oi < 12; ++oi) {
            const int ml = oi < 6 ? oi : (oi - 6 + LOOP_END);
            if (E.L[ml].router_bias) CK(cudaMemcpy(h_rb.data() + oi * NE, E.L[ml].router_bias, NE * 4, cudaMemcpyDeviceToHost));
        }

        ink2oracle::OracleConfig ocfg;
        if (g_spec_batch) {
            ocfg.tau_pre = 0.14f;
            ocfg.tau_coda_nv = 0.35f;
            ocfg.tau_coda_mx = 0.24f;
            ocfg.max_pre_bytes = 28ull * NV_BYTES;
            ocfg.max_pre2_bytes = 8ull * NV_BYTES;
            ocfg.max_coda_bytes = 768ull << 20;
            const int safe_mx_slots = std::clamp(E.nslot_mx - 42, 24, 76);
            ocfg.max_coda_mx_bytes = (size_t) safe_mx_slots * MX_BYTES;
            ocfg.max_pre_per_l = 16;
            ocfg.max_coda_nv_per_l = 16;
            ocfg.max_coda_mx_per_l = 14;
            E.oracle_pin_mx_tau = 0.28f;
            if (!std::getenv("INK2_ORACLE_FETCH_BLOCKS")) E.oracle_fetch_blocks = 2;
        }
        if (const char* p = std::getenv("INK2_ORACLE_CODA"); p && p[0]) ocfg.coda_path = p;
        if (const char* p = std::getenv("INK2_ORACLE_PRE"); p && p[0]) ocfg.pre_path = p;
        if (const char* p = std::getenv("INK2_ORACLE_MODE"); p && p[0]) {
            const std::string m(p);
            if (m == "coda") { ocfg.enable_coda = true; ocfg.enable_pre = false; }
            else if (m == "pre") { ocfg.enable_coda = false; ocfg.enable_pre = true; }
        }
        if (const char* p = std::getenv("INK2_ORACLE_TAU"); p && p[0]) {
            const float tv = std::strtof(p, nullptr);
            ocfg.tau_pre = ocfg.tau_coda_nv = ocfg.tau_coda_mx = tv;
        }
        if (const char* p = std::getenv("INK2_ORACLE_TAU_PRE"); p && p[0]) ocfg.tau_pre = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_TAU_PRE2"); p && p[0]) ocfg.tau_pre2 = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_TAU_CNV"); p && p[0]) ocfg.tau_coda_nv = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_TAU_MX"); p && p[0]) ocfg.tau_coda_mx = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_PIN_MX_TAU"); p && p[0]) E.oracle_pin_mx_tau = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_PRE2"); p && p[0]) E.oracle_pre2 = std::atoi(p) != 0;
        if (const char* p = std::getenv("INK2_ORACLE_MAX_PRE2_MB"); p && p[0]) ocfg.max_pre2_bytes = (size_t) (std::strtod(p, nullptr) * 1e6);
        if (const char* p = std::getenv("INK2_ORACLE_EVICT_W"); p && p[0]) ocfg.evict_bonus_w = std::strtof(p, nullptr);
        if (const char* p = std::getenv("INK2_ORACLE_CODA_TAP"); p && p[0]) ocfg.coda_tap1 = std::atoi(p);
        else if (ocfg.coda_path.find("tap03") != std::string::npos) ocfg.coda_tap1 = 3;
        if (const char* p = std::getenv("INK2_ORACLE_THREADS"); p && p[0]) ocfg.threads = std::max(1, std::atoi(p));
        if (const char* p = std::getenv("INK2_ORACLE_MAX_PRE_MB"); p && p[0]) ocfg.max_pre_bytes = (size_t) (std::strtod(p, nullptr) * 1e6);
        if (const char* p = std::getenv("INK2_ORACLE_MAX_CODA_MB"); p && p[0]) ocfg.max_coda_bytes = (size_t) (std::strtod(p, nullptr) * 1e6);
        if (const char* p = std::getenv("INK2_ORACLE_MAX_CODA_MX_MB"); p && p[0]) ocfg.max_coda_mx_bytes = (size_t) (std::strtod(p, nullptr) * 1e6);
        if (const char* p = std::getenv("INK2_ORACLE_MAX_PRE_L"); p && p[0]) ocfg.max_pre_per_l = std::atoi(p);
        if (const char* p = std::getenv("INK2_ORACLE_MAX_CNV_L"); p && p[0]) ocfg.max_coda_nv_per_l = std::atoi(p);
        if (const char* p = std::getenv("INK2_ORACLE_MAX_CMX_L"); p && p[0]) ocfg.max_coda_mx_per_l = std::atoi(p);

        E.oracle_rt = new ink2oracle::ConveyorRuntime();
        if (E.oracle_rt->init(ocfg, E.oracle_io_h, h_rb.data(), E.oracle_batch_io_h)) {
            E.oracle_ready = true;
            const auto st = E.oracle_rt->get_stats();
            std::fprintf(stderr, "oracle conveyor: ready (%.2f MiB INT8, vnni=%d, coda=%d tap0+%d, pre=%d, tau=%.2f/%.2f/%.2f)\n",
                         st.weight_bytes / 1048576.0, st.vnni_active ? 1 : 0,
                         E.oracle_rt->coda_enabled() ? 1 : 0, ocfg.coda_tap1,
                         E.oracle_rt->pre_enabled() ? 1 : 0,
                         ocfg.tau_pre, ocfg.tau_coda_nv, ocfg.tau_coda_mx);
        } else {
            delete E.oracle_rt;
            E.oracle_rt = nullptr;
            std::fprintf(stderr, "oracle conveyor: disabled (weight load failed)\n");
        }
    }
    invalidate_engine_graphs();   // recapture the decode graph with the GPU-fetch path
    std::fprintf(stderr, "gpu fetch: pinned %zu MiB of all evictable outer experts after prefill; CPU core kept\n", bytes >> 20);
}

void setup_cpu() {
    if (const char* p = std::getenv("INK2_PROMOTE")) std::sscanf(p, "%d,%d", &g_promote_nv, &g_promote_mx);
    if (const char* p = std::getenv("INK2_BG_BLOCKS")) g_bg_blocks = std::max(1, std::atoi(p));
    if (const char* p = std::getenv("INK2_PLACE")) g_place_freq = std::string(p) != "lru";
    if (const char* p = std::getenv("INK2_DECAY")) g_decay = (float) std::atof(p);
    if (const char* p = std::getenv("INK2_GAIN")) g_gain = (float) std::atof(p);
    if (E.lazy_experts && !E.gpu_fetch) {
        g_promote_nv = 0;
        g_promote_mx = 0;
        size_t nonresident_bytes = 0;
        for (int key = 0; key < NL * NE; ++key) {
            if (E.htabA[key]) continue;
            const ink2cpu::ExpertParts& p = E.expert_parts[key];
            nonresident_bytes += p.w13_bytes + p.s13_bytes + p.w2_bytes + p.s2_bytes;
        }
        const char* pin_env = std::getenv("INK2_PIN_HOST_MIB");
        const size_t pin_mib = pin_env ? (size_t) std::max(0, std::atoi(pin_env)) : 0;
        pin_host_experts(pin_mib << 20);
        std::fprintf(stderr, "host experts: %zu MiB nonresident source, %zu MiB pinned host copy\n",
                     nonresident_bytes >> 20, E.pinned_host_expert_bytes >> 20);
    }
    if (const char* p = std::getenv("INK2_MISS_DIAG"); p && std::atoi(p) != 0) {
        E.decode_misses = (unsigned long long*) dalloc(NL * sizeof(unsigned long long));
        CK(cudaMemset(E.decode_misses, 0, NL * sizeof(unsigned long long)));
    }
    if (!E.cnt) E.cnt = dfloats((size_t) NL * NE);
    CK(cudaMemset(E.cnt, 0, (size_t) NL * NE * 4));
    if (E.lazy_experts) {
        E.prefill_routes = (unsigned long long*) dalloc((size_t) NL * NE * sizeof(unsigned long long));
        CK(cudaMemset(E.prefill_routes, 0, (size_t) NL * NE * sizeof(unsigned long long)));
    }
    g_promote_nv = std::min(g_promote_nv, PMAX);
    g_promote_mx = std::min(g_promote_mx, PMAX);
    const size_t bell_bytes = (sizeof(ink2cpu::InkBell) + 4095) & ~(size_t) 4095;
    for (int n = 0; n < E.cpu_nodes; ++n) {   // placed like the experts: node n, or the GPU's node with one node
        const int place = E.cpu_nodes > 1 ? n : std::max(gpu_node(), 0);
        E.bell[n] = (ink2cpu::InkBell*) ink2cpu::node_alloc(bell_bytes, place);
        if (!E.bell[n]) { std::fprintf(stderr, "cannot map the CPU doorbell\n"); std::exit(1); }
        std::memset((void*) E.bell[n], 0, sizeof(ink2cpu::InkBell));
        CK(cudaHostRegister((void*) E.bell[n], bell_bytes, cudaHostRegisterMapped | cudaHostRegisterPortable));
        void* dv = nullptr;
        CK(cudaHostGetDevicePointer(&dv, (void*) E.bell[n], 0));
        E.bell_d.b[n] = (ink2cpu::InkBell*) dv;
    }
    if (E.cpu_nodes < 2) E.bell_d.b[1] = E.bell_d.b[0];
    E.home_d = (const uint8_t*) upload(E.home.data(), E.home.size());
    // PCIe share (INK2_PCIE=0: off): staging slots, and one expert's copy timed with the kernel that will do it
    // (best of 5; INK2_PCIE_US: an NVFP4 expert's us instead, e.g. to play a faster link)
    SyncArgs& a = E.sync;   // (off: us_nv 0, k_cache_cpu still writes nfetch = 0)
    a.xsrc = E.xsrc_d; a.tabA = E.tabA; a.tabB = E.tabB; a.fsrc = E.fsrc; a.fdst = E.fdst; a.nfetch = E.nfetch;
    a.fbytes = E.fbytes; a.home = E.home_d;
    a.keys = (int*) dalloc(SYNC_MAX * 4);
    if (!E.lazy_experts && !(std::getenv("INK2_PCIE") && std::string(std::getenv("INK2_PCIE")) == "0")) {
        a.stage = (uint8_t*) dalloc((size_t) SYNC_MAX * MX_BYTES);
        const uint8_t* srcd = nullptr;   // layer 0's expert 0 (an NVFP4 one), its device view
        CK(cudaMemcpy(&srcd, E.xsrc_d, sizeof srcd, cudaMemcpyDeviceToHost));
        const int one = 1;
        CK(cudaMemcpy(E.fsrc, &srcd, sizeof srcd, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(E.fdst, &a.stage, sizeof a.stage, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(E.nfetch, &one, 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        float best = 1e9f;
        for (int i = 0; i < 5; ++i) {
            CK(cudaEventRecord(e0));
            k_fetch<<<dim3(FETCH_BLOCKS, 1), 256>>>(E.fsrc, E.fdst, E.nfetch, NV_BYTES);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::min(best, ms);
        }
        CK(cudaEventDestroy(e0));
        CK(cudaEventDestroy(e1));
        const int zero = 0;
        CK(cudaMemcpy(E.nfetch, &zero, 4, cudaMemcpyHostToDevice));
        a.us_nv = std::getenv("INK2_PCIE_US") ? (float) std::atof(std::getenv("INK2_PCIE_US")) : 1e3f * best;
        a.us_mx = a.us_nv * (float) MX_BYTES / (float) NV_BYTES;
        a.margin = std::getenv("INK2_PCIE_MARGIN") ? (float) std::atof(std::getenv("INK2_PCIE_MARGIN")) : 120.0f;
        std::fprintf(stderr, "cpu experts: PCIe share on, an NVFP4 expert over PCIe %.0f us (%.1f GB/s)\n", a.us_nv,
                     NV_BYTES / (a.us_nv * 1e3));
    }
    auto zi = [](size_t n) { int* p = (int*) dalloc(n * 4); CK(cudaMemset(p, 0, n * 4)); return p; };
    E.d_seq = (unsigned*) zi(1);
    E.d_cur = (unsigned*) zi(1);
    E.want_nv = zi(WANT_MAX); E.want_mx = zi(WANT_MAX); E.nwant_nv = zi(1); E.nwant_mx = zi(1);
    E.pend_nv = zi(2 * PMAX); E.pend_mx = zi(2 * PMAX); E.npend_nv = zi(1); E.npend_mx = zi(1);
    E.psrc_nv = (const uint8_t**) dalloc(PMAX * sizeof(void*));
    E.psrc_mx = (const uint8_t**) dalloc(PMAX * sizeof(void*));
    E.pdst_nv = (uint8_t**) dalloc(PMAX * sizeof(void*));
    E.pdst_mx = (uint8_t**) dalloc(PMAX * sizeof(void*));
    E.pnf_nv = zi(1);
    E.pnf_mx = zi(1);
    CK(cudaStreamCreateWithFlags(&E.side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&E.ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_join, cudaEventDisableTiming));
    ink2cpu::Setup s;
    s.nl = NL; s.ne = NE; s.mx_first = MXFP8_FIRST; s.h = H; s.ff = FF;
    s.ex = E.lazy_experts ? nullptr : E.xh.data();
    s.ex_parts = E.lazy_experts ? E.expert_parts.data() : nullptr;
    s.home = E.home.data();
    s.f13 = E.hf13.data();
    s.f2 = E.hf2.data();
    s.nv_partA = NV_A; s.mx_partA = MX_A;
    s.gate_cap = GATE_CAP; s.up_cap = UP_CAP;
    s.bell[0] = E.bell[0];
    s.bell[1] = E.bell[1];
    s.threads = E.cpu_threads;
    ink2cpu::start(s);
}

// GGUF expert GEMV launches (runtime ggml type -> kernel), INK2_GG_RPW rows per warp (2, 4, 8; default 4)
int g_gg_rpw = 4;
template <bool SWI, bool PERM, int R>
void gg_sel_r(int t, const uint8_t* const* tab, size_t rb, const float* x, int xs, float* y, int N, int K) {
    const dim3 g((unsigned) (N / (8 * R)), TOPK);
    const size_t sm = (size_t) (K + 512 + 4) * 4;
    switch (t) {
    case GG_IQ3_S: k_gemv_gg_sel<GG_IQ3_S, R, SWI, PERM><<<g, 256, sm>>>(tab, rb, E.ids, x, xs, y, N, K); break;
    case GG_IQ4_NL: k_gemv_gg_sel<GG_IQ4_NL, R, SWI, PERM><<<g, 256, sm>>>(tab, rb, E.ids, x, xs, y, N, K); break;
    default: k_gemv_gg_sel<GG_Q8_0, R, SWI, PERM><<<g, 256, sm>>>(tab, rb, E.ids, x, xs, y, N, K);
    }
}
template <bool SWI, bool PERM>
void gg_sel(int t, const uint8_t* const* tab, size_t rb, const float* x, int xs, float* y, int N, int K) {
    switch (g_gg_rpw) {
    case 2: gg_sel_r<SWI, PERM, 2>(t, tab, rb, x, xs, y, N, K); break;
    case 8: gg_sel_r<SWI, PERM, 8>(t, tab, rb, x, xs, y, N, K); break;
    default: gg_sel_r<SWI, PERM, 4>(t, tab, rb, x, xs, y, N, K);
    }
}

bool g_nv_h16 = true;
int g_native_gemm = 0;
bool g_native_gemm_fast = false;
bool g_native_gemm_bf16 = false;
bool cpu_active_for_decode();
void launch_moe_up(const Experts& X, const int* ids, const float* x) {
    if (X.gg13) {
        gg_sel<false, true>(X.gg13, X.tA, X.rb13, x, 0, E.gu, 2 * FF, H);
    } else if (X.nvfp4) {
        if (g_nv_h16 && g_sel_rpw == 2 && FF == 1152 && H == 2304) {
            k_gemv_nvfp4_u2<2, true, 16><<<dim3(2 * FF / 16, TOPK), 128>>>(X.tA, X.f13, ids, x, 0, E.gu, 2 * FF, H, E.act);
            return;
        }
#define SEL_UP(R) \
        k_gemv_nvfp4_sel<((R) < 2 ? 2 : (R)), true><<<dim3(2 * FF / (8 * ((R) < 2 ? 2 : (R))), TOPK), 256>>>( \
            X.tA, X.f13, ids, x, 0, E.gu, 2 * FF, H, E.act);
        switch (g_sel_rpw) { case 1: SEL_UP(1) break; case 2: SEL_UP(2) break; case 8: SEL_UP(8) break; default: SEL_UP(4) }
#undef SEL_UP
    } else {
#define SEL_UP(R) \
        k_gemv_mxfp8_sel<((R) < 2 ? 2 : (R)), true><<<dim3(2 * FF / (8 * ((R) < 2 ? 2 : (R))), TOPK), 256>>>( \
            X.tA, ids, x, 0, E.gu, 2 * FF, H, E.act);
        switch (g_sel_rpw) { case 1: SEL_UP(1) break; case 2: SEL_UP(2) break; case 8: SEL_UP(8) break; default: SEL_UP(4) }
#undef SEL_UP
    }
}
void launch_moe_down(const Experts& X, const int* ids) {
    if (X.gg13) {
        gg_sel<true, false>(X.gg2, X.tB, X.rb2, E.gu, 2 * FF, E.ey, H, FF);
    } else if (X.nvfp4) {
        if (g_nv_h16 && g_sel_rpw == 2 && FF == 1152 && H == 2304) {
            k_gemv_nvfp4_u2<3, false, 8><<<dim3(H / 48, TOPK), 128>>>(X.tB, X.f2, ids, E.act, FF, E.ey, H, FF, nullptr);
            return;
        }
#define SEL_DN(R) \
        if (g_nv_h16 && (R) == 2 && FF == 1152) \
            k_gemv_nvfp4_sel<2, false, true><<<dim3(H / 16, TOPK), 128>>>(X.tB, X.f2, ids, E.act, FF, E.ey, H, FF); \
        else \
            k_gemv_nvfp4_sel<R><<<dim3(H / (8 * R), TOPK), 256>>>(X.tB, X.f2, ids, E.act, FF, E.ey, H, FF);
        switch (g_sel_rpw) { case 1: SEL_DN(1) break; case 2: SEL_DN(2) break; case 8: SEL_DN(8) break; default: SEL_DN(4) }
#undef SEL_DN
    } else {
#define SEL_DN(R) \
        k_gemv_mxfp8_sel<R><<<dim3(H / (8 * R), TOPK), 256>>>(X.tB, ids, E.act, FF, E.ey, H, FF);
        switch (g_sel_rpw) { case 1: SEL_DN(1) break; case 2: SEL_DN(2) break; case 8: SEL_DN(8) break; default: SEL_DN(4) }
#undef SEL_DN
    }
}

__global__ void k_oracle_tap_h(const float* __restrict__ src, uint16_t* __restrict__ dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const __half hv = __float2half_rn(src[i]);
        dst[i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
}
__global__ void k_oracle_tap_moe(int visit, int oi, int ml, const int* __restrict__ ids, const float* __restrict__ wts,
                                 const float* __restrict__ rl, const int* __restrict__ slot_of, Engine::OracleStep* d) {
    const int t = threadIdx.x;
    if (t < TOPK) {
        d->ids[visit][t] = (uint8_t) ids[t];
        const __half hv = __float2half_rn(wts[t]);
        d->wts[visit][t] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    if (oi < 0) return;
    const __half rlv = __float2half_rn(rl[t]);
    d->rl[oi][t] = *reinterpret_cast<const uint16_t*>(&rlv);
    __shared__ unsigned wmask[4];
    const unsigned b = __ballot_sync(0xffffffffu, slot_of && slot_of[ml * NE + t] >= 0);
    if ((t & 31) == 0) wmask[t >> 5] = b;
    __syncthreads();
    if (t == 0) {
        d->res[oi][0] = ((uint64_t) wmask[1] << 32) | (uint64_t) wmask[0];
        d->res[oi][1] = ((uint64_t) wmask[3] << 32) | (uint64_t) wmask[2];
    }
}
__global__ void k_oracle_tap_miss(int oi, const int* __restrict__ nfetch, Engine::OracleStep* d) {
    if (threadIdx.x == 0) d->miss[oi] = (uint8_t) (*nfetch);
}

__global__ void k_oracle_rec_outer(int oi, const int* __restrict__ ids, uint8_t* __restrict__ dst) {
    const int k = threadIdx.x;
    if (k < TOPK) dst[oi * TOPK + k] = (uint8_t) ids[k];
}

__global__ void k_oracle_tap_coda0(const float* __restrict__ src, const uint8_t* __restrict__ rec_ids,
                                     const int* __restrict__ slot_of, ink2oracle::OracleHostIO* __restrict__ io) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const __half hv = __float2half_rn(src[i]);
        io->coda_h0[i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    if (i < 6 * TOPK) {
        io->pre_ids_for_coda[i / TOPK][i % TOPK] = rec_ids[i];
        io->coda_ids_hist[i / TOPK][i % TOPK] = rec_ids[6 * TOPK + i];
    }
    if (i < 6 * NE) {
        const uint32_t m = __ballot_sync(0xffffffffu, slot_of[LOOP_END * NE + i] >= 0);
        if ((i & 31) == 0) io->coda_res_bits[i >> 5] = m;
    }
    if (i == 0) io->coda_have_res = 1u;
}

__global__ void k_oracle_tap_coda1(const float* __restrict__ src, const int* __restrict__ d_pos,
                                     uint32_t* __restrict__ seq_d, ink2oracle::OracleHostIO* __restrict__ io) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const __half hv = __float2half_rn(src[i]);
        io->coda_h1[i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        io->coda_pos = *d_pos;
        const uint32_t s = *seq_d + 1u;
        *seq_d = s;
        __threadfence_system();
        io->coda_seq = s;
    }
}

__global__ void k_oracle_tap_pre(const float* __restrict__ src, const uint8_t* __restrict__ rec_ids,
                                   const int* __restrict__ slot_of, const int* __restrict__ d_pos,
                                   uint32_t* __restrict__ seq_d, ink2oracle::OracleHostIO* __restrict__ io) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const __half hv = __float2half_rn(src[i]);
        io->pre_h[i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    if (i < 6 * TOPK) {
        io->pre_ids_hist[i / TOPK][i % TOPK] = rec_ids[i];
        io->coda_ids_hist[i / TOPK][i % TOPK] = rec_ids[6 * TOPK + i];
    }
    if (i < 6 * NE) {
        const uint32_t m = __ballot_sync(0xffffffffu, slot_of[i] >= 0);
        if ((i & 31) == 0) io->pre_res_bits[i >> 5] = m;
    }
    if (i == 0) io->pre_have_res = 1u;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        io->pre_pos = *d_pos;
        const uint32_t s = *seq_d + 1u;
        *seq_d = s;
        __threadfence_system();
        io->pre_seq = s;
    }
}

__global__ void k_oracle_tap_coda0_batch(const float* __restrict__ src, const int* __restrict__ v_ids,
                                           const int* __restrict__ slot_of, int T,
                                           ink2oracle::OracleBatchIO* __restrict__ bio) {
    const int r = (int) blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < T && i < H) {
        const __half hv = __float2half_rn(src[(size_t) r * H + i]);
        bio->coda_h0[r][i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    const int nr = T * TOPK;
    if (r < T && i < 6 * TOPK) {
        const int li = i / TOPK;
        const int k = i % TOPK;
        bio->pre_ids[r][li][k] = (uint8_t) v_ids[li * nr + r * TOPK + k];
    }
    if (r == 0 && i < 6 * NE) {
        const uint32_t m = __ballot_sync(0xffffffffu, slot_of[LOOP_END * NE + i] >= 0);
        if ((i & 31) == 0) bio->coda_res_bits[i >> 5] = m;
    }
    if (r == 0 && i == 0) {
        bio->coda_T = T;
        bio->coda_have_res = 1u;
    }
}

__global__ void k_oracle_tap_coda1_batch(const float* __restrict__ src, const int* __restrict__ d_pos, int T,
                                           uint32_t* __restrict__ seq_d, ink2oracle::OracleBatchIO* __restrict__ bio) {
    const int r = (int) blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < T && i < H) {
        const __half hv = __float2half_rn(src[(size_t) r * H + i]);
        bio->coda_h1[r][i] = *reinterpret_cast<const uint16_t*>(&hv);
    }
    __syncthreads();
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        bio->coda_pos = *d_pos;
        const uint32_t s = *seq_d + 1u;
        *seq_d = s;
        __threadfence_system();
        bio->coda_seq = s;
    }
}

// Stage 1 prelude tap: reads causal committed tap6 (and optional anchor raw embedding + norm), publishes pre_seq.
__global__ void k_oracle_tap_pre_batch(const float* __restrict__ src_mn, const float* __restrict__ emb_raw,
                                         const float* __restrict__ emb_norm, const int* __restrict__ slot_of,
                                         int pos, int T, int has_emb, uint32_t* __restrict__ seq_d,
                                         ink2oracle::OracleBatchIO* __restrict__ bio) {
    const int r = (int) blockIdx.y;
    if (r == 0) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            const __half hv = __float2half_rn(src_mn[i]);
            bio->pre_h[i] = *reinterpret_cast<const uint16_t*>(&hv);
        }
        for (int i = threadIdx.x; i < 6 * NE; i += blockDim.x) {
            const uint32_t m = __ballot_sync(0xffffffffu, slot_of[i] >= 0);
            if ((i & 31) == 0) bio->pre_res_bits[i >> 5] = m;
        }
    }
    if (has_emb && r < T && emb_raw && emb_norm) {
        float ss = 0.0f;
        const float* er = emb_raw + (size_t) r * H;
        for (int j = threadIdx.x; j < H; j += blockDim.x) ss += er[j] * er[j];
        ss = block_sum(ss);
        const float inv = rsqrtf(ss / H + EPS);
        for (int j = threadIdx.x; j < H; j += blockDim.x) {
            const __half ev = __float2half_rn(er[j] * inv * emb_norm[j]);
            bio->pre_emb[r][j] = *reinterpret_cast<const uint16_t*>(&ev);
        }
    }
    __syncthreads();
    if (r == 0 && threadIdx.x == 0) {
        bio->pre_pos = pos;
        bio->pre_T = T;
        bio->pre_has_emb = (uint32_t) has_emb;
        bio->pre_stage2 = 0u;
        bio->pre_have_res = 1u;
        const uint32_t s = *seq_d + 1u;
        *seq_d = s;
        __threadfence_system();
        bio->pre_seq = s;
    }
}

// Stage 2 prelude tap: updates candidate embeddings [T][H] from w.h after draft_run, reusing causal tap6 pre_h.
__global__ void k_oracle_tap_pre_stage2(const float* __restrict__ w_h, const int* __restrict__ slot_of,
                                          const int* __restrict__ d_pos, int T, uint32_t* __restrict__ seq_d,
                                          ink2oracle::OracleBatchIO* __restrict__ bio) {
    if (bio->pre_have_res == 0u || bio->pre_pos != *d_pos) return;
    const int r = (int) blockIdx.y;
    if (r == 0) {
        for (int i = threadIdx.x; i < 6 * NE; i += blockDim.x) {
            const uint32_t m = __ballot_sync(0xffffffffu, slot_of[i] >= 0);
            if ((i & 31) == 0) bio->pre_res_bits[i >> 5] = m;
        }
    }
    if (r < T) {
        const float* hr = w_h + (size_t) r * H;
        for (int j = threadIdx.x; j < H; j += blockDim.x) {
            const __half ev = __float2half_rn(hr[j]);
            bio->pre_emb[r][j] = *reinterpret_cast<const uint16_t*>(&ev);
        }
    }
    __syncthreads();
    if (r == 0 && threadIdx.x == 0) {
        bio->pre_T = T;
        bio->pre_has_emb = 1u;
        bio->pre_stage2 = 1u;
        const uint32_t s = *seq_d + 1u;
        *seq_d = s;
        __threadfence_system();
        bio->pre_seq = s;
    }
}

__global__ void k_oracle_pack_verify_outer(const int* __restrict__ v_ids, int T,
                                           ink2oracle::OracleBatchIO* __restrict__ bio) {
    const int r = (int) blockIdx.x;
    const int idx = (int) threadIdx.x;
    if (r >= T || idx >= 12 * TOPK) return;
    const int oi = idx / TOPK;
    const int k = idx % TOPK;
    const int visit = (oi < 6) ? oi : (LOOP_END + (PASSES - 1) * NLOOP + (oi - 6));
    bio->outer_ids[r][oi][k] = (uint8_t) v_ids[visit * T * TOPK + r * TOPK + k];
}

__global__ void k_fetch_oracle(const uint8_t* const* __restrict__ fsrc, uint8_t* const* __restrict__ fdst,
                               const uint8_t* __restrict__ is_mx, const int* __restrict__ nfetch) {
    const int nf = *nfetch;
    const size_t st = (size_t) gridDim.x * blockDim.x;
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (int f = 0; f < nf; ++f) {
        const size_t n = (is_mx[f] ? MX_BYTES : NV_BYTES) / 16;
        const uint4* src = reinterpret_cast<const uint4*>(fsrc[f]);
        uint4* dst = reinterpret_cast<uint4*>(fdst[f]);
        size_t i = tid;
        for (; i + 3 * st < n; i += 4 * st) {
            const uint4 a = src[i], b = src[i + st], cc = src[i + 2 * st], d = src[i + 3 * st];
            __stwt(dst + i, a); __stwt(dst + i + st, b); __stwt(dst + i + 2 * st, cc); __stwt(dst + i + 3 * st, d);
        }
        for (; i < n; i += st) __stwt(dst + i, src[i]);
    }
}

struct OraclePlanArgs {
    const ink2oracle::OraclePlan* plan;
    const uint32_t* seq_d;
    int* slot_of;
    int* owner_nv;
    int* owner_mx;
    unsigned* stamp_nv;
    unsigned* stamp_mx;
    unsigned* clock;
    int nslot_nv;
    int nslot_mx;
    int nv_slot_min;
    const uint8_t** tabA;
    const uint8_t** tabB;
    uint8_t* pool_nv;
    uint8_t* pool_mx;
    const uint8_t* const* xsrc;
    const uint8_t* fetch_ok;
    const float* cnt;
    float* oracle_bonus;
    uint32_t* pf_pin_nv;
    uint32_t* pf_pin_mx;
    uint32_t* pf_gen;
    const uint8_t** pf_fsrc;
    uint8_t** pf_fdst;
    uint8_t* pf_is_mx;
    int* pf_nfetch;
    unsigned long long* fbytes;
    unsigned long long* oracle_stats;
    int phase; // 0 = prelude (L0..5), 1 = coda (L18..23)
    float pin_mx_tau;
    int keep_gen;
};

__global__ void k_oracle_plan(OraclePlanArgs a) {
    __shared__ uint16_t skey[ink2oracle::ORACLE_PF_MAX];
    __shared__ uint8_t keep[6 * NE];
    __shared__ int nc, ready_ok, skip_cand;
    __shared__ uint32_t cur_g;
    __shared__ unsigned clk;
    __shared__ unsigned long long wmin[32];

    const int l_off = a.phase ? LOOP_END : 0;
    if (threadIdx.x == 0) {
        if (a.keep_gen) {
            cur_g = *a.pf_gen;
        } else {
            cur_g = *a.pf_gen + 1u;
            *a.pf_gen = cur_g;
        }
        const uint32_t exp_seq = *a.seq_d;
        const uint32_t rseq = *reinterpret_cast<const volatile uint32_t*>(&a.plan->ready_seq);
        ready_ok = (exp_seq != 0u && rseq == exp_seq) ? 1 : 0;
        if (ready_ok) {
            nc = min((int) ink2oracle::ORACLE_PF_MAX, (int) a.plan->n_cand);
            if (a.oracle_stats) atomicAdd(&a.oracle_stats[a.phase ? 0 : 2], 1ULL);
        } else {
            nc = 0;
            *a.pf_nfetch = 0;
            if (exp_seq != 0u && a.oracle_stats) atomicAdd(&a.oracle_stats[a.phase ? 1 : 3], 1ULL);
        }
        clk = *a.clock;
    }
    for (int i = threadIdx.x; i < 6 * NE; i += blockDim.x) keep[i] = 0;
    __syncthreads();
    if (!ready_ok) return;

    for (int i = threadIdx.x; i < nc; i += blockDim.x) {
        const uint16_t k = *reinterpret_cast<const volatile uint16_t*>(&a.plan->cand_key[i]);
        skey[i] = k;
        const int loc = (int) k - l_off * NE;
        if (loc >= 0 && loc < 6 * NE) keep[loc] = 1;
    }
    for (int i = threadIdx.x; i < 6 * NE; i += blockDim.x) {
        const float bv = __ldcv(&a.plan->layer_bonus[i]);
        a.oracle_bonus[l_off * NE + i] = bv;
        if (bv >= 0.5f) keep[i] = 1;
    }
    __syncthreads();

    int nf_local = 0;
    for (int m = 0; m < nc; ++m) {
        const int key = (int) skey[m];
        const int l = key / NE;
        const bool is_nv = (l < MXFP8_FIRST);
        if (threadIdx.x == 0) {
            skip_cand = (a.slot_of[key] >= 0 || (a.fetch_ok && !a.fetch_ok[key])) ? 1 : 0;
        }
        __syncthreads();
        if (skip_cand) continue;

        const int nslot = is_nv ? a.nslot_nv : a.nslot_mx;
        const int s0 = is_nv ? min(a.nv_slot_min, nslot) : 0;
        const int* own = is_nv ? a.owner_nv : a.owner_mx;
        const unsigned* st = is_nv ? a.stamp_nv : a.stamp_mx;
        const uint32_t* ppin = is_nv ? a.pf_pin_nv : a.pf_pin_mx;

        unsigned long long best = ~0ull;
        for (int i = s0 + threadIdx.x; i < nslot; i += blockDim.x) {
            const int o = own[i];
            if (o >= LOOP_BEGIN * NE && o < LOOP_END * NE) continue;
            if (((ppin[i] >> 5) & 0x07ffffffu) == cur_g) continue;
            if (o >= l_off * NE && o < (l_off + 6) * NE && keep[o - l_off * NE]) continue;
            const float bc = o < 0 ? 0.0f : (a.cnt[o] + a.oracle_bonus[o]);
            const unsigned qcnt = o < 0 ? 0u : (unsigned) min(65535.0f, bc * 256.0f);
            const unsigned long long score = ((unsigned long long) qcnt << 48) | ((unsigned long long) st[i] << 16) | (unsigned) i;
            best = min(best, score);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, o));
        if ((threadIdx.x & 31) == 0) wmin[threadIdx.x / 32] = best;
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int w = 1; w < (int) (blockDim.x / 32); ++w) best = min(best, wmin[w]);
            if (best != ~0ull) {
                const int v = (int) (best & 0xffffu);
                int* own_w = is_nv ? a.owner_nv : a.owner_mx;
                unsigned* st_w = is_nv ? a.stamp_nv : a.stamp_mx;
                uint32_t* pin_w = is_nv ? a.pf_pin_nv : a.pf_pin_mx;
                const int old = own_w[v];
                if (old >= 0) { a.slot_of[old] = -1; a.tabA[old] = nullptr; a.tabB[old] = nullptr; }
                const size_t eb = is_nv ? NV_BYTES : MX_BYTES;
                const size_t partA = is_nv ? NV_A : MX_A;
                uint8_t* d = (is_nv ? a.pool_nv : a.pool_mx) + (size_t) v * eb;
                own_w[v] = key;
                a.slot_of[key] = v;
                st_w[v] = ++clk;
                const bool do_pin = (a.phase == 0) || is_nv || (a.plan->cand_prob[m] >= a.pin_mx_tau);
                if (do_pin) pin_w[v] = (cur_g << 5) | (a.phase ? 16u : 0u) | (unsigned) (l - l_off);
                a.tabA[key] = d;
                a.tabB[key] = d + partA;
                a.pf_fsrc[nf_local] = a.xsrc[key];
                a.pf_fdst[nf_local] = d;
                a.pf_is_mx[nf_local] = is_nv ? 0 : 1;
                ++nf_local;
                if (a.fbytes) *a.fbytes += eb;
                if (a.oracle_stats) {
                    const int si = a.phase ? (is_nv ? 4 : 5) : 6;
                    atomicAdd(&a.oracle_stats[si], 1ULL);
                }
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *a.clock = clk;
        *a.pf_nfetch = nf_local;
    }
}

void oracle_launch_plan(int phase, bool pre_stage1 = false, bool pre_stage2 = false) {
    if (!E.oracle_ready || !E.gpu_fetch_active || !E.pf_stream) return;
    OraclePlanArgs a{};
    if (E.oracle_batch_io_d) {
        a.plan = phase ? &E.oracle_batch_io_d->plan_coda : &E.oracle_batch_io_d->plan_pre;
    } else {
        a.plan = phase ? &E.oracle_io_d->plan_coda : &E.oracle_io_d->plan_pre;
    }
    a.seq_d = phase ? E.oracle_coda_seq_d : (pre_stage2 ? E.oracle_pre2_seq_d : E.oracle_pre_seq_d);
    a.slot_of = E.slot_of;
    a.owner_nv = E.owner_nv;
    a.owner_mx = E.owner_mx;
    a.stamp_nv = E.stamp_nv;
    a.stamp_mx = E.stamp_mx;
    a.clock = E.clock;
    a.nslot_nv = E.nslot_nv;
    a.nslot_mx = E.nslot_mx;
    a.nv_slot_min = (E.nv_core_prefix && E.nslot_nv > LOOP_NV_SLOTS) ? LOOP_NV_SLOTS : 0;
    a.tabA = E.tabA;
    a.tabB = E.tabB;
    a.pool_nv = E.pool_nv;
    a.pool_mx = E.pool_mx;
    a.xsrc = E.xsrc_d;
    a.fetch_ok = E.fetch_ok_d;
    a.cnt = E.cnt;
    a.oracle_bonus = E.oracle_bonus_d;
    a.pf_pin_nv = E.pf_pin_nv;
    a.pf_pin_mx = E.pf_pin_mx;
    a.pf_gen = E.pf_gen_d;
    a.pf_fsrc = E.pf_fsrc;
    a.pf_fdst = E.pf_fdst;
    a.pf_is_mx = E.pf_is_mx;
    a.pf_nfetch = E.pf_nfetch;
    a.fbytes = E.fbytes;
    a.oracle_stats = E.oracle_stats_d;
    a.phase = phase;
    a.pin_mx_tau = E.oracle_pin_mx_tau;
    a.keep_gen = pre_stage2 ? 1 : 0;
    k_oracle_plan<<<1, 1024>>>(a);
    cudaEvent_t ev_s = pre_stage1 ? E.ev_pre_start : E.ev_pf_start;
    cudaEvent_t ev_d = pre_stage1 ? E.ev_pre_done  : E.ev_pf_done;
    CK(cudaEventRecord(ev_s, cudaStreamPerThread));
    CK(cudaStreamWaitEvent(E.pf_stream, ev_s, 0));
    k_fetch_oracle<<<std::clamp(E.oracle_fetch_blocks, 1, 16), 256, 0, E.pf_stream>>>(
        E.pf_fsrc, E.pf_fdst, E.pf_is_mx, E.pf_nfetch);
    CK(cudaEventRecord(ev_d, E.pf_stream));
}

void oracle_req_begin() {
    if (!E.oracle_ready || !E.oracle_rt) return;
    if (E.oracle_batch_io_h) {
        E.oracle_batch_io_h->pre_pos = -1;
        E.oracle_batch_io_h->pre_have_res = 0u;
    }
    CK(cudaMemset(E.oracle_stats_d, 0, 16 * sizeof(unsigned long long)));
    E.oracle_rt->reset_stats();
    E.oracle_rt->request_begin();
}

void oracle_req_end_and_log(size_t n_gen) {
    if (!E.oracle_ready || !E.oracle_rt) return;
    E.oracle_rt->request_end();
    unsigned long long ost[16] = {};
    CK(cudaMemcpy(ost, E.oracle_stats_d, sizeof(ost), cudaMemcpyDeviceToHost));
    const auto cst = E.oracle_rt->get_stats();
    const double pf_use_mb = (ost[7] * (double) NV_BYTES + ost[8] * (double) MX_BYTES + ost[9] * (double) NV_BYTES) / 1e6;
    const double pf_tot_mb = (ost[4] * (double) NV_BYTES + ost[5] * (double) MX_BYTES + ost[6] * (double) NV_BYTES) / 1e6;
    const double dem_mb = (ost[10] * (double) NV_BYTES + ost[11] * (double) MX_BYTES) / 1e6;
    std::fprintf(stderr,
                 "INK2_ORACLE_STATS gen=%zu coda_dead=%llu/%llu pre_dead=%llu/%llu pf_coda=%llu(+%llu hit)nv+%llu(+%llu hit)mx pf_pre=%llu(+%llu hit)nv dem=%llunv+%llumx pf_mb=%.1f useful_mb=%.1f wasted_mb=%.1f dem_mb=%.1f cpu_coda_us=%.1f cpu_pre_us=%.1f\n",
                 n_gen, ost[0], ost[0] + ost[1], ost[2], ost[2] + ost[3],
                 ost[4], ost[7], ost[5], ost[8], ost[6], ost[9], ost[10], ost[11],
                 pf_tot_mb, pf_use_mb, std::max(0.0, pf_tot_mb - pf_use_mb), dem_mb,
                 cst.coda_runs ? cst.coda_us_sum / cst.coda_runs : 0.0,
                 cst.pre_runs ? cst.pre_us_sum / cst.pre_runs : 0.0);
}

void moe(const Layer& Y, const float* x, const float* r, float* mhist, const float* mlp_conv, float* out,
         float* stack_out = nullptr) {
    k_gemv_bf16_rowblock<<<NE, 256>>>(Y.router.d, x, E.rl, H);
    if (E.rec_mode == 2)
        kb_router_forced_pos<<<1, 32>>>(E.rl, E.rec + (size_t) g_slot * E.ctx * TOPK, E.ids, E.wts, -2, E.d_pos);
    else
        k_router<<<1, NE>>>(E.rl, Y.router_bias, E.ids, E.wts);
    if (E.rec_mode == 1) k_rec_ids<<<1, TOPK>>>(E.ids, E.rec + (size_t) g_slot * E.ctx * TOPK, E.d_pos);
    const int ml = int(&Y - E.L);
    const int oi = ml < LOOP_BEGIN ? ml : (ml >= LOOP_END ? ml - NLOOP : -1);
    if (E.oracle_d) k_oracle_tap_moe<<<1, NE>>>(g_visit, oi, ml, E.ids, E.wts, E.rl, E.slot_of, E.oracle_d);
    if (E.oracle_ready && oi >= 0) k_oracle_rec_outer<<<1, TOPK>>>(oi, E.ids, E.oracle_rec_ids_d);
    const bool gf = E.gpu_fetch_active && E.fetch_layer[ml] && E.xsrc_d != nullptr;
    const bool run_cpu = cpu_active_for_decode() && !gf;
    if (run_cpu) expert_cpu_ring(ml, x);
    const bool use_cache = gf || (!E.cpu && E.offload);
    const int split_mode = (use_cache && g_split_fetch > 0 && !Y.ex.gg13 && E.fetch_stream != nullptr) ? g_split_fetch : 0;
    if (use_cache) {
        expert_cache(ml, E.ids, TOPK, split_mode);
        if (E.oracle_d && oi >= 0) k_oracle_tap_miss<<<1, 32>>>(oi, E.nfetch, E.oracle_d);
    }
    if (split_mode >= 2) {
        launch_moe_up(Y.ex, E.hit_ids, x);
        launch_moe_down(Y.ex, E.hit_ids);
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_partA, 0));
        launch_moe_up(Y.ex, E.miss_ids, x);
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_done, 0));
        launch_moe_down(Y.ex, E.miss_ids);
    } else if (split_mode == 1) {
        launch_moe_up(Y.ex, E.hit_ids, x);
        launch_moe_down(Y.ex, E.hit_ids);
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_done, 0));
        launch_moe_up(Y.ex, E.miss_ids, x);
        launch_moe_down(Y.ex, E.miss_ids);
    } else {
        launch_moe_up(Y.ex, E.ids, x);
        launch_moe_down(Y.ex, E.ids);
    }
    if (run_cpu) k_cpu_wait<<<TOPK, 256>>>(E.bell_d, E.home_d, E.d_cur, E.cpu_nodes, E.ey, E.sync,
                                            E.wait_ticks, E.d_pos, g_slot, E.ctx);
    k_moe_tail<<<(H + 255) / 256, 256>>>(E.ey, E.wts, mhist, mlp_conv, r, out, E.d_pos, stack_out);
}

// one layer application: input E.h, block states Bbuf[0..nB], output E.out + optional stack_out
void layer_forward(int l, Slot& S, int nB, const float* msgs, float* stack_out) {
    const Layer& Y = E.L[l];
    float* stack_h = E.Bbuf + (size_t) nB * H;
    const float *xq, *xk, *xv;
    if (Y.full) {
        if (!msgs) {   // l > 0 always (full layers are 5, 11, 17, 23)
            attnres(E.Bbuf, nB + 1, Y.attn_query, 3, nullptr, Y.q_norm, Y.k_norm, Y.v_norm, E.a);
            xq = E.a; xk = E.a + H; xv = E.a + 2 * H;
        } else {
            attnres(E.Bbuf, nB + 1, Y.attn_query, 3, E.a);
            const Gate* g3[3] = {&Y.gates[0], &Y.gates[1], &Y.gates[2]};
            const float* x3[3] = {E.a, E.a + H, E.a + 2 * H};
            const float* m3[3] = {msgs, msgs + H, msgs + 2 * H};
            float* y3[3] = {E.t[0], E.t[1], E.t[2]};
            const float* nw3[3] = {Y.q_norm, Y.k_norm, Y.v_norm};
            float* yn3[3] = {E.xq, E.xk, E.xv};
            message_gates(3, g3, x3, m3, y3, nw3, yn3);
            xq = E.xq; xk = E.xk; xv = E.xv;
        }
    } else if (!msgs) {
        if (l > 0) attnres(E.Bbuf, nB + 1, Y.attn_query, 1, nullptr, Y.attn_norm, nullptr, nullptr, E.xq);
        else rms(E.h, Y.attn_norm, E.xq);
        xq = xk = xv = E.xq;
    } else {
        attnres(E.Bbuf, nB + 1, Y.attn_query, 1, E.a);
        const Gate* g3[3] = {&Y.gates[0], &Y.gates[1], &Y.gates[2]};
        const float* x3[3] = {E.a, E.a, E.a};
        const float* m3[3] = {msgs, msgs + H, msgs + 2 * H};
        float* y3[3] = {E.t[0], E.t[1], E.t[2]};
        const float* nw3[3] = {Y.attn_norm, Y.attn_norm, Y.attn_norm};
        float* yn3[3] = {E.xq, E.xk, E.xv};
        message_gates(3, g3, x3, m3, y3, nw3, yn3);
        xq = E.xq; xk = E.xk; xv = E.xv;
    }
    attention(Y, S, xq, xk, xv);
    int ns;
    const float* r;
    if (l % BLOCK == 0) {   // block boundary: the residual restarts, B gains h (already at Bbuf[nB])
        k_attn_tail<<<H / 256, 256>>>(E.attn_out, S.ahist, Y.attn_conv, E.h, E.att2, E.Bbuf + (size_t) (nB + 1) * H, 1, E.d_pos);
        r = E.att2;
        ns = nB + 2;
    } else {
        k_attn_tail<<<H / 256, 256>>>(E.attn_out, S.ahist, Y.attn_conv, E.h, E.r, stack_h, 0, E.d_pos);
        r = E.r;
        ns = nB + 1;
    }
    if (!msgs) {
        attnres(E.Bbuf, ns, Y.mlp_query, 1, nullptr, Y.mlp_norm, nullptr, nullptr, E.mn);
    } else {
        attnres(E.Bbuf, ns, Y.mlp_query, 1, E.m);
        const Gate* g1[1] = {&Y.gates[3]};
        const float* x1[1] = {E.m};
        const float* m1[1] = {msgs + 3 * H};
        float* y1[1] = {E.t[3]};
        const float* nw1[1] = {Y.mlp_norm};
        float* yn1[1] = {E.mn};
        message_gates(1, g1, x1, m1, y1, nw1, yn1);
    }
    moe(Y, E.mn, r, S.mhist, Y.mlp_conv, E.out, stack_out);
}

// token tok's embedding row (host table, BF16 or Q8_0) as fp32
void embed_row(int tok, float* out) {
    if (!E.embed_q8.empty()) {
        const uint8_t* b = E.embed_q8.data() + (size_t) tok * (H / 32) * 34;
        for (int j = 0; j < H / 32; ++j, b += 34) {
            uint16_t hb;
            std::memcpy(&hb, b, 2);
            const float d = __half2float(*reinterpret_cast<const __half*>(&hb));
            for (int i = 0; i < 32; ++i) out[32 * j + i] = d * (float) (int8_t) b[2 + i];
        }
        return;
    }
    int i = 0;
#if defined(__AVX2__)
    const uint16_t* src = E.embed.data() + (size_t) tok * H;
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 16 <= H; i += 16) {
        const __m256i bf = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm256_storeu_ps(out + i, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, bf)));
        _mm256_storeu_ps(out + i + 8, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, bf)));
    }
#endif
    for (; i < H; ++i) {
        uint32_t u = (uint32_t) E.embed[(size_t) tok * H + i] << 16;
        std::memcpy(&out[i], &u, 4);
    }
}

// the token's embedding row (host table) into E.emb_in
void upload_embed(int tok) {
    float* dst = E.h_emb;
    if (!dst) { vec e(H); embed_row(tok, e.data()); CK(cudaMemcpyAsync(E.emb_in, e.data(), H * 4, cudaMemcpyHostToDevice)); return; }
    embed_row(tok, dst);
    CK(cudaMemcpyAsync(E.emb_in, dst, H * 4, cudaMemcpyHostToDevice));
}

// one token: embedding in E.emb_in, position in E.d_pos; writes E.logits.  Device work only (captured in a graph):
// the host-side pointer swaps are the same on every call (an even number), so a replay sees the same buffers.
// Sequential verification projects each token before the next step. The standalone verifier uses a small ring.
constexpr int FRING = 16;
__nv_bfloat16* g_fring = nullptr;   // [FRING][4][H]
__global__ void k_feat_store(const float* __restrict__ x, __nv_bfloat16* __restrict__ feat,
                             const int* __restrict__ d_pos, int tap, bool single = false) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = single ? 0 : d_pos ? *d_pos % FRING : blockIdx.y;
    if (i < H) feat[((size_t) row * 4 + tap) * H + i] = __float2bfloat16(x[(d_pos ? 0 : (size_t) row * H) + i]);
}
bool cpu_active_for_decode() {
    if (!E.cpu) return false;
    if (!E.gpu_fetch_active || E.nslot_nv < LOOP_NV_SLOTS) return true;
    for (int l = 0; l < NL; ++l)
        if ((l < LOOP_BEGIN || l >= LOOP_END) && !E.fetch_layer[l]) return true;
    return false;
}
__global__ void k_logits_argmax_partial(const float* __restrict__ lg, int n, float* pv, int* pi,
                                        const int* __restrict__ d_skip);
__global__ void kd_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int nb, int* out);
void forward_device() {
    const bool run_promote = cpu_active_for_decode();
    if (run_promote) promote_fork();
    rms(E.emb_in, E.embed_norm, E.h, H, E.Bbuf);
    int nB = 0, visit = 0;
    const bool orc_coda = E.oracle_ready && E.gpu_fetch_active && E.oracle_io_d && E.oracle_rt && E.oracle_rt->coda_enabled();
    const bool orc_pre  = E.oracle_ready && E.gpu_fetch_active && E.oracle_io_d && E.oracle_rt && E.oracle_rt->pre_enabled();
    const int coda_tap_v = E.oracle_rt ? (E.oracle_rt->coda_tap_index() == 3 ? 29 : 17) : 17;
    auto run = [&](int l, int slot, const float* msgs, bool keep_next = true) {
        g_slot = slot;
        g_visit = visit;
        if (g_fring && (visit == 5 || visit == 23 || visit == 41))
            k_feat_store<<<H / 256, 256>>>(E.h, g_fring, E.d_pos, visit == 5 ? 0 : visit == 23 ? 1 : 2, g_spec_sequential);
        ++visit;
        const int next_nB = nB + (l % BLOCK == 0 ? 1 : 0);
        float* stack_out = keep_next ? (E.Bbuf + (size_t) next_nB * H) : nullptr;
        layer_forward(l, E.S[slot], nB, msgs, stack_out);
        if (l % BLOCK == 0) ++nB;
        std::swap(E.h, E.out);
        if (E.oracle_d) {
            const int tap = g_visit == 5 ? 0 : g_visit == 17 ? 1 : g_visit == 23 ? 2 : g_visit == 29 ? 3 : g_visit == 35 ? 4 : g_visit == 41 ? 5 : -1;
            if (tap >= 0) k_oracle_tap_h<<<(H + 255) / 256, 256>>>(E.h, E.oracle_d->h[tap]);
        }
        if (orc_coda) {
            if (g_visit == 5) {
                k_oracle_tap_coda0<<<(H + 255) / 256, 256>>>(E.h, E.oracle_rec_ids_d, E.slot_of, E.oracle_io_d);
            } else if (g_visit == coda_tap_v) {
                k_oracle_tap_coda1<<<(H + 255) / 256, 256>>>(E.h, E.d_pos, E.oracle_coda_seq_d, E.oracle_io_d);
            } else if (g_visit == coda_tap_v + 1) {
                oracle_launch_plan(1);
            }
        }
    };
    for (int l = 0; l < LOOP_BEGIN; ++l) run(l, l, nullptr);
    const int npre = nB;
    copy(E.pre_h, E.h, H);
    copy(E.preB, E.Bbuf, (size_t) npre * H);
    for (int l = LOOP_BEGIN; l < LOOP_END; ++l) run(l, l, nullptr, l + 1 < LOOP_END);
    for (int p = 1; p < PASSES; ++p) {
        const int nprev = nB - (npre + 1);   // previous pass' block states after its first one, then its output h
        copy(E.prev_stack, E.Bbuf + (size_t) (npre + 1) * H, (size_t) nprev * H);
        copy(E.prev_stack + (size_t) nprev * H, E.h, H);
        copy(E.h, E.pre_h, H);
        copy(E.Bbuf, E.preB, (size_t) npre * H);
        copy(E.Bbuf + (size_t) npre * H, E.pre_h, H);
        nB = npre;
        attnres_groups(E.prev_stack, nprev + 1, E.msg_queries, NLOOP, E.msg_batch);
        for (int i = 0; i < NLOOP; ++i) {
            const bool keep_next = (p + 1 == PASSES) || (i + 1 < NLOOP);
            run(LOOP_BEGIN + i, NL + (p - 1) * NLOOP + i, E.msg_batch + (size_t) i * 4 * H, keep_next);
        }
    }
    if (orc_coda) CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_pf_done, 0));
    for (int l = LOOP_END; l < NL; ++l) run(l, l, nullptr);
    attnres(E.Bbuf, nB + 1, E.final_query, 1, nullptr, E.norm, nullptr, nullptr, E.mn);
    if (E.oracle_d) k_oracle_tap_h<<<(H + 255) / 256, 256>>>(E.mn, E.oracle_d->h[6]);
    if (g_fring) k_feat_store<<<H / 256, 256>>>(E.mn, g_fring, E.d_pos, 3, g_spec_sequential);
    if (orc_pre) {
        k_oracle_tap_pre<<<(H + 255) / 256, 256>>>(E.mn, E.oracle_rec_ids_d, E.slot_of, E.d_pos, E.oracle_pre_seq_d, E.oracle_io_d);
        const int pre_sl = std::clamp(E.oracle_pre_slice, 256, VOCAB - 256);
        gemv(E.unembed, E.mn, E.logits, pre_sl, 0, true);
        oracle_launch_plan(0);
        gemv(E.unembed, E.mn, E.logits + pre_sl, VOCAB - pre_sl, pre_sl, true);
    } else {
        gemv(E.unembed, E.mn, E.logits, VOCAB, 0, true);
    }
    if (E.d_argmax) {
        k_logits_argmax_partial<<<160, 256>>>(E.logits, VOCAB, E.am_v, E.am_i, E.d_pos + 1);
        kd_argmax_final<<<1, 256>>>(E.am_v, E.am_i, 160, E.d_argmax);
    }
    if (E.offload && E.cnt && g_place_freq) k_decay<<<(NL * NE + 255) / 256, 256>>>(E.cnt, NL * NE, g_decay);
    if (orc_pre) CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_pf_done, 0));
    if (run_promote) promote_join();
}
void capture_decode_graph() {
    if (!E.graph || E.exec) return;
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
    forward_device();
    CK(cudaStreamEndCapture(cudaStreamPerThread, &g));
    CK(cudaGraphInstantiate(&E.exec, g, 0));
}

// ---------------------------------------------------------------------------------------------------------------------
// Prefill: the prompt in chunks of up to TP tokens.  Same math as forward_device, row-batched: dense products as
// cuBLAS SGEMM (full FP32) on an fp32 copy of the BF16 matrix made per use, experts as kb_moe_gemm (weights decoded on
// the fly), attention tiled (kb_attn).  It fills the same KV / conv state as the one-token path, which then decodes.

struct RowWorkspace {
    float *x0, *h, *out, *B, *preB, *pre_h, *prev, *msgs, *a, *xq, *xk, *xv, *P, *kc, *vc, *rel, *att, *attn_out, *att2,
          *r, *m, *mn, *moe, *y2, *cat, *gdown, *gfg, *rl, *wts, *gu, *act, *ey, *lg;
    int *ids, *rows, *slot, *tile_e, *tile_r0, *ntiles, *eoff, *ecnt;
    __nv_bfloat16* feat = nullptr;
};
struct Prefill : RowWorkspace {
    int TP = 512;   // chunk capacity
    bool tc = false;   // --tc 1: fp16 tensor-core products (NVFP4 experts, attention proj / wo)
    cublasHandle_t cb = nullptr, cbh = nullptr;   // fp32 (pedantic) / fp16 tensor-op handles
    half *wh = nullptr, *xh = nullptr, *qh = nullptr;   // fp16 weight / activation / query scratch
    float* wf = nullptr;   // fp32 copy of one dense matrix (or a slice of the unembedding)
    size_t wf_cap = 0;
    int np_max = 0;
    // offload (expert_parts): copy stream, two staging halves with their batch tables (pinned host / device)
    cudaStream_t cs = nullptr;
    cudaEvent_t ev_free[2], ev_ready[2];
    uint8_t* stg[2];
    uint8_t* hstg[2] = {};
    size_t stg_half = 64ull << 20;
    unsigned stg_turn = 0;
    const uint8_t** ptab[2];
    const uint8_t** dtab[2];
    std::vector<int> nonres[NL];   // per layer, the experts not in the pools (refreshed at each prefill call)
    std::vector<int> verify_ids, verify_nonres;
    std::vector<uint8_t> verify_mask;
    bool verify_route_misses = false;
    size_t fbytes = 0;
    unsigned* verify_cpu_unique = nullptr;
    unsigned* verify_cpu_rows = nullptr;
    // speculative decoding (--spec): per chunk row, the drafter's target features [T][4][H] (h entering layer visits
    // 5, 23, 41, final normed output); verify mode: per-row greedy token into am[T] instead of the last row's logits
    int* am = nullptr;
    bool rows_argmax = false;
    float* rows_host = nullptr;   // rows_argmax + rows_copy (sampling): the rows' softcapped logits [T][VOCAB] (pinned)
    bool rows_copy = false;
    float *spm = nullptr, *spl = nullptr, *spo = nullptr;   // kb_attn_tc key splits (verify)
};
constexpr int SPLIT_MAX = 64;
#ifndef SPLIT_KEYS
#define SPLIT_KEYS 32
#endif
Prefill PF;
static_assert(HR >= KC + SMALL_T);
struct VerifyWorkspace : RowWorkspace {
    float *pm, *pl, *po;
    float* host_embed;
    float* host_logits;
    float* saved_logits;
    float* margin;
    int* best;
    unsigned long long* counts;
    uint8_t* hit;
    VerifyExpertJob* jobs;
    int* njobs;
} V;
enum class VerifyExpertKernel { native, grouped, gemv, prefill };
enum class VerifyFetchOrder { serial, early, overlap };
VerifyExpertKernel g_verify_kernel = VerifyExpertKernel::native;
VerifyFetchOrder g_verify_fetch = VerifyFetchOrder::overlap;
int g_verify_tile_rows = 0;

bool verify_exact() {
    return g_verify_kernel == VerifyExpertKernel::native || g_verify_kernel == VerifyExpertKernel::gemv;
}

void alloc_verify(int T) {
    const size_t before = g_vram;
    const size_t th = (size_t) T * H;
    V.x0 = dfloats(th);
    V.h = dfloats(th); V.out = dfloats(th);
    V.B = dfloats(8 * th); V.preB = dfloats(3 * th);
    V.pre_h = dfloats(th); V.prev = dfloats(4 * th); V.msgs = dfloats(4 * th);
    V.a = dfloats(4 * th); V.xq = V.a + 3 * th;
    V.m = V.a; V.mn = V.a + th; V.moe = V.a + 2 * th; V.y2 = V.a + 3 * th;
    V.xk = dfloats(th); V.xv = dfloats(th);
    V.kc = dfloats(T * KVD); V.vc = dfloats(T * KVD);
    V.att = dfloats(T * QD);
    V.attn_out = dfloats(th); V.att2 = dfloats(th); V.r = dfloats(th);
    const size_t logits = (size_t) T * VOCAB;
    const size_t a = (size_t) T * (PF.np_max + NQ * EXTENT);
    const size_t m = (size_t) T * TOPK * 3 * FF;
    float* region = dfloats(std::max({a, m, logits}));
    V.P = region; V.rel = region + T * PF.np_max;
    V.cat = region; V.gfg = region + 2 * th; V.gdown = region + 4 * th;
    V.gu = region; V.ey = region; V.act = region + (size_t) T * TOPK * 2 * FF;
    V.lg = region;
    V.saved_logits = dfloats(VOCAB);
    V.rl = dfloats(T * NE); V.wts = dfloats(T * TOPK);
    auto ints = [](size_t n) { return (int*) dalloc(n * sizeof(int)); };
    V.ids = ints((size_t) NCALLS * T * TOPK); V.rows = ints(T * TOPK); V.slot = ints(T * TOPK);
    V.tile_e = ints(T * TOPK); V.tile_r0 = ints(T * TOPK); V.ntiles = ints(1);
    V.eoff = ints(NE); V.ecnt = ints(NE); V.best = ints(T); V.margin = dfloats(T);
    V.feat = (__nv_bfloat16*) dalloc((size_t) T * 4 * H * sizeof(__nv_bfloat16));
    const size_t splits = (size_t) T * NQ * std::max(E.nchunk_slide, (E.ctx + CHUNK - 1) / CHUNK);
    V.pm = dfloats(splits); V.pl = dfloats(splits); V.po = dfloats(splits * HD);
    V.counts = (unsigned long long*) dalloc((size_t) NCALLS * VERIFY_VISIT_COUNTS * sizeof(unsigned long long));
    V.hit = (uint8_t*) dalloc(NE);
    V.jobs = (VerifyExpertJob*) dalloc(2 * T * TOPK * sizeof(VerifyExpertJob));
    V.njobs = ints(2);
    CK(cudaHostAlloc((void**) &V.host_embed, th * sizeof(float), cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &V.host_logits, logits * sizeof(float), cudaHostAllocDefault));
    std::fprintf(stderr, "INK2_VERIFY_MEMORY rows=%d device=%zu pinned=%zu\n",
                 T, g_vram - before, (th + logits) * sizeof(float));
}

// Elastic prompt buffers (--kv-grow with offload): the chunk-sized buffers over 8 MiB, the weight scratch, and the
// staging halves live in growable ranges, mapped while a prompt is read and unmapped after.
half* g_dq[2] = {nullptr, nullptr};   // decoded expert weights (fp16), two in turn
int g_dq_min = 4096;                  // INK2_DQ_MIN: prompt chunks from this size take the decode-once path (0: never); 3090 at 1024: 2154 -> 1769 tok/s, at 4096: 2652 -> 2941
bool g_pf_routed = false;   // this chunk runs through the decode cache (short chunks): no streaming
int g_pf_routed_max = 64;   // INK2_ROUTED_MAX: chunks of up to this many tokens fetch only the experts they route to
bool g_pf_elastic = false;
bool g_pf_route_active = false;
size_t g_pf_peak_mapped = 0;
std::vector<VRange> g_pfr;
std::vector<int> g_pfr_whole;    // 1: parts at offsets of the full --chunk (the region, the fp16 input thirds), mapped
                                 // whole; 2: the staging halves (whole, and not at all for a routed short prompt)
int g_pf_mapped_T = 0;
void* pf_alloc(size_t bytes, int whole = 0) {
    if (!g_pf_elastic || bytes < ((size_t) 8 << 20)) return dalloc(bytes);
    g_pfr.emplace_back();
    g_pfr.back().init(bytes);
    g_pfr_whole.push_back(whole);
    return g_pfr.back().ptr();
}
float* pf_floats(size_t n, int whole = 0) { return (float*) pf_alloc(n * 4, whole); }

// the shared region's phases laid out for a chunk of T tokens (P / rel, gu / ey / act, lg)
float* g_region = nullptr;
float* g_attn_moe_tmp = nullptr;
int g_cur_T = 0;
void pf_layout(int T) {
    g_cur_T = T;
    const size_t ES = (size_t) T * H;
    PF.P = g_region; PF.rel = g_region + (size_t) T * PF.np_max;
    PF.gu = g_region; PF.ey = g_region; PF.act = g_region + (size_t) T * TOPK * 2 * FF;
    PF.lg = g_region;
    PF.cat = g_region;
    PF.gfg = g_region + 2 * ES;
    PF.gdown = g_region + 4 * ES;
    PF.a = g_attn_moe_tmp;
    PF.xq = g_attn_moe_tmp + 3 * ES;
    PF.m = g_attn_moe_tmp;
    PF.mn = g_attn_moe_tmp + ES;
    PF.moe = g_attn_moe_tmp + 2 * ES;
    PF.y2 = g_attn_moe_tmp + 3 * ES;
    PF.x0 = PF.moe;
}

void alloc_prefill(bool full_wf = true) {
    g_pfr.reserve(64);
    const size_t T = PF.TP, TH = T * H;
    CK(cublasCreate(&PF.cb) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
    cublasSetStream(PF.cb, cudaStreamPerThread);
    cublasSetMathMode(PF.cb, CUBLAS_PEDANTIC_MATH);   // full FP32, no TF32 / reduced-precision shortcuts
    for (int l = 0; l < NL; ++l) PF.np_max = std::max(PF.np_max, E.L[l].proj.n);
    PF.wf_cap = (PF.tc && !full_wf) ? std::max<size_t>((size_t) NE * H, (size_t) GATE_RANK * 2 * H)
                                    : std::max((size_t) PF.np_max * H, (size_t) 8192 * H);
    PF.wf = pf_floats(PF.wf_cap, 1);
    PF.h = pf_floats(TH); PF.out = pf_floats(TH); PF.B = pf_floats(8 * TH); PF.preB = pf_floats(3 * TH);
    PF.pre_h = pf_floats(TH); PF.prev = pf_floats(4 * TH); PF.msgs = pf_floats(4 * TH);
    g_attn_moe_tmp = pf_floats(4 * TH);
    PF.xk = pf_floats(TH); PF.xv = pf_floats(TH);
    PF.kc = pf_floats(T * KVD); PF.vc = pf_floats(T * KVD); PF.att = pf_floats(((T + 63) / 64 * 64) * QD);
    PF.attn_out = pf_floats(TH); PF.att2 = pf_floats(TH); PF.r = pf_floats(TH);
    PF.rl = pf_floats(T * NE); PF.wts = pf_floats(T * TOPK);
    lat_alloc_prefill_vmm(T);
    cisa_alloc_prefill_vmm(T);
    // One region, phases with disjoint lifetimes (saves ~217 KB per chunk token, 445 MB at chunk 2048):
    //   attention: P [T][np_max], rel [T][NQ][EXTENT];  MoE: gu [T*TOPK][2FF] then ey (same rows, H = 2FF) after the
    //   SwiGLU has read gu, act [T*TOPK][FF] after gu;  after the last layer: lg [T][8192] (all-logits dumps only)
    static_assert(2 * FF == H, "ey aliases gu");
    const size_t att_n = T * ((size_t) PF.np_max + NQ * EXTENT), moe_n = T * TOPK * (size_t) 3 * FF;
    // (sub-buffers at offsets of the chunk being read, pf_layout: the region maps in proportion to the chunk)
    g_region = (float*) pf_alloc(std::max(std::max(att_n, moe_n), T * (size_t) 8192) * 4);
    pf_layout((int) T);
    auto ints = [](size_t n) { return (int*) dalloc(n * 4); };
    PF.ids = ints(T * TOPK); PF.rows = ints(T * TOPK); PF.slot = ints(T * TOPK);
    PF.verify_ids.resize(T * TOPK); PF.verify_mask.resize(NE);
    PF.tile_e = ints(T * TOPK / FM + NE); PF.tile_r0 = ints(T * TOPK / FM + NE); PF.ntiles = ints(1);
    PF.eoff = ints(NE); PF.ecnt = ints(NE);
    // the fp32 prompt attention needs 83 KB of shared memory: more than Turing's 64 KB (--tc 1 does not use it)
    if (!PF.tc && cudaFuncSetAttribute(kb_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) FA_SMEM) != cudaSuccess) {
        std::fprintf(stderr, "the fp32 prompt attention needs %zu bytes of shared memory, more than this card has: use --tc 1\n", FA_SMEM);
        std::exit(1);
    }
    if (E.offload) {
        CK(cudaStreamCreateWithFlags(&PF.cs, cudaStreamNonBlocking));
        for (int h = 0; h < 2; ++h) {
            CK(cudaEventCreateWithFlags(&PF.ev_free[h], cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&PF.ev_ready[h], cudaEventDisableTiming));
            PF.stg[h] = (uint8_t*) pf_alloc(PF.stg_half, 2);
            CK(cudaHostAlloc((void**) &PF.hstg[h], PF.stg_half, cudaHostAllocDefault));
            CK(cudaHostAlloc((void**) &PF.ptab[h], NE * sizeof(void*), cudaHostAllocDefault));
            PF.dtab[h] = (const uint8_t**) dalloc(NE * sizeof(void*));
        }
    }
    if (PF.tc) {
        CK(cublasCreate(&PF.cbh) == CUBLAS_STATUS_SUCCESS ? cudaSuccess : cudaErrorUnknown);
        cublasSetStream(PF.cbh, cudaStreamPerThread);
        PF.wh = (half*) pf_alloc((size_t) PF.np_max * H * 2, 1);
        if (g_is_gguf) for (auto& d : g_dq) d = (half*) dalloc((size_t) 2 * FF * H * 2);   // one expert part (w13: 2FF x H)
        PF.xh = (half*) pf_alloc(T * QD * 2);
        PF.qh = (half*) pf_alloc(((T + 63) / 64 * 64) * QD * 2);
    }
    // cuBLAS loads its kernels and workspace at the first call of each shape class: run them once now, before the
    // expert pools take the free memory (a first prompt after that would find only the reserve)
    {
        const int Tw[3] = {16, 256, PF.TP}, Nw[3] = {NE, H, QD};   // the buffers hold QD x QD and TP x QD
        const size_t big = (size_t) PF.TP * QD;
        float *a = nullptr, *w = nullptr, *c = nullptr;
        CK(cudaMalloc(&a, big * 4)); CK(cudaMalloc(&w, (size_t) QD * QD * 4)); CK(cudaMalloc(&c, big * 4));
        const float one = 1.0f, zero = 0.0f;
        for (int ti : Tw)
            for (int nw : Nw) {
                cublasSgemm(PF.cb, CUBLAS_OP_T, CUBLAS_OP_N, nw, ti, H, &one, w, H, a, H, &zero, c, nw);
                if (PF.tc)
                    cublasGemmEx(PF.cbh, CUBLAS_OP_T, CUBLAS_OP_N, nw, ti, H, &one, w, CUDA_R_16F, H, a, CUDA_R_16F, H, &zero, c,
                                 CUDA_R_32F, nw, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
        CK(cudaDeviceSynchronize());
        CK(cudaFree(a)); CK(cudaFree(w)); CK(cudaFree(c));
    }
}

// A chunk is read routed only if its pools can hold all its ids at once, so that no group's plan evicts an expert an
// earlier group of the chunk fetched (its tiles would be skipped): T x TOPK, plus the promotions in flight with the
// CPU experts, within the smaller pool.  CBA: counts ids, not distinct experts (a device count would cost a sync).
bool pf_routed_ok(int T) {
    if (!E.offload || E.lazy_experts || T > g_pf_routed_max) return false;
    const int need = T * TOPK + (E.cpu ? PMAX : 0);
    return need <= E.nslot_nv && (!E.nslot_mx || need <= E.nslot_mx);
}
// a chunk that streams after all (pf_map left the staging out, then a K/V growth shrank the pools): the staging halves
// mapped now, before forward_prefill reads what the pools hold
void pf_map_staging() {
    size_t add = 0;
    for (size_t i = 0; i < g_pfr.size(); ++i) if (g_pfr_whole[i] == 2) add += g_pfr[i].reserved - g_pfr[i].mapped;
    if (!add) return;
    CK(cudaDeviceSynchronize());
    const size_t keep = vram_keep(), fr = vram_free();
    if (fr < add + keep) pools_release((double) (add + keep - fr), "the staging");
    for (size_t i = 0; i < g_pfr.size(); ++i)
        if (g_pfr_whole[i] == 2 && !g_pfr[i].map_to(g_pfr[i].reserved)) { std::fprintf(stderr, "staging: out of VRAM\n"); std::exit(1); }
}
// the prompt buffers for chunks of T tokens (T <= --chunk): mapped, from the pools if VRAM is short
void pf_map(int T) {
    if (g_pfr.empty() || T <= g_pf_mapped_T) return;
    CK(cudaDeviceSynchronize());
    size_t add = 0;
    std::vector<size_t> want(g_pfr.size());
    for (size_t i = 0; i < g_pfr.size(); ++i) {
        const VRange& r = g_pfr[i];
        want[i] = g_pfr_whole[i] == 2 ? (pf_routed_ok(T) ? 0 : r.reserved)
                : g_pfr_whole[i] ? r.reserved : r.need(std::min(r.reserved, (size_t) ((double) r.reserved * (T + 64) / PF.TP)));
        if (want[i] > r.mapped) add += want[i] - r.mapped;
    }
    const size_t keep = vram_keep(), fr = vram_free();
    if (fr < add + keep) pools_release((double) (add + keep - fr), "the prompt buffers");
    for (size_t i = 0; i < g_pfr.size(); ++i)
        if (!g_pfr[i].map_to(want[i])) { std::fprintf(stderr, "prompt buffers: out of VRAM\n"); std::exit(1); }
    g_pf_mapped_T = T;
    size_t mapped = 0;
    for (const VRange& r : g_pfr) mapped += r.mapped;
    g_pf_peak_mapped = std::max(g_pf_peak_mapped, mapped);
    std::fprintf(stderr, "prefill workspace: chunk %d, mapped %zu MiB, peak %zu MiB\n", T, mapped >> 20,
                 g_pf_peak_mapped >> 20);
}
#include "ink2_grow_guard.cuh"
// the largest chunk (<= T, halving down to 256) whose prompt buffers and K/V growth leave each pool its FETCH_MAX
// slots: long contexts on a small card read the prompt in smaller chunks instead of stopping (g_pf_full: not even 256)
int pf_fit(int T, int pos0) {
    if (g_pfr.empty() || !E.offload) return T;
    for (;; T /= 2) {
        size_t want = 0, have = 0;
        for (size_t i = 0; i < g_pfr.size(); ++i) {
            const VRange& r = g_pfr[i];
            want += g_pfr_whole[i] == 2 ? (pf_routed_ok(T) ? 0 : r.reserved)
                  : g_pfr_whole[i] ? r.reserved : r.need(std::min(r.reserved, (size_t) ((double) r.reserved * (T + 64) / PF.TP)));
            have += r.mapped;
        }
        const int nc = std::min(E.ctx, (pos0 + T + E.grow_step - 1) / E.grow_step * E.grow_step);
        const double kv_add = E.grow && nc > E.kv_cells ? (double) (kv_mapped_for(nc) - kv_mapped_for(E.kv_cells)) : 0.0;
        const double deficit = kv_add + (double) want - (double) have + (double) vram_keep() - (double) vram_free() + 8.0 * g_vmm.gran;
        const bool fits = pools_keep_min(deficit);
        if (fits || T <= 256) { g_pf_full = !fits; return T; }
    }
}
// after a prompt: the buffers' memory back to the pools
void pf_unmap(bool refill) {
    if (g_pfr.empty() || !g_pf_mapped_T) return;
    const double t0 = now_ms();
    size_t unmapped = 0;
    for (const VRange& r : g_pfr) unmapped += r.mapped;
    const size_t reused0 = g_vmm_reused_bytes;
    const int nv0 = E.nslot_nv, mx0 = E.nslot_mx;
    CK(cudaDeviceSynchronize());
    for (auto& r : g_pfr) r.unmap_to(0);
    g_pf_mapped_T = 0;
    if (refill) slide_compact();
    pools_fill(false);
    if (refill) {
        const bool had_fetch = E.gpu_fetch_active;
        gpu_fetch_enable();
        if (E.nslot_nv > nv0 || E.nslot_mx > mx0) {
            std::fprintf(stderr, "pools: %d NVFP4 + %d MXFP8 slots (%.2f GiB)\n", E.nslot_nv, E.nslot_mx,
                         (E.nslot_nv * (double) ex_bytes(0) + E.nslot_mx * (double) MX_BYTES) / 1073741824.0);
        }
        refill_lazy_pool();
        if (had_fetch) gpu_fetch_rebuild();
        full_split_fit(std::max(0, g_slide_last_pos));
        capture_decode_graph();
        const double elapsed = now_ms() - t0;
        g_pf_route_active = false;
        std::fprintf(stderr,
                     "prefill->decode: released %zu MiB, reused %zu MiB, transition %.1f ms, experts %d + %d (%+d + %+d), graph %s, cached VMM %zu MiB\n",
                     unmapped >> 20, (g_vmm_reused_bytes - reused0) >> 20, elapsed, E.nslot_nv, E.nslot_mx,
                     E.nslot_nv - nv0, E.nslot_mx - mx0, E.exec ? "ready" : "off", g_vmm_cached_bytes >> 20);
    }
}
void pf_unmap() { pf_unmap(true); }

// tensor-core dense product: Y[t][0..n) = fp16(X[t]) . fp16(W rows [first, first + n))^T, fp32 accumulation.
// wcvt: convert W (whole matrix) into PF.wh first; xslot: which third of PF.xh holds X's fp16 copy
void gemv_multi(const DMat& W, int first, int n, const float* X, int ldx, float* Y, int ldy, int T);
void hgemm(const DMat& W, bool wcvt, int first, int n, const float* X, int ldx, int K, int xslot, float* Y, int ldy, int T) {
    if (T <= SMALL_T) { gemv_multi(W, first, n, X, ldx, Y, ldy, T); return; }
    if (wcvt) {
        const size_t nw = (size_t) W.n * W.k;
        if (W.q) kb_q8_to_f16<<<(unsigned) ((nw / 8 + 255) / 256), 256>>>(W.q, W.qs, PF.wh, nw / 8);
        else kb_bf16_to_f16<<<(unsigned) ((nw + 255) / 256), 256>>>(W.d, PF.wh, nw);
    }
    half* xh = PF.xh;   // sequential callers reuse the single scratch buffer
    const size_t nx = (size_t) T * K;
    kb_f32_to_f16<<<(unsigned) ((nx + 255) / 256), 256>>>(X, ldx, K, xh, nx);
    const float one = 1.0f, zero = 0.0f;
    if (cublasGemmEx(PF.cbh, CUBLAS_OP_T, CUBLAS_OP_N, n, T, K, &one, PF.wh + (size_t) first * K, CUDA_R_16F, K, xh,
                     CUDA_R_16F, K, &zero, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasGemmEx failed (%d x %d x %d)\n", n, T, K);
        std::exit(1);
    }
}

// rows [first, first + n) of W (BF16) into PF.wf as fp32
const float* wf32(const DMat& W, int first = 0, int n = -1) {
    if (n < 0) n = W.n - first;
    const size_t n8 = (size_t) n * W.k / 8;
    if ((size_t) n * W.k > PF.wf_cap) { std::fprintf(stderr, "wf32: %d x %d over the scratch\n", n, W.k); std::exit(1); }
    if (W.q) kb_q8_to_f32<<<(unsigned) ((n8 + 255) / 256), 256>>>(W.q + (size_t) first * W.k, W.qs + (size_t) first * (W.k / 32), PF.wf, n8);
    else kb_bf16_to_f32<<<(unsigned) ((n8 + 255) / 256), 256>>>(W.d + (size_t) first * W.k, PF.wf, n8);
    return PF.wf;
}
// Y[t][0..n) (row stride ldy) = X[t] (row stride ldx) . Wf[0..n)^T, Wf fp32 [n][K]
void sgemm(const float* Wf, int n, int K, const float* X, int ldx, float* Y, int ldy, int T) {
    const float one = 1.0f, zero = 0.0f;
    if (cublasSgemm(PF.cb, CUBLAS_OP_T, CUBLAS_OP_N, n, T, K, &one, Wf, K, X, ldx, &zero, Y, ldy) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasSgemm failed (%d x %d x %d)\n", n, T, K);
        std::exit(1);
    }
}
// rows [first, first + n) of W, T <= SMALL_T vectors
void gemv_multi(const DMat& W, int first, int n, const float* X, int ldx, float* Y, int ldy, int T) {
    if (draft_gemv_dispatch(W, first, n, X, ldx, Y, ldy, T)) return;
    if (W.fp8) {
        int R = 4;
        while (R > 1 && (n + 8 * R - 1) / (8 * R) < g_gemv_min_blocks) R /= 2;
        const unsigned g = (unsigned) ((n + 8 * R - 1) / (8 * R));
        const uint8_t* w = W.fp8 + (size_t) first * W.k;
        const float* s = W.fp8s + first;
        switch (R) {
        case 1: k_gemv_fp8_multi<1><<<g, 256>>>(w, s, X, ldx, Y, ldy, n, W.k, T); break;
        case 2: k_gemv_fp8_multi<2><<<g, 256>>>(w, s, X, ldx, Y, ldy, n, W.k, T); break;
        default: k_gemv_fp8_multi<4><<<g, 256>>>(w, s, X, ldx, Y, ldy, n, W.k, T);
        }
        return;
    }
    if (W.q) {   // CBA: Q8 (GGUF) rows read once per vector; a multi-vector Q8 GEMV if short GGUF chunks matter
        for (int t = 0; t < T; ++t) gemv(W, X + (size_t) t * ldx, Y + (size_t) t * ldy, n, first);
        return;
    }
    if (W.k == 64) {
        k_gemv_bf16_multi_k64<<<(unsigned) ((n + 31) / 32), 256>>>(W.d + (size_t) first * 64, X, ldx, Y, ldy, n, T);
        return;
    }
    if (n <= 256) {
        k_gemv_bf16_multi_rows<<<(unsigned) n, 256>>>(W.d + (size_t) first * W.k, X, ldx, Y, ldy, W.k, T);
        return;
    }
    int R = 4;   // as gemv(): fewer rows per warp while the grid is short
    while (R > 1 && (n + 8 * R - 1) / (8 * R) < g_gemv_min_blocks) R /= 2;
    const unsigned g = (unsigned) ((n + 8 * R - 1) / (8 * R));
    const uint16_t* w = W.d + (size_t) first * W.k;
    switch (R) {
    case 1: k_gemv_bf16_multi<1><<<g, 256>>>(w, X, ldx, Y, ldy, n, W.k, T); break;
    case 2: k_gemv_bf16_multi<2><<<g, 256>>>(w, X, ldx, Y, ldy, n, W.k, T); break;
    default: k_gemv_bf16_multi<4><<<g, 256>>>(w, X, ldx, Y, ldy, n, W.k, T);
    }
}
void gemm(const DMat& W, const float* X, int ldx, float* Y, int ldy, int T) {
    if (T <= SMALL_T) { gemv_multi(W, 0, W.n, X, ldx, Y, ldy, T); return; }
    sgemm(wf32(W), W.n, W.k, X, ldx, Y, ldy, T);
}

void message_gate_b(RowWorkspace& w, const Gate& g, const float* x, int sx, const float* m, int sm, const float* nw, float* yn, int T, bool verify) {
    kb_rms2<<<dim3(2, T), 512>>>(x, sx, m, sm, w.cat);
    if (verify) {
        k_gemv_bf16_multi_rows<<<GATE_RANK, 256>>>(g.down.d, w.cat, 2 * H, w.gdown, GATE_RANK, 2 * H, T, true);
    } else {
        gemm(g.down, w.cat, 2 * H, w.gdown, GATE_RANK, T);
    }
    gemm(g.fg, w.gdown, GATE_RANK, w.gfg, 2 * H, T);
    kb_gate_mix_rms<<<T, 512>>>(x, sx, m, sm, w.gfg, nw, yn);
}

void conv_b(const float* x, int sx, float* hist, const float* w, const float* dw, float* y, int sy, int C, int T, int pos0) {
    kb_conv<<<dim3(C / 256, T), 256>>>(x, sx, hist, w, dw, y, sy, C, pos0);
    kb_hist_store<<<dim3(C / 256, std::min(HR, T)), 256>>>(x, sx, hist, C, T, pos0);
}

#include "ink2_latent.cuh"
#include "ink2_cisa.cuh"

void attention_b(RowWorkspace& w, const Layer& Y, Slot& S, const float* xq, int sq, const float* xk, int sk, const float* xv, int sv,
                 int T, int pos0, bool verify) {
    const int np = Y.proj.n;
    float* P = w.P;
    const bool tc = PF.tc && !verify;
    if (tc) {
        if (xq == xk && xk == xv && sq == sk && sk == sv) {
            hgemm(Y.proj, true, 0, np, xq, sq, H, 0, P, np, T);
        } else {
            hgemm(Y.proj, true, 0, OFF_K, xq, sq, H, 0, P, np, T);
            hgemm(Y.proj, false, Y.off_k, Y.n_k, xk, sk, H, 1, P + Y.off_k, np, T);
            hgemm(Y.proj, false, Y.off_v, Y.n_v, xv, sv, H, 2, P + Y.off_v, np, T);
        }
    }
    const float* W = tc || T <= SMALL_T ? nullptr : wf32(Y.proj);
    if (tc) {
    } else if (T <= SMALL_T) {
        if (xq == xk && xk == xv && sq == sk && sk == sv) {
            gemv_multi(Y.proj, 0, np, xq, sq, P, np, T);
        } else {
            gemv_multi(Y.proj, 0, OFF_K, xq, sq, P, np, T);
            gemv_multi(Y.proj, Y.off_k, Y.n_k, xk, sk, P + Y.off_k, np, T);
            gemv_multi(Y.proj, Y.off_v, Y.n_v, xv, sv, P + Y.off_v, np, T);
        }
    } else if (xq == xk && xk == xv && sq == sk && sk == sv) {
        sgemm(W, np, H, xq, sq, P, np, T);
    } else {
        sgemm(W, OFF_K, H, xq, sq, P, np, T);
        sgemm(W + (size_t) Y.off_k * H, Y.n_k, H, xk, sk, P + Y.off_k, np, T);
        sgemm(W + (size_t) Y.off_v * H, Y.n_v, H, xv, sv, P + Y.off_v, np, T);
    }
    kb_head_clip<<<dim3(NQ, T), 128>>>(P, np, Y.q_scale, HD, QK_CLIP, Y.full, pos0);
    const bool latent = Y.full && lat_direct_slot(g_slot);
    if (E.kvm == 3 && !latent) kb_wht<<<dim3(NQ, T), 128>>>(P, np);
    float *k = P + Y.off_k, *v = P + Y.off_v;
    if (Y.full) {
        conv_b(k, np, S.khist, Y.k_static, k + KVD, w.kc, KVD, KVD, T, pos0);
        conv_b(v, np, S.vhist, Y.v_static, v + KVD, w.vc, KVD, KVD, T, pos0);
    } else {
        conv_b(k, np, S.khist, Y.k_conv, nullptr, w.kc, KVD, KVD, T, pos0);
        conv_b(v, np, S.vhist, Y.v_conv, nullptr, w.vc, KVD, KVD, T, pos0);
    }
    if (!latent) kb_kv_store<<<dim3(NKV, T), HD>>>(w.kc, w.vc, S.K, S.V, S.ksc, S.vsc, S.cap, pos0);
    kb_head_clip<<<dim3(NQ, T), 128>>>(P + OFF_REL, np, Y.rel_scale, DREL, REL_CLIP, Y.full, pos0);
    kb_rel_logits<<<dim3(NQ, T), 256>>>(P + OFF_REL, np, Y.rel_proj, w.rel);
    if (verify) {
        const int ns = S.full ? E.nchunk_full : E.nchunk_slide;
        if (S.full)
            k_attn_partial_gqa<CHUNK, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, 0, E.d_pos, V.pm, V.pl, V.po, np);
        else
            k_attn_partial_gqa<CHUNK_SLIDE, true><<<dim3(NKV, ns, T), 128>>>(P, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, WINDOW, E.d_pos, V.pm, V.pl, V.po, np);
        k_attn_merge<true><<<dim3(NQ, T), HD>>>(V.pm, V.pl, V.po, ns, P + OFF_SINK, P + OFF_GATE, w.att, np);
        gemm(Y.wo, w.att, QD, w.attn_out, H, T);
        return;
    }
    if (latent) {
        lat_prefill_attn(PF.cb, g_slot, S, P, np, w.kc, w.vc, w.rel, T, pos0, w.att);
    } else if (Y.full && cisa_prefill_raw(PF.cbh ? PF.cbh : PF.cb, g_slot, S, P, np, w.rel, T, pos0, w.att)) {
        // Sparse prefill has already accumulated attention.
    } else if (tc) {
        const size_t nqh = (size_t) T * QD;
        kb_f32_to_f16<<<(unsigned) ((nqh + 255) / 256), 256>>>(P, np, QD, PF.qh, nqh);
        // verify blocks: the keys split over blocks (8 blocks would walk the whole context otherwise)
        int ns = 1;
        if (T <= SMALL_T && PF.spo) {   // graph (pos0 < 0): a fixed count, the kernel spreads the keys it finds
            const int nk = pos0 < 0 ? (S.full ? E.ctx : WINDOW + T) : pos0 + T - (S.full ? 0 : std::max(0, pos0 - WINDOW + 1));
            ns = std::min(SPLIT_MAX, std::max(1, nk / SPLIT_KEYS));
        }
        kb_attn_tc<<<dim3((T + AQ - 1) / AQ, NKV, ns), 128 * NREP>>>(PF.qh, P, np, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap,
                                                                 S.full ? 0 : WINDOW, pos0, T, w.att, ns, PF.spm,
                                                                 PF.spl, PF.spo);
        if (ns > 1) kb_attn_merge_split<<<dim3(NQ, T), HD>>>(PF.spm, PF.spl, PF.spo, ns, w.att);
    } else {
        kb_attn<<<dim3((T + FQ - 1) / FQ, NQ), 256, FA_SMEM>>>(P, np, S.K, S.V, S.ksc, S.vsc, w.rel, S.cap, S.full ? 0 : WINDOW, pos0,
                                                             T, w.att);
    }
    if (!latent) {
        if (kv_rot_v(E.kvm)) kb_wht<<<dim3(NQ, T), 128>>>(w.att, QD);
        kb_mul_sigmoid<<<dim3(QD / 256, T), 256>>>(w.att, P + OFF_GATE, np);
    }
    if (tc) hgemm(Y.wo, true, 0, H, w.att, QD, QD, 0, w.attn_out, H, T);
    else gemm(Y.wo, w.att, QD, w.attn_out, H, T);
}

// Offloaded prefill: the expert cache is frozen during a prefill (a chunk touches nearly every expert, an LRU would
// only thrash).  A grouped product runs once over the resident experts (the decode tables, null = not resident:
// tiles skipped), then over the others in batches streamed into two staging halves on PF.cs (copy of batch b + 1
// overlapping the product of batch b).  Each row still sees exactly its expert's weights: bit-identical.
// part B (w2) is streamed after the SwiGLU, separately from part A (w13): each byte crosses PCIe once per layer call.
// Persistent worker pool for cold prefill staging copies (avoids thread create/join per batch).
struct CopyPool {
    static constexpr int NW = 3;
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::function<void(int)> task;
    int total = 0;
    uint64_t gen = 0;
    int done = 0;
    bool stop = false;
    std::vector<std::thread> ths;
    CopyPool() {
        ths.reserve(NW);
        for (int w = 0; w < NW; ++w) {
            ths.emplace_back([this, w]() {
                uint64_t seen = 0;
                for (;;) {
                    std::function<void(int)> fn;
                    int n = 0;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&] { return stop || gen != seen; });
                        if (stop) return;
                        seen = gen;
                        fn = task;
                        n = total;
                    }
                    const int nth = NW + 1, j0 = (n * (w + 1)) / nth, j1 = (n * (w + 2)) / nth;
                    for (int j = j0; j < j1; ++j) fn(j);
                    std::lock_guard<std::mutex> lk(mu);
                    if (++done == NW) cv_done.notify_one();
                }
            });
        }
    }
    ~CopyPool() {
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv_work.notify_all();
        for (auto& t : ths) t.join();
    }
    template <class Fn>
    void run(int n, Fn&& fn) {
        if (n < 4) {
            for (int j = 0; j < n; ++j) fn(j);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            task = [&](int j) { fn(j); };
            total = n;
            done = 0;
            ++gen;
        }
        cv_work.notify_all();
        const int j1 = n / (NW + 1);
        for (int j = 0; j < j1; ++j) fn(j);
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [&] { return done == NW; });
        task = {};
    }
};
template <class Fn>
void copy_parallel_batch(int n, Fn&& fn) {
    static CopyPool pool;
    pool.run(n, std::forward<Fn>(fn));
}

// The regular lazy prefill streams every nonresident expert. DSpark verification streams only its routed misses.
template <class F> void expert_parts(int l, bool partB, F launch) {
    const Experts& X = E.L[l].ex;
    launch(partB ? X.tB : X.tA);
    if (!E.offload || g_pf_routed || (PF.rows_argmax && E.cpu)) return;
    const auto& nonres = PF.verify_route_misses ? PF.verify_nonres : PF.nonres[l];
    const size_t eb = ex_bytes(l), part = partB ? eb - ex_partA(l) : ex_partA(l), off = partB ? ex_partA(l) : 0;
    const int per = (int) (PF.stg_half / part);
    for (int b0 = 0, bi = 0; b0 < (int) nonres.size(); b0 += per, ++bi) {
        const int h = PF.stg_turn++ & 1, n = std::min(per, (int) nonres.size() - b0);
        CK(cudaStreamWaitEvent(PF.cs, PF.ev_free[h], 0));
        CK(cudaEventSynchronize(PF.ev_ready[h]));   // the previous table copy out of ptab[h] is done
        const uint8_t** tab = PF.ptab[h];
        std::fill(tab, tab + NE, nullptr);
        if (E.lazy_experts) {
            bool all_pinned = E.pinned_host_experts != nullptr;
            if (all_pinned) {
                for (int j = 0; j < n; ++j) {
                    const ink2cpu::ExpertParts& p = E.expert_parts[(size_t) l * NE + nonres[b0 + j]];
                    const uint8_t* w = partB ? p.w2 : p.w13;
                    const uint8_t* s = partB ? p.s2 : p.s13;
                    const size_t nw = partB ? p.w2_bytes : p.w13_bytes;
                    const size_t ns = partB ? p.s2_bytes : p.s13_bytes;
                    if (nw + ns != part || s != w + nw ||
                        w < E.pinned_host_experts || w + part > E.pinned_host_experts + E.pinned_host_expert_bytes) {
                        all_pinned = false;
                        break;
                    }
                }
            }
            if (all_pinned) {
                for (int j = 0; j < n; ++j) {
                    const int e = nonres[b0 + j];
                    const ink2cpu::ExpertParts& p = E.expert_parts[(size_t) l * NE + e];
                    uint8_t* d = PF.stg[h] + (size_t) j * part;
                    CK(cudaMemcpyAsync(d, partB ? p.w2 : p.w13, part, cudaMemcpyHostToDevice, PF.cs));
                    tab[e] = d;
                }
            } else {
                copy_parallel_batch(n, [&](int j) {
                    const int e = nonres[b0 + j];
                    const ink2cpu::ExpertParts& p = E.expert_parts[(size_t) l * NE + e];
                    uint8_t* src = PF.hstg[h] + (size_t) j * part;
                    const uint8_t* w = partB ? p.w2 : p.w13;
                    const uint8_t* s = partB ? p.s2 : p.s13;
                    const size_t nw = partB ? p.w2_bytes : p.w13_bytes;
                    const size_t ns = partB ? p.s2_bytes : p.s13_bytes;
                    if (nw + ns != part) { std::fprintf(stderr, "layer %d expert %d: prefill source size mismatch\n", l, e); std::exit(1); }
                    std::memcpy(src, w, nw);
                    std::memcpy(src + nw, s, ns);
                });
                for (int j = 0; j < n; ++j) tab[nonres[b0 + j]] = PF.stg[h] + (size_t) j * part;
                CK(cudaMemcpyAsync(PF.stg[h], PF.hstg[h], (size_t) n * part, cudaMemcpyHostToDevice, PF.cs));
            }
        } else {
            for (int j = 0; j < n; ++j) {
                const int e = nonres[b0 + j];
                uint8_t* d = PF.stg[h] + (size_t) j * part;
                CK(cudaMemcpyAsync(d, E.xh[(size_t) l * NE + e] + off, part, cudaMemcpyHostToDevice, PF.cs));
                tab[e] = d;
            }
        }
        // the batch table rides on the copy stream too (pinned slot per half, reused once ev_free[h] has fired)
        CK(cudaMemcpyAsync(PF.dtab[h], PF.ptab[h], NE * sizeof(void*), cudaMemcpyHostToDevice, PF.cs));
        CK(cudaEventRecord(PF.ev_ready[h], PF.cs));
        CK(cudaStreamWaitEvent(cudaStreamPerThread, PF.ev_ready[h], 0));
        launch(PF.dtab[h]);
        CK(cudaEventRecord(PF.ev_free[h], cudaStreamPerThread));
        PF.fbytes += (size_t) n * part;
    }
}

// GGUF grouped products (prompt), runtime type -> kernel
template <bool PERM>
void gg_gemm(int t, bool tc, int maxt, const void* A, int lda, const int* rows, const uint8_t* const* tab, size_t rb,
             float* C, int N, int K) {
#define GGA PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff, PF.ecnt, C, N, K
    if (tc) {
        const dim3 g((unsigned) maxt, (unsigned) (N / TN));
        const half* a = (const half*) A;
        switch (t) {
        case GG_IQ3_S: kb_moe_gemm_tc_gg<GG_IQ3_S, PERM><<<g, 256>>>(a, lda, tab, rb, GGA); break;
        case GG_IQ4_NL: kb_moe_gemm_tc_gg<GG_IQ4_NL, PERM><<<g, 256>>>(a, lda, tab, rb, GGA); break;
        default: kb_moe_gemm_tc_gg<GG_Q8_0, PERM><<<g, 256>>>(a, lda, tab, rb, GGA);
        }
    } else {
        const dim3 g((unsigned) maxt, (unsigned) (N / FN));
        const float* a = (const float*) A;
        switch (t) {
        case GG_IQ3_S: kb_moe_gemm_gg<GG_IQ3_S, PERM><<<g, 256>>>(a, lda, rows, tab, rb, GGA); break;
        case GG_IQ4_NL: kb_moe_gemm_gg<GG_IQ4_NL, PERM><<<g, 256>>>(a, lda, rows, tab, rb, GGA); break;
        default: kb_moe_gemm_gg<GG_Q8_0, PERM><<<g, 256>>>(a, lda, rows, tab, rb, GGA);
        }
    }
#undef GGA
}

template <bool UP, int MAX_ROWS>
void verify_expert_launch(const Experts& X, RowWorkspace& w, int nr, int side) {
    constexpr int outputs = UP ? 2 * FF : H;
    const auto* tab = UP ? X.tA : X.tB;
    const float* input = UP ? w.mn : w.act;
    float* output = UP ? w.act : w.ey;
    const auto* jobs = V.jobs + side * nr;
    const int* count = V.njobs + side;
    const int per_block = X.nvfp4 ? (UP ? 16 : 48) : 8;
    auto kernel = X.nvfp4 ? k_verify_expert_u2<true, UP, MAX_ROWS> : k_verify_expert_u2<false, UP, MAX_ROWS>;
    kernel<<<dim3(outputs / per_block, nr), 128>>>(tab, UP ? X.f13 : X.f2, input, w.rows, jobs, count, output);
}

template <int MAX_ROWS>
void moe_verify_native(RowWorkspace& w, const Experts& X, int T, int nr, const uint8_t* hit) {
    verify_expert_launch<true, MAX_ROWS>(X, w, nr, 0);
    if (hit && g_verify_fetch == VerifyFetchOrder::early) {
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_partA, 0));
        verify_expert_launch<true, MAX_ROWS>(X, w, nr, 1);
    }
    verify_expert_launch<false, MAX_ROWS>(X, w, nr, 0);
    if (hit) {
        if (g_verify_fetch == VerifyFetchOrder::overlap) {
            CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_partA, 0));
            verify_expert_launch<true, MAX_ROWS>(X, w, nr, 1);
        }
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_done, 0));
        verify_expert_launch<false, MAX_ROWS>(X, w, nr, 1);
    }
    kb_combine<<<dim3(H / 256, T), 256>>>(w.ey, w.slot, w.wts, w.moe);
}

void moe_verify(RowWorkspace& w, const Layer& Y, int T, int visit) {
    const int l = int(&Y - E.L);
    const auto& X = Y.ex;
    k_gemv_bf16_multi_rows<<<NE, 256>>>(Y.router.d, w.mn, H, w.rl, NE, H, T, true);
    const int nr = T * TOPK;
    int* routes = w.ids + visit * nr;
    k_router<<<T, NE>>>(w.rl, Y.router_bias, routes, w.wts);
    const bool core = l >= LOOP_BEGIN && l < LOOP_END;
    auto* counts = V.counts + VERIFY_VISIT_COUNTS * visit;
    const uint8_t* filter = core ? nullptr : V.hit;
    if (g_verify_kernel == VerifyExpertKernel::native) {
        const bool split = !core && g_verify_fetch != VerifyFetchOrder::serial;
        const auto* hit = split ? V.hit : nullptr;
        const int tile_rows = g_verify_tile_rows ? g_verify_tile_rows : (T <= 4 ? 2 : 3);
        const int max_rows = std::min(T, tile_rows);
        const VerifyExpertPlan plan{V.jobs, V.njobs, max_rows, split, counts};
        if (core) k_verify_expert_jobs<<<1, NE>>>(routes, nr, w.rows, w.slot, plan);
        else expert_cache(l, routes, nr, split ? 2 : 0, counts, V.hit, plan, w.rows, w.slot);
        switch (max_rows) {
            case 1: moe_verify_native<1>(w, X, T, nr, hit); break;
            case 2: moe_verify_native<2>(w, X, T, nr, hit); break;
            case 3: moe_verify_native<3>(w, X, T, nr, hit); break;
            case 4: moe_verify_native<4>(w, X, T, nr, hit); break;
        }
        return;
    }
    const bool split = !core && g_verify_kernel == VerifyExpertKernel::grouped;
    if (!core) expert_cache(l, routes, nr, split ? 2 : 0, counts, V.hit);
    kb_moe_plan<<<1, 128>>>(routes, T, w.rows, w.slot, w.tile_e, w.tile_r0, w.ntiles, w.eoff, w.ecnt, nullptr, l,
                           core ? counts : nullptr);
    if (g_verify_kernel == VerifyExpertKernel::gemv) {
        for (int t = 0; t < T; ++t) {
            const int* ids = routes + t * TOPK;
            launch_moe_up(X, ids, w.mn + (size_t) t * H);
            launch_moe_down(X, ids);
            copy(w.ey + (size_t) t * TOPK * H, E.ey, TOPK * H);
        }
        kb_combine<<<dim3(H / 256, T), 256>>>(w.ey, nullptr, w.wts, w.moe);
        return;
    }
    if (g_verify_kernel == VerifyExpertKernel::prefill) {
        auto gemm = X.nvfp4 ? kb_moe_gemm<true> : kb_moe_gemm<false>;
        gemm<<<dim3(nr, 2 * FF / FN), 256>>>(w.mn, H, w.rows, X.tA, X.f13, w.tile_e, w.tile_r0, w.ntiles,
                                            w.eoff, w.ecnt, w.gu, 2 * FF, H);
        kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(w.gu, w.act, nr);
        gemm<<<dim3(nr, H / FN), 256>>>(w.act, FF, nullptr, X.tB, X.f2, w.tile_e, w.tile_r0, w.ntiles,
                                       w.eoff, w.ecnt, w.ey, H, FF);
        kb_combine<<<dim3(H / 256, T), 256>>>(w.ey, w.slot, w.wts, w.moe);
        return;
    }
    const int rr = g_grp_r == 1 || g_grp_r == 2 ? g_grp_r : 4;
    auto grouped = rr == 1 ? (X.nvfp4 ? k_moe_gemv_grp<true, 1> : k_moe_gemv_grp<false, 1>)
                 : rr == 2 ? (X.nvfp4 ? k_moe_gemv_grp<true, 2> : k_moe_gemv_grp<false, 2>)
                           : (X.nvfp4 ? k_moe_gemv_grp<true, 4> : k_moe_gemv_grp<false, 4>);
    auto up = [&](bool hit) {
        grouped<<<dim3(2 * FF / (8 * rr), nr), 256>>>(w.mn, H, w.rows, X.tA, X.f13, w.tile_e, w.tile_r0, w.ntiles,
                                                    w.eoff, w.ecnt, w.gu, 2 * FF, H, filter, hit);
    };
    auto down = [&](bool hit) {
        grouped<<<dim3(H / (8 * rr), nr), 256>>>(w.act, FF, nullptr, X.tB, X.f2, w.tile_e, w.tile_r0, w.ntiles,
                                               w.eoff, w.ecnt, w.ey, H, FF, filter, hit);
    };
    up(true);
    if (!core) {
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_partA, 0));
        up(false);
    }
    kb_swiglu<<<(nr * FF + 255) / 256, 256>>>(w.gu, w.act, nr);
    down(true);
    if (!core) {
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_fetch_done, 0));
        down(false);
    }
    kb_combine<<<dim3(H / 256, T), 256>>>(w.ey, w.slot, w.wts, w.moe);
}

void moe_b(const Layer& Y, const float* x, float* out, int T, int pos0) {
    gemm(Y.router, x, H, PF.rl, NE, T);
    if (E.rec_mode == 2)
        kb_router_forced_pos<<<T, 32>>>(PF.rl, E.rec + (size_t) g_slot * E.ctx * TOPK, PF.ids, PF.wts, pos0, nullptr);
    else
        k_router<<<T, NE>>>(PF.rl, Y.router_bias, PF.ids, PF.wts);
    if (E.rec_mode == 1)
        kb_rec_ids<<<(T * TOPK + 255) / 256, 256>>>(PF.ids, E.rec + (size_t) g_slot * E.ctx * TOPK, T, pos0);
    const Experts& X = Y.ex;
    const int l = int(&Y - E.L);
    const bool cpu_verify = PF.rows_argmax && E.cpu && E.lazy_experts;
    PF.verify_route_misses = E.lazy_experts && PF.rows_argmax && !cpu_verify;
    PF.verify_nonres.clear();
    if (PF.verify_route_misses) {
        CK(cudaMemcpy(PF.verify_ids.data(), PF.ids, (size_t) T * TOPK * sizeof(int), cudaMemcpyDeviceToHost));
        std::fill(PF.verify_mask.begin(), PF.verify_mask.end(), 0);
        for (int e : PF.nonres[int(&Y - E.L)]) PF.verify_mask[e] = 1;
        for (int i = 0; i < T * TOPK; ++i) {
            const int e = PF.verify_ids[i];
            if (!PF.verify_mask[e]) continue;
            PF.verify_mask[e] = 0;
            PF.verify_nonres.push_back(e);
        }
    }
    kb_moe_plan<<<1, 1024>>>(PF.ids, T, PF.rows, PF.slot, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff, PF.ecnt,
                             g_pf_route_active && !PF.rows_argmax ? E.prefill_routes : nullptr, l);
    if (cpu_verify) k_cache_cpu_batch<<<1, 256>>>(l, T, PF.ids, PF.slot, x, X.tA, E.bell_d, E.cpu_nodes, E.d_seq,
                                                  E.d_cur, PF.verify_cpu_unique, PF.verify_cpu_rows);
    const int nr = T * TOPK, maxt = nr / FM + NE;
    // A short chunk uses few experts: it makes the ones it routes to resident through the decode cache (groups of 8
    // tokens: at most 64 misses per plan) instead of streaming every expert the pools do not hold.
    // (g_pf_routed: set per chunk by forward_prefill; the small-T path below caches its own experts)
    if (g_pf_routed && !(T <= SMALL_T && !X.gg13))
        for (int t0 = 0; t0 < T; t0 += 8) expert_cache(l, PF.ids + (size_t) t0 * TOPK, std::min(8, T - t0) * TOPK);
    if (T <= SMALL_T && !X.gg13) {   // offload: the verify's experts through the decode cache (T x TOPK ids), not the staging
        if (E.offload && !E.lazy_experts) expert_cache(l, PF.ids, T * TOPK);
        const int RR = g_grp_r;
        auto g = RR == 2 ? (X.nvfp4 ? k_moe_gemv_grp<true, 2> : k_moe_gemv_grp<false, 2>)
                         : RR == 1 ? (X.nvfp4 ? k_moe_gemv_grp<true, 1> : k_moe_gemv_grp<false, 1>)
                                   : (X.nvfp4 ? k_moe_gemv_grp<true, 4> : k_moe_gemv_grp<false, 4>);
        auto parts = [&](bool partB, auto launch) {
            if (E.offload && !E.lazy_experts) launch(partB ? X.tB : X.tA);
            else expert_parts(l, partB, launch);
        };
        parts(false, [&](const uint8_t* const* t) {
            g<<<dim3(2 * FF / (8 * RR), maxt), 256>>>(x, H, PF.rows, t, X.f13, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                                 PF.ecnt, PF.gu, 2 * FF, H, nullptr, false);
        });
        kb_swiglu<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, PF.act, nr);
        parts(true, [&](const uint8_t* const* t) {
            g<<<dim3(H / (8 * RR), maxt), 256>>>(PF.act, FF, nullptr, t, X.f2, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                            PF.ecnt, PF.ey, H, FF, nullptr, false);
        });
    } else if (X.gg13 && PF.tc && g_dq_min > 0 && T >= g_dq_min) {
        // decode-once: per expert with rows, its part decoded to fp16 and one cuBLAS GEMM over its rows (the row
        // counts are read back).  The non-resident experts' copies into the two staging halves are queued before the
        // read-back (they do not depend on it), so they overlap the layer's attention.
        half* ah = reinterpret_cast<half*>(PF.act);
        kb_gather_h<<<nr, 256>>>(x, PF.rows, ah);
        const auto& nr_list = PF.nonres[l];
        const bool stream = E.offload && !g_pf_routed && !nr_list.empty();
        const size_t eb = ex_bytes(l), partA = ex_partA(l), partB = eb - partA;
        const int perA = (int) (PF.stg_half / partA), perB = (int) (PF.stg_half / partB);
        const bool early = stream && (int) nr_list.size() <= perA && (int) nr_list.size() <= perB;
        int hA = -1, hB = -1;
        auto stage = [&](bool pb, int b0, int n) {   // queue the copies of nr_list[b0 .. b0 + n) into a half
            const int h = PF.stg_turn++ & 1;
            const size_t part = pb ? partB : partA, poff = pb ? partA : 0;
            CK(cudaStreamWaitEvent(PF.cs, PF.ev_free[h], 0));
            CK(cudaEventSynchronize(PF.ev_ready[h]));
            const uint8_t** tab = PF.ptab[h];
            std::fill(tab, tab + NE, nullptr);
            for (int j = 0; j < n; ++j) {
                const int e = nr_list[b0 + j];
                uint8_t* d = PF.stg[h] + (size_t) j * part;
                CK(cudaMemcpyAsync(d, E.xh[(size_t) l * NE + e] + poff, part, cudaMemcpyHostToDevice, PF.cs));
                tab[e] = d;
            }
            CK(cudaMemcpyAsync(PF.dtab[h], PF.ptab[h], NE * sizeof(void*), cudaMemcpyHostToDevice, PF.cs));
            CK(cudaEventRecord(PF.ev_ready[h], PF.cs));
            PF.fbytes += (size_t) n * part;
            return h;
        };
        if (early) { hA = stage(false, 0, (int) nr_list.size()); hB = stage(true, 0, (int) nr_list.size()); }
        std::vector<int> cnt(NE), off(NE);
        CK(cudaMemcpyAsync(cnt.data(), PF.ecnt, NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpyAsync(off.data(), PF.eoff, NE * 4, cudaMemcpyDeviceToHost));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        std::vector<bool> nonres(NE, false);
        if (E.offload) for (int e : nr_list) nonres[e] = true;
        int turn = 0;
        auto run_parts = [&](bool pb, int hpre) {
            const int t = pb ? X.gg2 : X.gg13, N = pb ? H : 2 * FF, K = pb ? FF : H;
            const size_t rb = pb ? X.rb2 : X.rb13;
            float* C = pb ? PF.ey : PF.gu;
            auto one = [&](const uint8_t* const* tab, int e) {
                if (!cnt[e]) return;
                half* wbuf = g_dq[turn++ & 1];
                const unsigned gb = 2 * 34 * 4;
                if (!pb) {
                    if (t == GG_IQ3_S) kb_dequant_gg<GG_IQ3_S, true><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                    else if (t == GG_IQ4_NL) kb_dequant_gg<GG_IQ4_NL, true><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                    else kb_dequant_gg<GG_Q8_0, true><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                } else {
                    if (t == GG_IQ3_S) kb_dequant_gg<GG_IQ3_S, false><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                    else if (t == GG_IQ4_NL) kb_dequant_gg<GG_IQ4_NL, false><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                    else kb_dequant_gg<GG_Q8_0, false><<<gb, 256>>>(tab, e, rb, wbuf, N, K);
                }
                const float one_f = 1.0f, zero = 0.0f;
                if (cublasGemmEx(PF.cbh, CUBLAS_OP_T, CUBLAS_OP_N, N, cnt[e], K, &one_f, wbuf, CUDA_R_16F, K,
                                 ah + (size_t) off[e] * K, CUDA_R_16F, K, &zero, C + (size_t) off[e] * N, CUDA_R_32F, N,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    std::fprintf(stderr, "cublasGemmEx (expert) failed\n");
                    std::exit(1);
                }
            };
            const auto& tabd = pb ? X.tB : X.tA;
            for (int e = 0; e < NE; ++e) if (!nonres[e]) one(tabd, e);
            if (!stream) return;
            auto use = [&](int h, int b0, int n) {
                CK(cudaStreamWaitEvent(cudaStreamPerThread, PF.ev_ready[h], 0));
                for (int j = 0; j < n; ++j) one(PF.dtab[h], nr_list[b0 + j]);
                CK(cudaEventRecord(PF.ev_free[h], cudaStreamPerThread));
            };
            if (hpre >= 0) { use(hpre, 0, (int) nr_list.size()); return; }
            const int per = pb ? perB : perA;
            for (int b0 = 0; b0 < (int) nr_list.size(); b0 += per) {
                const int n = std::min(per, (int) nr_list.size() - b0);
                use(stage(pb, b0, n), b0, n);
            }
        };
        run_parts(false, hA);
        kb_swiglu_h<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, ah, nr);
        run_parts(true, hB);
    } else if (X.gg13) {   // GGUF experts: the same streaming of part A (gate_up) then part B (down)
        half* ah = reinterpret_cast<half*>(PF.act);
        const int mt = PF.tc ? nr / TM + NE : maxt;
        if (PF.tc) kb_gather_h<<<nr, 256>>>(x, PF.rows, ah);
        expert_parts(l, false, [&](const uint8_t* const* t) {
            if (PF.tc) gg_gemm<true>(X.gg13, true, mt, ah, H, nullptr, t, X.rb13, PF.gu, 2 * FF, H);
            else gg_gemm<true>(X.gg13, false, mt, x, H, PF.rows, t, X.rb13, PF.gu, 2 * FF, H);
        });
        if (PF.tc) kb_swiglu_h<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, ah, nr);
        else kb_swiglu<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, PF.act, nr);
        expert_parts(l, true, [&](const uint8_t* const* t) {
            if (PF.tc) gg_gemm<false>(X.gg2, true, mt, ah, FF, nullptr, t, X.rb2, PF.ey, H, FF);
            else gg_gemm<false>(X.gg2, false, mt, PF.act, FF, nullptr, t, X.rb2, PF.ey, H, FF);
        });
    } else if (PF.tc) {
        const int maxt_tc = nr / TM + NE;
        const bool packed = g_native_gemm && !PF.rows_argmax;
        auto run = [&](auto g, auto* a, int width) {
            kb_gather_h<<<nr, 256>>>(x, PF.rows, a);
            expert_parts(l, false, [&](const uint8_t* const* t) {
                g<<<dim3(maxt_tc, 2 * FF / width), width * 2>>>(a, H, t, X.f13, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                                               PF.ecnt, PF.gu, 2 * FF, H);
            });
            kb_swiglu_h<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, a, nr);
            expert_parts(l, true, [&](const uint8_t* const* t) {
                g<<<dim3(maxt_tc, H / width), width * 2>>>(a, FF, t, X.f2, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                                          PF.ecnt, PF.ey, H, FF);
            });
        };
        half* ah = reinterpret_cast<half*>(PF.act);
        if (packed && g_native_gemm_bf16) {
            run(X.nvfp4 ? kb_moe_gemm_tc<true, true, TN, __nv_bfloat16, true> : kb_moe_gemm_tc<false, true, TN, __nv_bfloat16, true>,
                reinterpret_cast<__nv_bfloat16*>(PF.act), TN);
        } else if (packed && g_native_gemm_fast) {
            run(X.nvfp4 ? kb_moe_gemm_tc<true, true, TN, half, true> : kb_moe_gemm_tc<false, true, TN, half, true>, ah, TN);
        } else if (packed && g_native_gemm == 64 && T <= 256) {
            run(X.nvfp4 ? kb_moe_gemm_tc<true, true, 64> : kb_moe_gemm_tc<false, true, 64>, ah, 64);
        } else if (packed) {
            run(X.nvfp4 ? kb_moe_gemm_tc<true, true> : kb_moe_gemm_tc<false, true>, ah, TN);
        } else {
            run(X.nvfp4 ? kb_moe_gemm_tc<true> : kb_moe_gemm_tc<false>, ah, TN);
        }
    } else {
        auto g = X.nvfp4 ? kb_moe_gemm<true> : kb_moe_gemm<false>;
        expert_parts(l, false, [&](const uint8_t* const* t) {
            g<<<dim3(maxt, 2 * FF / FN), 256>>>(x, H, PF.rows, t, X.f13, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                                PF.ecnt, PF.gu, 2 * FF, H);
        });
        kb_swiglu<<<(unsigned) (((size_t) nr * FF + 255) / 256), 256>>>(PF.gu, PF.act, nr);
        expert_parts(l, true, [&](const uint8_t* const* t) {
            g<<<dim3(maxt, H / FN), 256>>>(PF.act, FF, nullptr, t, X.f2, PF.tile_e, PF.tile_r0, PF.ntiles, PF.eoff,
                                           PF.ecnt, PF.ey, H, FF);
        });
    }
    if (cpu_verify) k_cpu_wait<<<ink2cpu::BELL_K, 256>>>(E.bell_d, E.home_d, E.d_cur, E.cpu_nodes, PF.ey, E.sync,
                                                         nullptr, E.d_pos, g_slot, E.ctx);
    kb_combine<<<dim3(H / 256, T), 256>>>(PF.ey, PF.slot, PF.wts, out);
}

void copy_b(float* dst, const float* src, size_t n) { copy(dst, src, n); }
void add_b(const float* a, const float* b, float* y, size_t n) { kb_add<<<(unsigned) ((n + 255) / 256), 256>>>(a, b, y, n); }

// layer_forward for T tokens: input PF.h, block states PF.B[0..nB) ([S][T][H]), output PF.out; msgs [T][4][H] or null
void layer_forward_b(RowWorkspace& w, int l, Slot& S, int nB, const float* msgs, int T, int pos0, int verify_visit) {
    const Layer& Y = E.L[l];
    const size_t ES = (size_t) T * H;
    float* stack_h = w.B + nB * ES;
    copy_b(stack_h, w.h, ES);
    const float *xq, *xk, *xv;
    int sq = H, sk = H, sv = H;
    if (Y.full) {
        if (!msgs) {
            attnres(w.B, nB + 1, Y.attn_query, 3, nullptr, Y.q_norm, Y.k_norm, Y.v_norm, w.a, T);
            xq = w.a; xk = w.a + H; xv = w.a + 2 * H;
            sq = sk = sv = 3 * H;
        } else {
            attnres(w.B, nB + 1, Y.attn_query, 3, w.a, nullptr, nullptr, nullptr, nullptr, T);
            message_gate_b(w, Y.gates[0], w.a, 3 * H, msgs, 4 * H, Y.q_norm, w.xq, T, verify_visit >= 0);
            message_gate_b(w, Y.gates[1], w.a + H, 3 * H, msgs + H, 4 * H, Y.k_norm, w.xk, T, verify_visit >= 0);
            message_gate_b(w, Y.gates[2], w.a + 2 * H, 3 * H, msgs + 2 * H, 4 * H, Y.v_norm, w.xv, T, verify_visit >= 0);
            xq = w.xq; xk = w.xk; xv = w.xv;
        }
    } else if (!msgs) {
        if (l > 0) attnres(w.B, nB + 1, Y.attn_query, 1, nullptr, Y.attn_norm, nullptr, nullptr, w.xq, T);
        else k_rms<<<T, 512>>>(w.h, Y.attn_norm, w.xq, H);
        xq = xk = xv = w.xq;
    } else {
        attnres(w.B, nB + 1, Y.attn_query, 1, w.a, nullptr, nullptr, nullptr, nullptr, T);
        message_gate_b(w, Y.gates[0], w.a, H, msgs, 4 * H, Y.attn_norm, w.xq, T, verify_visit >= 0);
        message_gate_b(w, Y.gates[1], w.a, H, msgs + H, 4 * H, Y.attn_norm, w.xk, T, verify_visit >= 0);
        message_gate_b(w, Y.gates[2], w.a, H, msgs + 2 * H, 4 * H, Y.attn_norm, w.xv, T, verify_visit >= 0);
        xq = w.xq; xk = w.xk; xv = w.xv;
    }
    attention_b(w, Y, S, xq, sq, xk, sk, xv, sv, T, pos0, verify_visit >= 0);
    conv_b(w.attn_out, H, S.ahist, Y.attn_conv, nullptr, w.att2, H, H, T, pos0);
    int ns;
    const float* r;
    if (l % BLOCK == 0) {
        r = w.att2;
        copy_b(w.B + (nB + 1) * ES, w.att2, ES);
        ns = nB + 2;
    } else {
        add_b(w.h, w.att2, w.r, ES);
        r = w.r;
        copy_b(stack_h, w.r, ES);
        ns = nB + 1;
    }
    if (!msgs) {
        attnres(w.B, ns, Y.mlp_query, 1, nullptr, Y.mlp_norm, nullptr, nullptr, w.mn, T);
    } else {
        attnres(w.B, ns, Y.mlp_query, 1, w.m, nullptr, nullptr, nullptr, nullptr, T);
        message_gate_b(w, Y.gates[3], w.m, H, msgs + 3 * H, 4 * H, Y.mlp_norm, w.mn, T, verify_visit >= 0);
    }
    if (verify_visit == 0 && E.oracle_ready && E.gpu_fetch_active && E.oracle_batch_io_d && E.oracle_pre2 &&
        E.oracle_rt && E.oracle_rt->pre_enabled() && E.oracle_rt->pre_needs_emb()) {
        oracle_launch_plan(0, false, true);
    }
    if (verify_visit >= 0) moe_verify(w, Y, T, verify_visit);
    else moe_b(Y, w.mn, w.moe, T, pos0);
    conv_b(w.moe, H, S.mhist, Y.mlp_conv, nullptr, w.y2, H, H, T, pos0);
    add_b(r, w.y2, w.out, ES);
    if (l % BLOCK == 0) copy_b(stack_h, w.h, ES);
}

// tokens ids[pos0 .. pos0 + T) -> logits of the last one in E.logits (all of them into `all` [T][VOCAB] if non-null)
// =====================================================================================================================
// DSpark drafter (mtp.safetensors; reference: vLLM PR #69028, vllm/models/inkling2/nvidia/dspark.py).  3 dense layers
// over a block of DBLK rows at positions p..p+7: the anchor (last committed token, target embedding + embed norm) and
// 7 mask rows.  Attention: the block (bidirectional) and the context K/V of the committed positions < p, computed from
// the target's features (h entering layer visits 5, 23, 41 + the final normed output, per position) mixed per layer
// (softmax(fuse_weight) row, rms, dflare_norm).  Drafts: rows 1..7 through the target's LM head, corrected by a
// recurrent Markov head. Draft weights, activations at layer boundaries, and cached K/V are BF16.
// Reductions and Markov projections accumulate in FP32.
#ifndef INK2_SPEC_BLOCK
#define INK2_SPEC_BLOCK 8
#endif
static_assert(INK2_SPEC_BLOCK >= 2 && INK2_SPEC_BLOCK <= 8);
constexpr int DL = 3, DFF = 9216, DBLK = INK2_SPEC_BLOCK, MR = 256, DQKV = QD + 2 * KVD, DSPLIT_KEYS = 256, DSPLIT_MAX = 256;
constexpr int DLOCAL_CAP = WINDOW;
constexpr float DTHETA = 1e6f, MCAP = 30.0f;
#include "ink2_draft_lowbit.cuh"

__device__ __forceinline__ float bf16_round(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__global__ void kd_round(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = bf16_round(x[i]);
}

void draft_round(float* x, int n) { kd_round<<<(n + 255) / 256, 256>>>(x, n); }

// out[r] = rms(sum_t alpha[t] f[r][t]) * w; f rows [4][H] (stride 4H)
__global__ void kd_mix_rms(const __nv_bfloat16* __restrict__ f, const float* __restrict__ alpha, const float* __restrict__ w,
                           float* __restrict__ out) {
    const __nv_bfloat16* x = f + (size_t) blockIdx.x * 4 * H;
    float* y = out + (size_t) blockIdx.x * H;
    const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float m = a0 * __bfloat162float(x[i]) + a1 * __bfloat162float(x[H + i]) +
                        a2 * __bfloat162float(x[2 * H + i]) + a3 * __bfloat162float(x[3 * H + i]);
        ss += m * m;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float m = a0 * __bfloat162float(x[i]) + a1 * __bfloat162float(x[H + i]) +
                        a2 * __bfloat162float(x[2 * H + i]) + a3 * __bfloat162float(x[3 * H + i]);
        y[i] = bf16_round(m * r * w[i]);
    }
}
// Normalize the FP32 sum before rounding the residual to BF16.
__global__ void kd_add_rms(const float* __restrict__ x, float* __restrict__ res, const float* __restrict__ w,
                           float* __restrict__ xn, int first) {
    const size_t o = (size_t) blockIdx.x * H;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = first ? x[o + i] : res[o + i] + x[o + i];
        xn[o + i] = v;
        res[o + i] = bf16_round(v);
        ss += v * v;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / H + EPS);
    for (int i = threadIdx.x; i < H; i += blockDim.x) xn[o + i] = bf16_round(xn[o + i] * r * w[i]);
}
// per-head rms * w then neox RoPE at pos (fp32 inv_freq = theta^(-2i / HD), as the reference's cos/sin table); one
// 128-thread block per head row
__device__ __forceinline__ float head_norm_rope(float v, const float* __restrict__ w, int pos) {
    __shared__ float red[4], sm[HD];
    const int d = threadIdx.x;
    float ss = warp_sum(v * v);
    __syncthreads();
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    ss = red[0] + red[1] + red[2] + red[3];
    sm[d] = bf16_round(v * rsqrtf(ss / HD + EPS) * w[d]);
    __syncthreads();
    const int i = d & 63;
    const float inv = 1.0f / powf(DTHETA, (float) (2 * i) / HD), ang = (float) pos * inv;
    float s, c;
    sincosf(ang, &s, &c);
    const float x1 = sm[i], x2 = sm[i + 64];
    return d < 64 ? x1 * c - x2 * s : x2 * c + x1 * s;
}
inline size_t dkv_row_bytes(int mode) {
    if (mode == DKV_INT8) return (size_t) KVD + (size_t) (KVD / 32) * sizeof(__half);
    if (mode == DKV_INT4) return (size_t) (KVD / 2) + (size_t) (KVD / 32) * sizeof(__half);
    return (size_t) KVD * sizeof(__nv_bfloat16);
}
struct DraftKV {
    uint8_t *k = nullptr, *v = nullptr;
    int cap = 0;
    int mode = DKV_BF16;
    int stride = KVD * 2;
    bool wht = false;
};

__device__ __forceinline__ float4 dkv_ld4(const uint8_t* __restrict__ base, size_t row, int elem, int mode, int stride) {
    const uint8_t* p = base + row * stride;
    if (mode == DKV_INT8) {
        const char4 c = *reinterpret_cast<const char4*>(p + elem);
        const float f = __half2float(reinterpret_cast<const __half*>(p + KVD)[elem >> 5]);
        return make_float4(c.x * f, c.y * f, c.z * f, c.w * f);
    }
    if (mode == DKV_INT4) {
        const uint16_t u = *reinterpret_cast<const uint16_t*>(p + (elem >> 1));
        const float f = __half2float(reinterpret_cast<const __half*>(p + KVD / 2)[elem >> 5]);
        return make_float4((float) ((int) (u & 15u) - 8) * f, (float) ((int) ((u >> 4) & 15u) - 8) * f,
                           (float) ((int) ((u >> 8) & 15u) - 8) * f, (float) ((int) (u >> 12) - 8) * f);
    }
    const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(p) + elem);
    return make_float4(bf16lo(u.x), bf16hi(u.x), bf16lo(u.y), bf16hi(u.y));
}

__device__ __forceinline__ void dkv_store1(uint8_t* __restrict__ base, size_t row, int g, int d, float val, int mode, int stride) {
    uint8_t* p = base + row * stride;
    if (mode == DKV_BF16) {
        reinterpret_cast<__nv_bfloat16*>(p)[g * HD + d] = __float2bfloat16(val);
        return;
    }
    const float amax = warp_max(fabsf(val));
    const float qmax = mode == DKV_INT4 ? 7.0f : 127.0f;
    const __half sc = __float2half_rn(amax / qmax);
    const float sf = __half2float(sc);
    const int q = sf > 0.0f ? max(-(int) qmax, min((int) qmax, __float2int_rn(val / sf))) : 0;
    if (mode == DKV_INT8) {
        reinterpret_cast<int8_t*>(p)[g * HD + d] = (int8_t) q;
        if ((d & 31) == 0) reinterpret_cast<__half*>(p + KVD)[g * 4 + (d >> 5)] = sc;
    } else {
        const int u = q + 8;
        const int un = __shfl_down_sync(0xffffffffu, u, 1);
        if ((d & 1) == 0) p[(g * HD + d) >> 1] = (uint8_t) (u | (un << 4));
        if ((d & 31) == 0) reinterpret_cast<__half*>(p + KVD / 2)[g * 4 + (d >> 5)] = sc;
    }
}

// The block stays in workspace. Only target-committed rows enter DraftKV.
__global__ void kd_qk_rope(float* qkv, const float* __restrict__ qn, const float* __restrict__ kn, int pos0, bool wht) {
    pos0 = VPOS(pos0);
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    if (h >= NQ + NKV) {
        float* vx = qkv + (size_t) r * DQKV + QD + KVD + (h - NQ - NKV) * HD;
        vx[d] = wht128(vx[d]);
        return;
    }
    float* x = qkv + (size_t) r * DQKV + h * HD;
    float o = bf16_round(head_norm_rope(bf16_round(x[d]), h < NQ ? qn : kn, pos0 + r));
    if (wht) o = wht128(o);
    x[d] = o;
}

__global__ void kd_ctx_store(const float* __restrict__ kv, const float* __restrict__ kn, int pos0, DraftKV cache) {
    const int g = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    const float* x = kv + (size_t) r * 2 * KVD;
    float ko = bf16_round(head_norm_rope(bf16_round(x[g * HD + d]), kn, pos0 + r));
    float vo = x[KVD + g * HD + d];
    if (cache.wht) {
        ko = wht128(ko);
        vo = wht128(vo);
    }
    const size_t row = (size_t) ((pos0 + r) % cache.cap);
    dkv_store1(cache.k, row, g, d, ko, cache.mode, cache.stride);
    dkv_store1(cache.v, row, g, d, vo, cache.mode, cache.stride);
}

__global__ void kd_attn_partial(const float* __restrict__ qkv, DraftKV cache, int p, int local, int splits,
                                float* pm, float* pl, float* po) {
    p = VPOS(p);
    const int hi = p + DBLK, lo = local == 2 ? p : local ? max(0, p - WINDOW) : 0;
    const int per = (hi - lo + gridDim.y - 1) / gridDim.y;
    const int h = blockIdx.x, s = blockIdx.y, g = h / NREP, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int k0 = lo + s * per, k1 = min(hi, k0 + per);
    const float scale = rsqrtf((float) HD);
    float4 q[DBLK], acc[DBLK];
    float m[DBLK], l[DBLK];
#pragma unroll
    for (int r = 0; r < DBLK; ++r) {
        const float4 t = *reinterpret_cast<const float4*>(qkv + (size_t) r * DQKV + h * HD + 4 * lane);
        q[r] = make_float4(t.x * scale, t.y * scale, t.z * scale, t.w * scale);
        acc[r] = make_float4(0, 0, 0, 0);
        m[r] = -INFINITY;
        l[r] = 0.0f;
    }
    for (int j = k0 + w; j < k1; j += 4) {
        const size_t head = g * HD + 4 * lane;
        float4 kk, vv;
        if (j < p) {
            const size_t row = (size_t) (j % cache.cap);
            kk = dkv_ld4(cache.k, row, (int) head, cache.mode, cache.stride);
            vv = dkv_ld4(cache.v, row, (int) head, cache.mode, cache.stride);
        } else {
            const float* block = qkv + (size_t) (j - p) * DQKV + QD + head;
            kk = *reinterpret_cast<const float4*>(block);
            vv = *reinterpret_cast<const float4*>(block + KVD);
        }
#pragma unroll
        for (int r = 0; r < DBLK; ++r) {
            const float sc = warp_sum(q[r].x * kk.x + q[r].y * kk.y + q[r].z * kk.z + q[r].w * kk.w);
            const float mn = fmaxf(m[r], sc), cf = __expf(m[r] - mn), p = __expf(sc - mn);
            l[r] = l[r] * cf + p;
            acc[r] = make_float4(acc[r].x * cf + p * vv.x, acc[r].y * cf + p * vv.y, acc[r].z * cf + p * vv.z,
                                 acc[r].w * cf + p * vv.w);
            m[r] = mn;
        }
    }
    __shared__ float sm_m[4][DBLK], sm_l[4][DBLK];
    __shared__ float4 sm_o[4][DBLK][32];
#pragma unroll
    for (int r = 0; r < DBLK; ++r) {
        if (!lane) { sm_m[w][r] = m[r]; sm_l[w][r] = l[r]; }
        sm_o[w][r][lane] = acc[r];
    }
    __syncthreads();
    for (int r = w; r < DBLK; r += 4) {
        float M = -INFINITY, L = 0.0f;
        float4 O = make_float4(0, 0, 0, 0);
        for (int u = 0; u < 4; ++u) M = fmaxf(M, sm_m[u][r]);
        for (int u = 0; u < 4; ++u) {
            if (sm_m[u][r] == -INFINITY) continue;
            const float cf = __expf(sm_m[u][r] - M);
            const float4 t = sm_o[u][r][lane];
            L += sm_l[u][r] * cf;
            O = make_float4(O.x + t.x * cf, O.y + t.y * cf, O.z + t.z * cf, O.w + t.w * cf);
        }
        const size_t idx = ((size_t) h * splits + s) * DBLK + r;
        if (!lane) { pm[idx] = M; pl[idx] = L; }
        reinterpret_cast<float4*>(po + idx * HD)[lane] = O;
    }
}
__global__ void kd_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ po,
                              int ns, int splits, float* __restrict__ att, bool wht) {
    const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, pm[((size_t) h * splits + s) * DBLK + r]);
    float L = 0.0f, O = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const size_t idx = ((size_t) h * splits + s) * DBLK + r;
        if (pm[idx] == -INFINITY) continue;
        const float cf = __expf(pm[idx] - M);
        L += pl[idx] * cf;
        O += po[idx * HD + d] * cf;
    }
    float val = O / L;
    if (wht) val = wht128(val);
    att[(size_t) r * QD + h * HD + d] = bf16_round(val);
}
__global__ void kd_silu_mul(const float* __restrict__ gu, float* __restrict__ act) {
    const int r = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= DFF) return;
    const float g = bf16_round(gu[(size_t) r * 2 * DFF + j]), u = bf16_round(gu[(size_t) r * 2 * DFF + DFF + j]);
    act[(size_t) r * DFF + j] = bf16_round(g / (1.0f + expf(-g)) * u);
}
// Markov step input [state | w1[prev]]
__global__ void kd_markov_in(const float* __restrict__ state, const uint16_t* __restrict__ w1,
                             const int8_t* __restrict__ w1_q8, const uint32_t* __restrict__ w1_q4, const __half* __restrict__ w1_s,
                             const uint8_t* __restrict__ w1fp8, const float* __restrict__ w1scale,
                             const int* __restrict__ prev, float* __restrict__ in) {
    const int j = threadIdx.x;
    const int tok = *prev;
    in[j] = state[j];
    if (w1_q4) {
        const int g = j >> 5, lane = j & 31, word = lane >> 3, sub = lane & 7;
        const int byte = sub & 3, sh = 8 * byte + (sub >= 4 ? 4 : 0);
        const uint32_t u = w1_q4[(size_t) tok * (MR / 8) + g * 4 + word];
        const int q = (int) ((u >> sh) & 15u) - 8;
        in[MR + j] = (float) q * __half2float(w1_s[(size_t) tok * (MR / 32) + g]);
    } else if (w1_q8) {
        in[MR + j] = (float) w1_q8[(size_t) tok * MR + j] * __half2float(w1_s[(size_t) tok * (MR / 32) + (j >> 5)]);
    } else if (w1fp8) {
        in[MR + j] = e4m3_decode(w1fp8[(size_t) tok * MR + j]) * w1scale[tok];
    } else {
        const uint32_t u = (uint32_t) w1[(size_t) tok * MR + j] << 16;
        in[MR + j] = __uint_as_float(u);
    }
}
// raw = Wsp [state, w1[prev]] + Wout out_i + (Wf f_rnn + bias); gate / cand / out split; state, latent
__global__ void kd_markov_gate(const float* __restrict__ raw, const float* __restrict__ ctx_i, const float* __restrict__ cf,
                               float* __restrict__ state, float* __restrict__ latent) {
    const int j = threadIdx.x;
    const float g = bf16_round(raw[j] + ctx_i[j] + cf[j]);
    const float c = bf16_round(raw[MR + j] + ctx_i[MR + j] + cf[MR + j]);
    const float o = bf16_round(raw[2 * MR + j] + ctx_i[2 * MR + j] + cf[2 * MR + j]);
    const float gate = bf16_round(__fdiv_rn(1.0f, 1.0f + expf(-g)));
    const float keep = bf16_round(gate * state[j]);
    const float update = bf16_round(bf16_round(1.0f - gate) * bf16_round(tanhf(c)));
    state[j] = bf16_round(keep + update);
    latent[j] = bf16_round(tanhf(o));
}
// argmax over n of cap * tanh((a + b + c) / cap) (b, c optional): blocks -> (value, index) partials, then one block
// (ties: the lowest index)
constexpr int AM_BLOCKS = 160;
__device__ __forceinline__ void am_better(float& v, int& i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}
__device__ __forceinline__ void am_block(float& v, int& i) {
    __shared__ float sv[32];
    __shared__ int si[32];
    for (int o = 16; o; o >>= 1) am_better(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    if (threadIdx.x < 32) {
        v = threadIdx.x < blockDim.x / 32 ? sv[threadIdx.x] : -INFINITY;
        i = threadIdx.x < blockDim.x / 32 ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) am_better(v, i, __shfl_xor_sync(0xffffffffu, v, o), __shfl_xor_sync(0xffffffffu, i, o));
    }
}
__global__ void kd_argmax_partial(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ c,
                                  int n, int skip, float* pv, int* pi) {
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        if (k == skip) continue;
        float x = bf16_round(a[k]) + (b ? bf16_round(b[k] + c[k]) : 0.0f);
        x = bf16_round(MCAP * tanhf(bf16_round(x) / MCAP));
        if (x != x) x = -INFINITY;
        am_better(v, idx, x, k);
    }
    am_block(v, idx);
    if (threadIdx.x == 0) { pv[blockIdx.x] = v; pi[blockIdx.x] = idx; }
}
__global__ void kd_argmax_final(const float* __restrict__ pv, const int* __restrict__ pi, int nb, int* out) {
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int k = threadIdx.x; k < nb; k += blockDim.x) am_better(v, idx, pv[k], pi[k]);
    am_block(v, idx);
    if (threadIdx.x == 0) *out = idx;
}
__global__ void k_logits_argmax_partial(const float* __restrict__ lg, int n, float* pv, int* pi,
                                        const int* __restrict__ d_skip) {
    const int skip = d_skip ? *d_skip : -1;
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < n; k += gridDim.x * blockDim.x) {
        const float x = (k == skip) ? -INFINITY : lg[k];
        am_better(v, idx, x != x ? -INFINITY : x, k);
    }
    am_block(v, idx);
    if (threadIdx.x == 0) { pv[blockIdx.x] = v; pi[blockIdx.x] = idx; }
}
// per-row argmax of the target's logits [T][VOCAB] (one block per row)
__global__ void k_rows_argmax(const float* __restrict__ lg, int n, int* out, const int* skip = nullptr) {
    const float* x = lg + (size_t) blockIdx.x * n;
    float v = -INFINITY;
    int idx = 0x7fffffff;
    for (int k = threadIdx.x; k < n; k += blockDim.x)
        if (!skip || k != *skip) am_better(v, idx, x[k] != x[k] ? -INFINITY : x[k], k);
    am_block(v, idx);
    if (threadIdx.x == 0) out[blockIdx.x] = idx;
}
// fold of the Markov head's output projection into the LM head: fold[v] = U[v] . Wh (Wh [H][MR] fp32), fold_b[v] =
// U[v] . bh; one block of MR threads per vocabulary row
__global__ void kd_fold(const uint16_t* __restrict__ U, const float* __restrict__ Wh, const float* __restrict__ bh,
                        uint16_t* __restrict__ fold, float* __restrict__ fold_b) {
    __shared__ float u[H];
    const size_t v = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) u[i] = __uint_as_float((uint32_t) U[v * H + i] << 16);
    __syncthreads();
    float acc = 0.0f, ab = 0.0f;
    for (int i = 0; i < H; ++i) acc += u[i] * Wh[(size_t) i * MR + threadIdx.x];
    for (int i = threadIdx.x; i < H; i += blockDim.x) ab += u[i] * bh[i];
    ab = block_sum(ab);
    const uint32_t bits = __float_as_uint(acc);   // round to nearest even
    fold[v * MR + threadIdx.x] = (uint16_t) ((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    if (threadIdx.x == 0) fold_b[v] = ab;
}

struct DLayer {
    DMat qkv, kvc, o, gu, down;
    const float *in_ln, *post_ln, *dflare, *q_norm, *k_norm, *k_norm_ctx;
    bool local = false;
    DraftKV kv;
};
struct Drafter {
    bool on = false;
    bool folded = true;
    DLayer L[DL];
    const float *norm, *mask_embed, *alpha, *mk_dflare, *rnn_bias, *fold_b, *hidden_bias;
    DMat rsp, rout, rf, w1, fold, hidden_out;   // rnn_proj columns [state | w1] / [out_i] / [f_rnn]; markov_w1; folded LM head
    float *x, *res, *xn, *qkv, *att, *gu, *act, *out, *base, *ctxc, *ctxkv, *frnn, *cf, *mctx, *state, *in1, *raw,
          *latent, *bias, *pm, *pl, *po, *pv;
    int8_t* xq = nullptr;
    __half* xs = nullptr;
    __nv_bfloat16* vfeat = nullptr;
    int *drafts, *pi;
    int splits = 0;
    cublasHandle_t vocab_blas = nullptr;
    int vocab_stride = VOCAB;
    DraftQuantCfg qcfg;
    size_t host_bytes = 0;
    // stats
    long verifies = 0, accepted = 0, hk[DBLK] = {}, plain = 0, switches = 0, gated = 0;
    long spec_committed = 0, plain_samples = 0, offered = 0;
    double spec_ms = 0.0, plain_ms = 0.0, draft_ms = 0.0, verify_ms = 0.0;
};
Drafter D;
int g_draft_abl = 0;   // INK2_DRAFT_ABL (tests): 1 = no Markov bias, 2 = no context K/V

bool draft_gemv_dispatch(const DMat& W, int first, int n, const float* X, int ldx, float* Y, int ldy, int T) {
    if (!W.q4 && !W.act_i8 && !(W.draft && W.q)) return false;
    const __half* ws = W.qs + (size_t) first * (W.k / 32);
    if (W.act_i8) {
        kd_quant_act_g32<<<dim3((W.k + 255) / 256, T), 256>>>(X, ldx, W.k, D.xq, D.xs);
    }
    if (T == 1 && W.k == 256 && first == 0) {
        if (W.q4) {
            const unsigned g = (unsigned) ((n + 31) / 32);
            if (W.act_i8) k_draft_fold_q4a8<<<g, 256>>>(W.q4, ws, D.xq, D.xs, Y, n);
            else k_draft_fold_q4<<<g, 256>>>(W.q4, ws, X, Y, n);
            return true;
        }
        if (W.q) {
            const unsigned g = (unsigned) ((n + 15) / 16);
            if (W.act_i8) k_draft_fold_q8a8<<<g, 256>>>(W.q, ws, D.xq, D.xs, Y, n);
            else k_draft_fold_q8<<<g, 256>>>(W.q, ws, X, Y, n);
            return true;
        }
    }
    const int R = (n <= 1024) ? 1 : (T == 1 ? 4 : 2);
    const unsigned g = (unsigned) ((n + 8 * R - 1) / (8 * R));
    if (W.q4) {
        const uint32_t* wq4 = W.q4 + (size_t) first * (W.k / 8);
        if (T == 1) {
            if (R == 1) {
                if (W.act_i8) k_draft_gemv_q4a8_multi<1, 1><<<g, 256>>>(wq4, ws, D.xq, D.xs, Y, ldy, n, W.k, 1);
                else k_draft_gemv_q4_multi<1, 1><<<g, 256>>>(wq4, ws, X, ldx, Y, ldy, n, W.k, 1);
            } else {
                if (W.act_i8) k_draft_gemv_q4a8_multi<4, 1><<<g, 256>>>(wq4, ws, D.xq, D.xs, Y, ldy, n, W.k, 1);
                else k_draft_gemv_q4_multi<4, 1><<<g, 256>>>(wq4, ws, X, ldx, Y, ldy, n, W.k, 1);
            }
        } else if (R == 1) {
            if (W.act_i8) k_draft_gemv_q4a8_multi<1, SMALL_T><<<g, 256>>>(wq4, ws, D.xq, D.xs, Y, ldy, n, W.k, T);
            else k_draft_gemv_q4_multi<1, SMALL_T><<<g, 256>>>(wq4, ws, X, ldx, Y, ldy, n, W.k, T);
        } else {
            if (W.act_i8) k_draft_gemv_q4a8_multi<2, SMALL_T><<<g, 256>>>(wq4, ws, D.xq, D.xs, Y, ldy, n, W.k, T);
            else k_draft_gemv_q4_multi<2, SMALL_T><<<g, 256>>>(wq4, ws, X, ldx, Y, ldy, n, W.k, T);
        }
        return true;
    }
    const int8_t* wq = W.q + (size_t) first * W.k;
    if (T == 1) {
        if (R == 1) {
            if (W.act_i8) k_draft_gemv_q8a8_multi<1, 1><<<g, 256>>>(wq, ws, D.xq, D.xs, Y, ldy, n, W.k, 1);
            else k_draft_gemv_q8_multi<1, 1><<<g, 256>>>(wq, ws, X, ldx, Y, ldy, n, W.k, 1);
        } else {
            if (W.act_i8) k_draft_gemv_q8a8_multi<4, 1><<<g, 256>>>(wq, ws, D.xq, D.xs, Y, ldy, n, W.k, 1);
            else k_draft_gemv_q8_multi<4, 1><<<g, 256>>>(wq, ws, X, ldx, Y, ldy, n, W.k, 1);
        }
    } else if (R == 1) {
        if (W.act_i8) k_draft_gemv_q8a8_multi<1, SMALL_T><<<g, 256>>>(wq, ws, D.xq, D.xs, Y, ldy, n, W.k, T);
        else k_draft_gemv_q8_multi<1, SMALL_T><<<g, 256>>>(wq, ws, X, ldx, Y, ldy, n, W.k, T);
    } else {
        if (W.act_i8) k_draft_gemv_q8a8_multi<2, SMALL_T><<<g, 256>>>(wq, ws, D.xq, D.xs, Y, ldy, n, W.k, T);
        else k_draft_gemv_q8_multi<2, SMALL_T><<<g, 256>>>(wq, ws, X, ldx, Y, ldy, n, W.k, T);
    }
    return true;
}

__global__ void k_draft_vocab_input(const float* input, __nv_bfloat16* output, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) output[i] = __float2bfloat16_rn(input[i]);
}

void draft_vocab_tensor(const float* input, int width) {
    auto* activations = reinterpret_cast<__nv_bfloat16*>(D.gu);
    k_draft_vocab_input<<<(width * H + 255) / 256, 256>>>(input, activations, width * H);
    const float one = 1.0f, zero = 0.0f;
    if (cublasGemmEx(D.vocab_blas, CUBLAS_OP_T, CUBLAS_OP_N, D.vocab_stride, width, H, &one,
            E.unembed.d, CUDA_R_16BF, H, activations, CUDA_R_16BF, H, &zero,
            D.base, CUDA_R_32F, D.vocab_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx failed for the draft vocabulary");
    }
}

void validate_draft_checkpoint(Ckpt& mk) {
    const std::string mapped = mk.map_file();
    if (!mapped.empty()) throw std::runtime_error(mapped);

    size_t count = 0;
    auto check = [&](const std::string& name, const std::vector<int64_t>& shape) {
        ++count;
        const auto it = mk.st.tensors.find(name);
        size_t bytes = sizeof(__nv_bfloat16);
        for (int64_t dim : shape) bytes *= dim;
        if (it == mk.st.tensors.end() || it->second.dtype != "BF16" || it->second.shape != shape ||
            it->second.begin > it->second.end || it->second.end - it->second.begin != bytes ||
            mk.st.data_start > mk.mapping.size || it->second.end > mk.mapping.size - mk.st.data_start) {
            throw std::runtime_error("invalid native DSpark tensor: " + name);
        }
    };
    for (int i = 0; i < DL; ++i) {
        const std::string q = "layers." + std::to_string(i) + ".";
        check(q + "self_attn.q_proj.weight", {QD, H});
        for (const char* name : {"k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx"})
            check(q + "self_attn." + name + ".weight", {KVD, H});
        check(q + "self_attn.o_proj.weight", {H, QD});
        for (const char* name : {"q_norm", "k_norm", "k_norm_ctx"})
            check(q + "self_attn." + name + ".weight", {HD});
        for (const char* name : {"input_layernorm", "post_attention_layernorm", "dflare_norm"})
            check(q + name + ".weight", {H});
        check(q + "mlp.gate_proj.weight", {DFF, H});
        check(q + "mlp.up_proj.weight", {DFF, H});
        check(q + "mlp.down_proj.weight", {H, DFF});
    }
    check("norm.weight", {H});
    check("mask_embed", {H});
    check("fuse_weight", {DL + 1, 4});
    check("markov_head.dflare_norm.weight", {H});
    check("markov_head.rnn_proj.bias", {3 * MR});
    check("markov_head.rnn_proj.weight", {3 * MR, 2 * MR + 2 * H});
    check("markov_head.markov_w1.weight", {VOCAB_ROWS, MR});
    check("markov_head.hidden_out.weight", {H, MR});
    check("markov_head.hidden_out.bias", {H});
    if (mk.st.tensors.size() != count || !E.unembed.d || E.unembed.n != VOCAB_ROWS || E.unembed.k != H ||
        E.embed.size() != (size_t) VOCAB_ROWS * H) {
        throw std::runtime_error("unsupported native DSpark checkpoint or target vocabulary weights");
    }
    size_t end = 0;
    std::vector<std::pair<size_t, size_t>> offsets;
    for (const auto& entry : mk.st.tensors) offsets.emplace_back(entry.second.begin, entry.second.end);
    std::sort(offsets.begin(), offsets.end());
    for (const auto& range : offsets) {
        if (range.first != end) throw std::runtime_error("invalid native DSpark tensor offsets");
        end = range.second;
    }
    if (end != mk.mapping.size - mk.st.data_start) throw std::runtime_error("invalid native DSpark payload size");
}

void draft_load(const std::string& path) {
    Ckpt mk;
    mk.path = path;
    const std::string e = bel::safetensors::read_header(mk.path, mk.st);
    if (!e.empty()) throw std::runtime_error(e);
    if (g_spec_sequential) validate_draft_checkpoint(mk);
    D.folded = !g_spec_sequential;
    if (const char* mode = std::getenv("INK2_DSPARK_MARKOV")) {
        if (std::strcmp(mode, "folded") == 0) D.folded = true;
        else if (std::strcmp(mode, "factorized") == 0) D.folded = false;
        else throw std::runtime_error("INK2_DSPARK_MARKOV expects factorized or folded");
    }
    D.qcfg = parse_draft_quant_cfg();
    D.host_bytes = 0;
    const size_t before = g_vram;
    const Ckpt* main_ck = E.ck;
    E.ck = &mk;
    auto upload_host_mapped = [&](const void* src, size_t bytes) -> const void* {
        void* h = nullptr;
        void* d = nullptr;
        CK(cudaHostAlloc(&h, bytes, cudaHostAllocMapped));
        std::memcpy(h, src, bytes);
        CK(cudaHostGetDevicePointer(&d, h, 0));
        D.host_bytes += bytes;
        return d;
    };
    auto build_draft_dmat = [&](const uint16_t* bf16, int n, int k, DraftWeightDtype dt, bool host_map = false) {
        DMat m;
        m.n = n;
        m.k = k;
        m.draft = true;
        m.act_i8 = (dt == DD_W8A8 || dt == DD_W4A8);
        if (dt == DD_BF16) {
            const size_t bytes = (size_t) n * k * sizeof(uint16_t);
            m.d = (const uint16_t*) (host_map ? upload_host_mapped(bf16, bytes) : upload(bf16, bytes));
            return m;
        }
        std::vector<uint16_t> sc((size_t) n * (k / 32));
        if (dt == DD_INT8 || dt == DD_W8A8) {
            std::vector<int8_t> q((size_t) n * k);
            quantize_bf16_g32_q8(bf16, n, k, q.data(), sc.data());
            m.q = (const int8_t*) (host_map ? upload_host_mapped(q.data(), q.size()) : upload(q.data(), q.size()));
            m.qs = (const __half*) (host_map ? upload_host_mapped(sc.data(), sc.size() * 2) : upload(sc.data(), sc.size() * 2));
        } else {
            std::vector<uint32_t> q4((size_t) n * (k / 8));
            quantize_bf16_g32_q4(bf16, n, k, q4.data(), sc.data());
            m.q4 = (const uint32_t*) (host_map ? upload_host_mapped(q4.data(), q4.size() * 4) : upload(q4.data(), q4.size() * 4));
            m.qs = (const __half*) (host_map ? upload_host_mapped(sc.data(), sc.size() * 2) : upload(sc.data(), sc.size() * 2));
        }
        return m;
    };
    auto load_draft_mat = [&](const std::string& name, DraftWeightDtype dt, bool host_map = false) {
        if (dt == DD_BF16 && !host_map) return dmat(name);
        const StTensor& t = mk.t(name);
        if (t.dtype != "BF16") throw std::runtime_error("expected BF16 tensor for draft quantization: " + name);
        const int n = (int) t.shape[0];
        int k = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) k *= (int) t.shape[i];
        auto b = mk.bytes(name);
        return build_draft_dmat((const uint16_t*) b.data(), n, k, dt, host_map);
    };
    auto load_draft_stack = [&](const std::vector<std::string>& names, DraftWeightDtype dt) {
        if (dt == DD_BF16) return dmat_stack(names);
        std::vector<uint16_t> all;
        int n = 0, k = 0;
        for (const auto& name : names) {
            const StTensor& t = mk.t(name);
            if (t.dtype != "BF16") throw std::runtime_error("expected BF16 tensor for draft quantization: " + name);
            int tk = 1;
            for (size_t i = 1; i < t.shape.size(); ++i) tk *= (int) t.shape[i];
            if (k && tk != k) throw std::runtime_error("stacked draft K mismatch");
            k = tk;
            n += (int) t.shape[0];
            auto b = mk.bytes(name);
            const size_t old = all.size();
            all.resize(old + b.size() / 2);
            std::memcpy(all.data() + old, b.data(), b.size());
        }
        return build_draft_dmat(all.data(), n, k, dt, false);
    };
    for (int i = 0; i < DL; ++i) {
        DLayer& Y = D.L[i];
        const std::string q = "layers." + std::to_string(i) + ".";
        Y.local = i == 0 || i == 2;   // mtp_config.local_layer_ids
        Y.qkv = load_draft_stack({q + "self_attn.q_proj.weight", q + "self_attn.k_proj.weight", q + "self_attn.v_proj.weight"}, D.qcfg.att);
        Y.kvc = load_draft_stack({q + "self_attn.k_proj_ctx.weight", q + "self_attn.v_proj_ctx.weight"}, D.qcfg.att);
        Y.o = load_draft_mat(q + "self_attn.o_proj.weight", D.qcfg.att);
        Y.gu = load_draft_stack({q + "mlp.gate_proj.weight", q + "mlp.up_proj.weight"}, D.qcfg.mlp);
        Y.down = load_draft_mat(q + "mlp.down_proj.weight", D.qcfg.mlp);
        Y.in_ln = fvec(q + "input_layernorm.weight");
        Y.post_ln = fvec(q + "post_attention_layernorm.weight");
        Y.dflare = fvec(q + "dflare_norm.weight");
        Y.q_norm = fvec(q + "self_attn.q_norm.weight");
        Y.k_norm = fvec(q + "self_attn.k_norm.weight");
        Y.k_norm_ctx = fvec(q + "self_attn.k_norm_ctx.weight");
    }
    D.norm = fvec("norm.weight");
    D.mask_embed = fvec("mask_embed");
    D.mk_dflare = fvec("markov_head.dflare_norm.weight");
    D.rnn_bias = fvec("markov_head.rnn_proj.bias");
    {   // fuse_alpha = softmax(fuse_weight) per row (rows: 3 layers + Markov head; columns: the 4 target taps)
        const vec fw = mk.f32("fuse_weight");
        vec a(16);
        for (int r = 0; r < 4; ++r) {
            float mx = -INFINITY, s = 0.0f;
            for (int t = 0; t < 4; ++t) mx = std::max(mx, fw[r * 4 + t]);
            for (int t = 0; t < 4; ++t) s += std::exp(fw[r * 4 + t] - mx);
            for (int t = 0; t < 4; ++t) a[r * 4 + t] = std::exp(fw[r * 4 + t] - mx) / s;
        }
        D.alpha = dvec(a);
    }
    {   // rnn_proj [3 MR][2 MR + 2 H] split by columns
        const StTensor& t = mk.t("markov_head.rnn_proj.weight");
        const int rows = (int) t.shape[0], cols = (int) t.shape[1];
        if (rows != 3 * MR || cols != 2 * MR + 2 * H) { std::fprintf(stderr, "rnn_proj %d x %d\n", rows, cols); std::exit(1); }
        auto b = mk.bytes("markov_head.rnn_proj.weight");
        const uint16_t* w = (const uint16_t*) b.data();
        auto part = [&](int c0, int n) {
            std::vector<uint16_t> m((size_t) rows * n);
            for (int r = 0; r < rows; ++r) std::memcpy(&m[(size_t) r * n], w + (size_t) r * cols + c0, (size_t) n * 2);
            return build_draft_dmat(m.data(), rows, n, D.qcfg.rnn, false);
        };
        D.rsp = part(0, 2 * MR);
        D.rout = part(2 * MR, H);
        D.rf = part(2 * MR + H, H);
    }
    {
        DraftWeightDtype w1_dt = DD_BF16;
        bool w1_host = false;
        if (D.qcfg.w1 == DW1_GPU_INT8 || D.qcfg.w1 == DW1_HOST_INT8) w1_dt = DD_INT8;
        else if (D.qcfg.w1 == DW1_GPU_INT4 || D.qcfg.w1 == DW1_HOST_INT4) w1_dt = DD_INT4;
        w1_host = (D.qcfg.w1 == DW1_HOST_BF16 || D.qcfg.w1 == DW1_HOST_INT8 || D.qcfg.w1 == DW1_HOST_INT4);
        D.w1 = load_draft_mat("markov_head.markov_w1.weight", w1_dt, w1_host);
    }
    if (D.folded) {
        const size_t temp_start = g_vram;
        const float* Wh = fvec("markov_head.hidden_out.weight");
        const float* bh = fvec("markov_head.hidden_out.bias");
        const size_t temp_bytes = g_vram - temp_start;
        D.fold.n = VOCAB;
        D.fold.k = MR;
        D.fold.draft = true;
        D.fold.act_i8 = (D.qcfg.fold == DD_W8A8 || D.qcfg.fold == DD_W4A8);
        D.fold_b = dfloats(VOCAB);
        if (D.qcfg.fold == DD_BF16) {
            D.fold.d = (const uint16_t*) dalloc((size_t) VOCAB * MR * 2);
            kd_fold<<<VOCAB, MR>>>(E.unembed.d, Wh, bh, (uint16_t*) D.fold.d, (float*) D.fold_b);
        } else if (D.qcfg.fold == DD_INT8 || D.qcfg.fold == DD_W8A8) {
            D.fold.q = (const int8_t*) dalloc((size_t) VOCAB * MR);
            D.fold.qs = (const __half*) dalloc((size_t) VOCAB * (MR / 32) * sizeof(__half));
            kd_fold_quant<<<VOCAB, MR>>>(E.unembed.d, Wh, bh, (int8_t*) D.fold.q, nullptr, (__half*) D.fold.qs, (float*) D.fold_b);
        } else {
            D.fold.q4 = (const uint32_t*) dalloc((size_t) VOCAB * (MR / 8) * sizeof(uint32_t));
            D.fold.qs = (const __half*) dalloc((size_t) VOCAB * (MR / 32) * sizeof(__half));
            kd_fold_quant<<<VOCAB, MR>>>(E.unembed.d, Wh, bh, nullptr, (uint32_t*) D.fold.q4, (__half*) D.fold.qs, (float*) D.fold_b);
        }
        CK(cudaDeviceSynchronize());
        CK(cudaFree((void*) Wh));
        CK(cudaFree((void*) bh));
        g_vram -= temp_bytes;
    } else {
        D.hidden_out = load_draft_mat("markov_head.hidden_out.weight", D.qcfg.fold);
        D.hidden_bias = fvec("markov_head.hidden_out.bias");
    }
    E.ck = main_ck;
    const size_t weights_bytes = g_vram - before;

    const size_t dkv_bpc = dkv_row_bytes(D.qcfg.kv);
    for (DLayer& Y : D.L) {
        Y.kv.cap = Y.local ? DLOCAL_CAP : E.ctx;
        Y.kv.mode = D.qcfg.kv;
        Y.kv.stride = (int) dkv_bpc;
        Y.kv.wht = D.qcfg.kv_wht;
        for (uint8_t** ptr : {&Y.kv.k, &Y.kv.v}) {
            const size_t bytes = (size_t) Y.kv.cap * dkv_bpc;
            if (E.grow && !Y.local) {
                g_kvr.emplace_back();
                VRange& r = g_kvr.back();
                r.init(bytes);
                g_kvr_bpc.push_back(dkv_bpc);
                *ptr = (uint8_t*) r.ptr();
                if (!r.map_to((size_t) E.kv_cells * dkv_bpc))
                    throw std::runtime_error("insufficient VRAM for initial draft K/V");
            } else {
                *ptr = (uint8_t*) dalloc(bytes);
            }
        }
    }

    const size_t before_workspace = g_vram;
    const int width = g_spec_sequential ? g_spec_draft_n_max : DBLK - 1;
    const char* vocab = std::getenv("INK2_DSPARK_DRAFT_VOCAB");
    const bool automatic = !vocab || std::strcmp(vocab, "auto") == 0;
    const bool tensor = vocab && std::strcmp(vocab, "tensor") == 0;
    if (!automatic && !tensor && std::strcmp(vocab, "gemv") != 0)
        throw std::runtime_error("INK2_DSPARK_DRAFT_VOCAB expects auto, gemv or tensor");
    const int aligned_vocab = (VOCAB + 7) / 8 * 8;
    const bool use_tensor = E.unembed.d && E.unembed.n >= aligned_vocab && D.folded &&
                            (tensor || (automatic && g_spec_batch && width >= 4));
    D.vocab_stride = use_tensor ? aligned_vocab : VOCAB;
    D.x = dfloats(DBLK * H); D.res = dfloats(DBLK * H); D.xn = dfloats(DBLK * H); D.qkv = dfloats(DBLK * DQKV);
    D.gu = dfloats((size_t) DBLK * 2 * DFF); D.act = dfloats((size_t) DBLK * DFF);
    D.att = D.gu; D.out = D.x; D.ctxc = D.xn; D.ctxkv = D.qkv;
    D.base = dfloats((size_t) (D.folded ? width : 1) * D.vocab_stride);
    D.frnn = D.xn;
    D.cf = dfloats(3 * MR); D.mctx = dfloats(width * 3 * MR); D.state = dfloats(MR);
    D.in1 = dfloats(2 * MR); D.raw = dfloats(3 * MR); D.latent = dfloats(MR);
    D.bias = D.folded ? dfloats(VOCAB) : D.res;
    D.splits = std::min(DSPLIT_MAX, (std::max(E.ctx, WINDOW) + DBLK + DSPLIT_KEYS - 1) / DSPLIT_KEYS);
    const size_t parts = (size_t) NQ * D.splits * DBLK;
    D.pm = dfloats(parts); D.pl = dfloats(parts);
    D.po = dfloats(parts * HD);
    D.pv = dfloats(AM_BLOCKS); D.pi = (int*) dalloc(AM_BLOCKS * 4); D.drafts = (int*) dalloc(DBLK * 4);
    if (D.qcfg.att == DD_W8A8 || D.qcfg.att == DD_W4A8 ||
        D.qcfg.mlp == DD_W8A8 || D.qcfg.mlp == DD_W4A8 ||
        D.qcfg.rnn == DD_W8A8 || D.qcfg.rnn == DD_W4A8 ||
        D.qcfg.fold == DD_W8A8 || D.qcfg.fold == DD_W4A8) {
        D.xq = (int8_t*) dalloc((size_t) DBLK * DFF);
        D.xs = (__half*) dalloc((size_t) DBLK * (DFF / 32) * sizeof(__half));
    }
    if (!g_spec_sequential) D.vfeat = (__nv_bfloat16*) dalloc((size_t) DBLK * 4 * H * sizeof(__nv_bfloat16));
    if (use_tensor) {
        if (cublasCreate(&D.vocab_blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(D.vocab_blas, cudaStreamPerThread) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("could not initialize the draft vocabulary cuBLAS handle");
        constexpr size_t workspace = 1 << 20;
        if (cublasSetWorkspace(D.vocab_blas, dalloc(workspace), workspace) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("could not set the draft vocabulary cuBLAS workspace");
        draft_vocab_tensor(D.out, width);
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    std::fprintf(stderr, "INK2_DSPARK_VOCAB mode=%s proposals=%d\n", use_tensor ? "tensor" : "gemv", width);
    const size_t workspace_bytes = g_vram - before_workspace;
    const char* w1_src = (D.qcfg.w1 == DW1_HOST_BF16) ? "host_bf16"
                       : (D.qcfg.w1 == DW1_HOST_INT8) ? "host_i8"
                       : (D.qcfg.w1 == DW1_HOST_INT4) ? "host_i4"
                       : (D.qcfg.w1 == DW1_GPU_INT8)  ? "int8"
                       : (D.qcfg.w1 == DW1_GPU_INT4)  ? "int4" : "bf16";
    std::fprintf(stderr, "INK2_DSPARK_MEMORY weights=%zu workspace=%zu local_kv=%zu global_kv_mapped=%zu global_kv_reserved=%zu markov=%s host_weights=%zu draft_att=%s draft_mlp=%s draft_rnn=%s draft_fold=%s draft_w1=%s draft_kv=%s draft_kv_wht=%d\n",
                 weights_bytes, workspace_bytes, 4 * DLOCAL_CAP * dkv_bpc,
                 2 * (E.grow ? VRange::up((size_t) E.kv_cells * dkv_bpc) : E.ctx * dkv_bpc),
                 2 * (E.grow ? VRange::up((size_t) E.ctx * dkv_bpc) : E.ctx * dkv_bpc),
                 D.folded ? "folded" : "factorized", D.host_bytes,
                 draft_wt_name(D.qcfg.att), draft_wt_name(D.qcfg.mlp), draft_wt_name(D.qcfg.rnn),
                 draft_wt_name(D.qcfg.fold), w1_src, draft_kv_name(D.qcfg.kv), (int) D.qcfg.kv_wht);
    D.on = true;
}

// context K / V of the committed positions pos0 .. pos0 + n - 1 from their target features (rows of feat, [4][H] each)
void draft_context(const __nv_bfloat16* feat, int pos0, int n) {
    for (int r0 = 0; r0 < n; r0 += DBLK) {
        const int m = std::min(DBLK, n - r0);
        for (int i = 0; i < DL; ++i) {
            DLayer& Y = D.L[i];
            kd_mix_rms<<<m, 256>>>(feat + (size_t) r0 * 4 * H, D.alpha + 4 * i, Y.dflare, D.ctxc);
            gemv_multi(Y.kvc, 0, 2 * KVD, D.ctxc, H, D.ctxkv, 2 * KVD, m);
            kd_ctx_store<<<dim3(NKV, m), HD>>>(D.ctxkv, Y.k_norm_ctx, pos0 + r0, Y.kv);
        }
    }
}
// Markov context from the last committed position's features (one row [4][H])
void draft_frnn(const __nv_bfloat16* feat_row) {
    kd_mix_rms<<<1, 256>>>(feat_row, D.alpha + 12, D.mk_dflare, D.frnn);
    gemv(D.rf, D.frnn, D.cf);
    add_b(D.cf, D.rnn_bias, D.cf, 3 * MR);
}
// the block for anchor `tok` at position p: drafts for p + 1 .. p + 7 into D.drafts[1..7] (D.drafts[0] = tok)
void draft_device(int p, int width, int skip);
cudaGraphExec_t g_draft_exec = nullptr;
void draft_run(int tok, int p, int skip = -1) {
    upload_embed(tok);
    CK(cudaMemcpyAsync(D.drafts, &tok, 4, cudaMemcpyHostToDevice));
    const int width = g_spec_sequential ? g_spec_draft_n_max : DBLK - 1;
    static int graph_skip = -1;
    if (!E.graph) { draft_device(p, width, skip); return; }
    if (g_draft_exec && skip != graph_skip) {
        CK(cudaGraphExecDestroy(g_draft_exec));
        g_draft_exec = nullptr;
    }
    CK(cudaMemcpyToSymbolAsync(d_vpos, &p, 4, 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
    if (!g_draft_exec) {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
        draft_device(-1, width, skip);
        CK(cudaStreamEndCapture(cudaStreamPerThread, &g));
        CK(cudaGraphInstantiate(&g_draft_exec, g, 0));
        CK(cudaGraphDestroy(g));
        graph_skip = skip;
    }
    CK(cudaGraphLaunch(g_draft_exec, cudaStreamPerThread));
}
// the block's device work, p < 0: read from d_vpos
void draft_device(int p, int width, int skip) {
    rms(E.emb_in, E.embed_norm, D.x);
    draft_round(D.x, H);
    for (int r = 1; r < DBLK; ++r) copy(D.x + (size_t) r * H, D.mask_embed, H);
    const float* mlp_out = D.x;
    for (int i = 0; i < DL; ++i) {
        DLayer& Y = D.L[i];
        kd_add_rms<<<DBLK, 512>>>(mlp_out, D.res, Y.in_ln, D.xn, i == 0);
        gemv_multi(Y.qkv, 0, DQKV, D.xn, H, D.qkv, DQKV, DBLK);
        draft_round(D.qkv, DBLK * DQKV);
        kd_qk_rope<<<dim3(NQ + (D.qcfg.kv_wht ? 2 * NKV : NKV), DBLK), HD>>>(D.qkv, Y.q_norm, Y.k_norm, p, D.qcfg.kv_wht);
        // split count fixed by the layer's reach (graph-capturable); empty splits write max = -inf, skipped by the merge
        const int ns = Y.local ? (WINDOW + DBLK + DSPLIT_KEYS - 1) / DSPLIT_KEYS : D.splits;
        kd_attn_partial<<<dim3(NQ, ns), 128>>>(D.qkv, Y.kv, p, g_draft_abl == 2 ? 2 : Y.local, D.splits, D.pm, D.pl, D.po);
        kd_attn_merge<<<dim3(NQ, DBLK), HD>>>(D.pm, D.pl, D.po, ns, D.splits, D.att, D.qcfg.kv_wht);
        gemv_multi(Y.o, 0, H, D.att, QD, D.out, H, DBLK);
        draft_round(D.out, DBLK * H);
        kd_add_rms<<<DBLK, 512>>>(D.out, D.res, Y.post_ln, D.xn, 0);
        gemv_multi(Y.gu, 0, 2 * DFF, D.xn, H, D.gu, 2 * DFF, DBLK);
        kd_silu_mul<<<dim3(DFF / 256, DBLK), 256>>>(D.gu, D.act);
        gemv_multi(Y.down, 0, H, D.act, DFF, D.x, H, DBLK);
        draft_round(D.x, DBLK * H);
        mlp_out = D.x;
    }
    kd_add_rms<<<DBLK, 512>>>(D.x, D.res, D.norm, D.out, 0);
    const float* rows = D.out + H;   // the 7 mask rows
    if (D.vocab_blas) draft_vocab_tensor(rows, width);
    else if (D.folded) gemv_multi(E.unembed, 0, VOCAB, rows, H, D.base, VOCAB, width);
    gemv_multi(D.rout, 0, 3 * MR, rows, H, D.mctx, 3 * MR, width);
    CK(cudaMemsetAsync(D.state, 0, MR * 4));
    for (int i = 0; i < width; ++i) {
        kd_markov_in<<<1, MR>>>(D.state, D.w1.d, D.w1.q, D.w1.q4, D.w1.qs, D.w1.fp8, D.w1.fp8s, D.drafts + i, D.in1);
        gemv(D.rsp, D.in1, D.raw);
        kd_markov_gate<<<1, MR>>>(D.raw, D.mctx + (size_t) i * 3 * MR, D.cf, D.state, D.latent);
        const bool nomk = g_draft_abl == 1;
        const float* base = D.base;
        if (D.folded) {
            gemv(D.fold, D.latent, D.bias);
            base += (size_t) i * D.vocab_stride;
        } else {
            const float* row = rows + (size_t) i * H;
            if (!nomk) {
                gemv(D.hidden_out, D.latent, D.bias);
                add_b(D.bias, D.hidden_bias, D.bias, H);
                add_b(D.bias, row, D.bias, H);
                row = D.bias;
            }
            gemv(E.unembed, row, D.base, VOCAB);
        }
        kd_argmax_partial<<<AM_BLOCKS, 256>>>(base, D.folded && !nomk ? D.bias : nullptr, D.fold_b,
                                             VOCAB, skip, D.pv, D.pi);
        kd_argmax_final<<<1, 256>>>(D.pv, D.pi, AM_BLOCKS, D.drafts + i + 1);
    }
}

#include "ink2_vision.cuh"   // pictures: the ViT + projector, the image rows of a prompt

void forward_prefill_device(int T, int pos0, float* all);
void forward_prefill(const int* toks, int T, int pos0, float* all) {
    if (E.prefill_routes && !PF.rows_argmax && !g_pf_route_active) {
        if (const char* rel = std::getenv("INK2_RELEASE_ARENA_PREFILL"); rel && std::atoi(rel) != 0) gpu_fetch_release();
        CK(cudaMemset(E.prefill_routes, 0, (size_t) NL * NE * sizeof(unsigned long long)));
        g_pf_route_active = true;
    }
    kv_fit(pos0 + T);
    pf_layout(T);   // (before the pools are read below: a growth can take slots)
    const bool cpu_verify = PF.rows_argmax && E.cpu && E.lazy_experts;
    g_pf_routed = pf_routed_ok(T);
    if (!g_pf_routed && !cpu_verify) pf_map_staging();
    const size_t ES = (size_t) T * H;
    if (E.offload && !cpu_verify) {   // what decode left in the pools
        std::vector<const uint8_t*> t((size_t) NL * NE);
        CK(cudaMemcpy(t.data(), E.tabA, t.size() * sizeof(void*), cudaMemcpyDeviceToHost));
        for (int l = 0; l < NL; ++l) {
            PF.nonres[l].clear();
            for (int e = 0; e < NE; ++e) if (!t[(size_t) l * NE + e]) PF.nonres[l].push_back(e);
        }
    }
    {
        vec e(ES);
        for (int t = 0; t < T; ++t) embed_row(toks[t] < 0 ? IMAGE_TOKEN : toks[t], &e[(size_t) t * H]);   // (vis_id)
        CK(cudaMemcpyAsync(PF.x0, e.data(), ES * 4, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    const bool small_spec_graph = g_spec_draft_n_max > 0 && T == g_spec_draft_n_max + 1;
    if (PF.rows_argmax && E.graph && (T == DBLK || small_spec_graph)) {
        cudaGraphExec_t& x = g_vexec[T][PF.rows_copy ? 1 : 0];
        CK(cudaMemcpyToSymbolAsync(d_vpos, &pos0, 4, 0, cudaMemcpyHostToDevice, cudaStreamPerThread));
        if (!x) {
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
            forward_prefill_device(T, -1, nullptr);
            CK(cudaStreamEndCapture(cudaStreamPerThread, &g));
            CK(cudaGraphInstantiate(&x, g, 0));
            if (small_spec_graph) std::fprintf(stderr, "INK2_VERIFY_GRAPH rows=%d rows_copy=%d captured\n", T, PF.rows_copy);
        }
        CK(cudaGraphLaunch(x, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        g_slide_last_pos = pos0 + T - 1;
        return;
    }
    forward_prefill_device(T, pos0, all);
    CK(cudaStreamSynchronize(cudaStreamPerThread));
    g_slide_last_pos = pos0 + T - 1;
}
// forward_prefill's device work (pos0 < 0: from d_vpos; `all` only outside a graph)
void forward_rows(RowWorkspace& w, int T, int pos0, bool verify) {
    const size_t ES = (size_t) T * H;
    const bool orc_coda = verify && E.oracle_ready && E.gpu_fetch_active && E.oracle_batch_io_d &&
                          E.oracle_rt && E.oracle_rt->coda_enabled();
    const bool orc_pre2 = verify && E.oracle_ready && E.gpu_fetch_active && E.oracle_batch_io_d &&
                          E.oracle_pre2 && E.oracle_rt && E.oracle_rt->pre_enabled() && E.oracle_rt->pre_needs_emb();
    const int coda_tap_v = E.oracle_rt ? (E.oracle_rt->coda_tap_index() == 3 ? 29 : 17) : 17;
    k_rms<<<T, 512>>>(w.x0, E.embed_norm, w.h, H);
    if (orc_pre2) {
        k_oracle_tap_pre_stage2<<<dim3(1, T), 256>>>(w.h, E.slot_of, E.d_pos, T, E.oracle_pre2_seq_d, E.oracle_batch_io_d);
    }
    if (!verify) vis_inject(T, pos0);   // a picture's rows replace its placeholders' normed embeddings
    int nB = 0, visit = 0;
    auto run = [&](int l, int slot, const float* msgs) {
        g_slot = slot;
        const int cur_v = visit;
        if (w.feat) {
            const int tap = cur_v == 5 ? 0 : cur_v == 23 ? 1 : cur_v == 41 ? 2 : -1;
            if (tap >= 0)
                k_feat_store<<<dim3(H / 256, T), 256>>>(w.h, w.feat, nullptr, tap);
        }
        layer_forward_b(w, l, E.S[slot], nB, msgs, T, pos0, verify ? cur_v : -1);
        ++visit;
        if (l % BLOCK == 0) ++nB;
        std::swap(w.h, w.out);
        if (orc_coda) {
            if (cur_v == 5) {
                k_oracle_tap_coda0_batch<<<dim3((H + 255) / 256, T), 256>>>(w.h, w.ids, E.slot_of, T, E.oracle_batch_io_d);
            } else if (cur_v == coda_tap_v) {
                k_oracle_tap_coda1_batch<<<dim3((H + 255) / 256, T), 256>>>(w.h, E.d_pos, T, E.oracle_coda_seq_d, E.oracle_batch_io_d);
            } else if (cur_v == coda_tap_v + 1) {
                oracle_launch_plan(1);
            }
        }
    };
    for (int l = 0; l < LOOP_BEGIN; ++l) run(l, l, nullptr);
    if (orc_pre2) CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_pf_done, 0));
    const int npre = nB;
    copy_b(w.pre_h, w.h, ES);
    copy_b(w.preB, w.B, npre * ES);
    for (int l = LOOP_BEGIN; l < LOOP_END; ++l) run(l, l, nullptr);
    for (int p = 1; p < PASSES; ++p) {
        const int nprev = nB - (npre + 1);
        copy_b(w.prev, w.B + (npre + 1) * ES, nprev * ES);
        copy_b(w.prev + nprev * ES, w.h, ES);
        copy_b(w.h, w.pre_h, ES);
        copy_b(w.B, w.preB, npre * ES);
        nB = npre;
        for (int i = 0; i < NLOOP; ++i) {
            attnres(w.prev, nprev + 1, E.msg_queries + (size_t) i * 4 * H, 4, w.msgs, nullptr, nullptr, nullptr,
                    nullptr, T);
            run(LOOP_BEGIN + i, NL + (p - 1) * NLOOP + i, w.msgs);
        }
    }
    if (orc_coda) CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_pf_done, 0));
    for (int l = LOOP_END; l < NL; ++l) run(l, l, nullptr);
    copy_b(w.B + nB * ES, w.h, ES);
    attnres(w.B, nB + 1, E.final_query, 1, nullptr, E.norm, nullptr, nullptr, w.mn, T);
    if (w.feat)
        k_feat_store<<<dim3(H / 256, T), 256>>>(w.mn, w.feat, nullptr, 3);
}

// The cache keeps fetched weights, but only committed routes update its frequency history.
__global__ void k_verify_commit_routes(float* counts, const int* routes, int T, int used, float decay) {
    const int l = blockIdx.x, e = threadIdx.x;
    if (l >= LOOP_BEGIN && l < LOOP_END) return;
    const int visit = l < LOOP_BEGIN ? l : l + (PASSES - 1) * NLOOP;
    const int* ids = routes + visit * T * TOPK;
    float c = counts[l * NE + e];
    for (int t = 0; t < used; ++t) {
        for (int k = 0; k < TOPK; ++k)
            if (ids[t * TOPK + k] == e) c = fminf(4.0f, c + 1.0f);
        c *= decay;
    }
    counts[l * NE + e] = c;
}

bool verify_available(int need) {
    if (!g_spec_batch || !kv_room(need) || !E.gpu_fetch_active || !E.nv_core_prefix ||
        E.nslot_nv < LOOP_NV_SLOTS + FETCH_MAX || E.nslot_mx < FETCH_MAX) return false;
    for (int l = 0; l < NL; ++l) {
        if (l >= LOOP_BEGIN && l < LOOP_END) continue;
        if (!E.fetch_layer[l]) return false;
    }
    return true;
}

__global__ void k_verify_margin(const float* logits, const int* best, const int* skip, float* margin) {
    const float* row = logits + (size_t) blockIdx.x * VOCAB;
    const int first = best[blockIdx.x];
    float second = -INFINITY;
    for (int i = threadIdx.x; i < VOCAB; i += blockDim.x)
        if (i != first && i != *skip) second = fmaxf(second, row[i]);
    __shared__ float warps[32];
    second = warp_max(second);
    if ((threadIdx.x & 31) == 0) warps[threadIdx.x / 32] = second;
    __syncthreads();
    if (threadIdx.x < 32) {
        second = warp_max(warps[threadIdx.x]);
        if (!threadIdx.x) margin[blockIdx.x] = row[first] - second;
    }
}

void verify_device(int T, bool copy_logits) {
    forward_rows(V, T, -1, true);
    if (E.oracle_ready && E.gpu_fetch_active && E.oracle_batch_io_d) {
        k_oracle_pack_verify_outer<<<T, 12 * TOPK>>>(V.ids, T, E.oracle_batch_io_d);
    }
    if (T > 4 && E.unembed.d) {
        k_gemv_bf16_multi<2><<<(VOCAB + 15) / 16, 256>>>(E.unembed.d, V.mn, H, V.lg, VOCAB, VOCAB, H, T);
    } else {
        gemv_multi(E.unembed, 0, VOCAB, V.mn, H, V.lg, VOCAB, T);
    }
    k_softcap<<<(T * VOCAB + 255) / 256, 256>>>(V.lg, T * VOCAB, LOGIT_CAP);
    k_rows_argmax<<<T, 1024>>>(V.lg, VOCAB, V.best, E.d_pos + 1);
    if (!verify_exact()) k_verify_margin<<<T, 1024>>>(V.lg, V.best, E.d_pos + 1, V.margin);
    if (copy_logits) {
        CK(cudaMemcpyAsync(V.host_logits, V.lg, (size_t) T * VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

bool verify_run(const int* ids, int T, int pos, int skip, bool copy_logits, int* best, float* margin) {
    for (int t = 0; t < T; ++t) embed_row(ids[t], V.host_embed + (size_t) t * H);
    E.h_pos[0] = pos;
    E.h_pos[1] = skip;
    CK(cudaMemcpyAsync(V.x0, V.host_embed, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpyAsync(E.d_pos, E.h_pos, 2 * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpyToSymbolAsync(d_vpos, E.h_pos, sizeof(int), 0, cudaMemcpyHostToDevice));
    const bool graph_width = E.graph && !g_batch_graph_oom && T == g_spec_draft_n_max + 1;
    if (graph_width) {
        if (!g_batch_exec) {
            size_t fr0 = 0, fr1 = 0, tot = 0;
            CK(cudaMemGetInfo(&fr0, &tot));
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
            verify_device(T, copy_logits);
            CK(cudaStreamEndCapture(cudaStreamPerThread, &graph));
            const cudaError_t result = cudaGraphInstantiate(&g_batch_exec, graph, 0);
            CK(cudaGraphDestroy(graph));
            if (result == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                g_batch_graph_oom = true;
                std::fprintf(stderr, "INK2_VERIFY_GRAPH eager fallback after graph allocation failure\n");
            } else {
                CK(result);
                CK(cudaMemGetInfo(&fr1, &tot));
                if (std::getenv("INK2_SPEC_DIAG")) {
                    std::fprintf(stderr, "INK2_GRAPH_MEM name=verify rows=%d used_bytes=%zu free_after=%zu\n",
                                 T, fr0 > fr1 ? fr0 - fr1 : 0, fr1);
                }
            }
        }
    }
    const bool graph = graph_width && !g_batch_graph_oom;
    if (E.oracle_ready && E.gpu_fetch_active && E.oracle_batch_io_d && E.oracle_rt && E.oracle_rt->pre_enabled()) {
        CK(cudaStreamWaitEvent(cudaStreamPerThread, E.ev_pre_done, 0));
    }
    if (graph) CK(cudaGraphLaunch(g_batch_exec, cudaStreamPerThread));
    else verify_device(T, copy_logits);
    CK(cudaMemcpy(best, V.best, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost));
    if (!verify_exact()) CK(cudaMemcpy(margin, V.margin, (size_t) T * sizeof(float), cudaMemcpyDeviceToHost));
    return graph;
}

void forward_prefill_device(int T, int pos0, float* all) {
    forward_rows(PF, T, pos0, false);
    if (PF.rows_argmax) {   // softcap is monotonic: argmax of the raw logits
        gemv_multi(E.unembed, 0, VOCAB, PF.mn, H, PF.lg, VOCAB, T);
        k_rows_argmax<<<T, 1024>>>(PF.lg, VOCAB, PF.am);
        if (PF.rows_copy) {   // sampling: every row's softcapped logits
            k_softcap<<<(unsigned) (((size_t) T * VOCAB + 255) / 256), 256>>>(PF.lg, T * VOCAB, LOGIT_CAP);
            CK(cudaMemcpyAsync(PF.rows_host, PF.lg, (size_t) T * VOCAB * 4, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        }
        return;
    }
    gemv(E.unembed, PF.mn + (size_t) (T - 1) * H, E.logits, VOCAB);
    k_softcap<<<(VOCAB + 255) / 256, 256>>>(E.logits, VOCAB, LOGIT_CAP);
    if (all) {   // every position (verification): the unembedding in slices of 8192 rows
        for (int r0 = 0; r0 < VOCAB; r0 += 8192) {
            const int n = std::min(8192, VOCAB - r0);
            sgemm(wf32(E.unembed, r0, n), n, H, PF.mn, H, PF.lg, n, T);
            k_softcap<<<(unsigned) (((size_t) T * n + 255) / 256), 256>>>(PF.lg, T * n, LOGIT_CAP);
            CK(cudaMemcpy2DAsync(all + r0, (size_t) VOCAB * 4, PF.lg, (size_t) n * 4, (size_t) n * 4, T,
                                 cudaMemcpyDeviceToHost, cudaStreamPerThread));
        }
    }
}

std::vector<int> parse_ids(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
        char* end = nullptr;
        const long x = std::strtol(p, &end, 10);
        if (end == p) break;   // trailing whitespace / newline: no number, nothing pushed
        v.push_back((int) x);
        p = *end == ',' ? end + 1 : end;
    }
    return v;
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int EOS_ID = 200006;   // <|content_model_end_sampling|> (generation_config.json)

// sampling on the host: greedy without a temperature
struct Sampler {
    float temp = 0.0f, top_p = 1.0f, min_p = 0.0f;
    float repeat_penalty = 1.0f, frequency_penalty = 0.0f, presence_penalty = 0.0f;
    int top_k = 0;
    int repeat_last_n = 64;
    bool ignore_eos = false;
    std::mt19937_64 rng{std::random_device{}()};
    std::deque<int> recent;
    std::unordered_map<int, int> counts;

    bool has_penalties() const {
        return repeat_last_n > 0 && (repeat_penalty != 1.0f || frequency_penalty != 0.0f || presence_penalty != 0.0f);
    }

    void accept(int token) {
        if (!has_penalties()) return;
        if (recent.size() >= (size_t) repeat_last_n) {
            const int old = recent.front();
            recent.pop_front();
            auto it = counts.find(old);
            if (it != counts.end() && --it->second == 0) counts.erase(it);
        }
        recent.push_back(token);
        ++counts[token];
    }
};
// the sampler's distribution over the logits lg (temp > 0): candidates within 20.8 temp of the max, sorted, top_k,
// min_p, top_p; unnormalized weights p (total = their sum)
struct Dist {
    std::vector<std::pair<float, int>> c;
    std::vector<double> p;
    size_t keep = 0;
    double total = 0.0;
};
Dist make_dist(const float* lg, const Sampler& s) {
    Dist d;
    int best = -1;
    for (int i = 0; i < VOCAB; ++i)
        if (!(s.ignore_eos && i == EOS_ID) && (best < 0 || lg[i] > lg[best])) best = i;
    if (best < 0) return d;
    const float mx = lg[best], thr = mx - 20.8f * s.temp;   // exp(-20.8) ~ 1e-9 of the top probability: never matters
    for (int i = 0; i < VOCAB; ++i)
        if (lg[i] >= thr && !(s.ignore_eos && i == EOS_ID)) d.c.push_back({lg[i], i});
    std::sort(d.c.begin(), d.c.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
    if (s.top_k > 0 && (int) d.c.size() > s.top_k) d.c.resize(s.top_k);
    d.p.resize(d.c.size());
    for (size_t i = 0; i < d.c.size(); ++i) d.p[i] = std::exp((double) (d.c[i].first - mx) / s.temp);
    d.keep = d.c.size();
    if (s.min_p > 0.0f)
        for (size_t i = 0; i < d.keep; ++i) if (d.p[i] < s.min_p * d.p[0]) { d.keep = i; break; }
    double acc = 0.0, total = 0.0;
    for (size_t i = 0; i < d.keep; ++i) total += d.p[i];
    if (s.top_p < 1.0f) {
        for (size_t i = 0; i < d.keep; ++i) { acc += d.p[i]; if (acc >= s.top_p * total) { d.keep = i + 1; break; } }
        total = 0.0;
        for (size_t i = 0; i < d.keep; ++i) total += d.p[i];
    }
    d.total = total;
    return d;
}
// a draw from d, optionally with one token removed (the residual of a rejected greedy draft)
int draw(const Dist& d, std::mt19937_64& rng, int exclude = -1) {
    double total = d.total;
    for (size_t i = 0; i < d.keep; ++i) if (d.c[i].second == exclude) total -= d.p[i];
    double u = std::uniform_real_distribution<double>(0.0, total)(rng);
    int last = -1;
    for (size_t i = 0; i < d.keep; ++i) {
        if (d.c[i].second == exclude) continue;
        last = d.c[i].second;
        u -= d.p[i];
        if (u <= 0.0) return last;
    }
    return last;
}
double prob(const Dist& d, int tok) {
    for (size_t i = 0; i < d.keep; ++i) if (d.c[i].second == tok) return d.p[i] / d.total;
    return 0.0;
}
std::vector<float> adjust_logits(const float* lg, const Sampler& s) {
    std::vector<float> adjusted;
    if (s.has_penalties()) {
        adjusted.assign(lg, lg + VOCAB);
        for (const auto& [token, count] : s.counts) {
            if (token < 0 || token >= VOCAB) continue;
            float& logit = adjusted[token];
            if (logit <= 0.0f) logit *= s.repeat_penalty;
            else logit /= s.repeat_penalty;
            logit -= (float) count * s.frequency_penalty + s.presence_penalty;
        }
    }
    return adjusted;
}
int sample(const float* lg, Sampler& s) {
    std::vector<float> adjusted = adjust_logits(lg, s);
    if (!adjusted.empty()) lg = adjusted.data();
    int token = -1;
    if (s.temp <= 0.0f) {
        int best = -1;
        for (int i = 0; i < VOCAB; ++i)
            if (!(s.ignore_eos && i == EOS_ID) && (best < 0 || lg[i] > lg[best])) best = i;
        token = best;
    } else {
        token = draw(make_dist(lg, s), s.rng);
    }
    if (token >= 0) s.accept(token);
    return token;
}
int sample(const vec& lg, Sampler& s) { return sample(lg.data(), s); }

#include "ink2_session.cuh"
#include "ink2_prompt_state.cuh"

}  // namespace

int ink2_engine_main(int argc, char** argv) {
    const bool spec_audit = std::getenv("INK2_VERIFY_AUDIT") != nullptr;
    const bool check_transaction = spec_audit && std::getenv("INK2_VERIFY_CHECK_TRANSACTION") != nullptr;
    const bool spec_diag = std::getenv("INK2_SPEC_DIAG") && std::atoi(std::getenv("INK2_SPEC_DIAG")) != 0;
    if (const char* r = std::getenv("INK2_RPW")) g_rpw = std::atoi(r);
    if (const char* r = std::getenv("INK2_SEL_RPW")) g_sel_rpw = std::atoi(r);
    if (const char* r = std::getenv("INK2_GEMV_MINB")) g_gemv_min_blocks = std::atoi(r);
    if (const char* r = std::getenv("INK2_OFF_MARGIN_MIB")) g_off_margin_mib = std::atoi(r);
    if (const char* r = std::getenv("INK2_GRP_R")) g_grp_r = std::atoi(r);
    if (const char* r = std::getenv("INK2_DRAFT_ABL")) g_draft_abl = std::atoi(r);
    if (const char* r = std::getenv("INK2_GG_RPW")) g_gg_rpw = std::atoi(r);
    if (const char* r = std::getenv("INK2_ROUTED_MAX")) g_pf_routed_max = std::atoi(r);
    if (const char* r = std::getenv("INK2_DQ_MIN")) g_dq_min = std::atoi(r);
    if (const char* r = std::getenv("INK2_MX_POOL_FRACTION")) g_off_mx_fraction = std::clamp((float) std::atof(r), 0.05f, 0.95f);
    if (const char* r = std::getenv("INK2_MX_EVICT_FRACTION")) g_off_mx_evict_frac = std::clamp((float) std::atof(r), 0.05f, 0.95f);
    if (const char* r = std::getenv("INK2_GPU_FETCH")) E.gpu_fetch = std::atoi(r) != 0;
    if (const char* r = std::getenv("INK2_ORACLE")) E.oracle_on = std::atoi(r) != 0;
    if (const char* r = std::getenv("INK2_ORACLE_PRE_SLICE")) E.oracle_pre_slice = std::atoi(r);
    if (const char* r = std::getenv("INK2_ORACLE_FETCH_BLOCKS")) E.oracle_fetch_blocks = std::atoi(r);
    if (const char* r = std::getenv("INK2_PLACE")) g_place_freq = std::string(r) != "lru";
    if (const char* r = std::getenv("INK2_DECAY")) g_decay = (float) std::atof(r);
    if (const char* r = std::getenv("INK2_GAIN")) g_gain = (float) std::atof(r);
    if (const char* r = std::getenv("INK2_SPLIT_FETCH")) g_split_fetch = std::max(0, std::atoi(r));
    if (const char* r = std::getenv("INK2_FETCH_BLOCKS")) {
        g_fetch_blocks = std::clamp(std::atoi(r), 1, FETCH_BLOCKS);
        g_fetch_blocks_override = true;
    }
    if (const char* r = std::getenv("INK2_NV_H16")) g_nv_h16 = std::atoi(r) != 0;
    {
        int major = 0, minor = 0, sm_count = 0;   // default Q8 wide before Ampere only; tune GEMV min blocks / RPW per SM count
        CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
        CK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0));
        const bool sm86 = major == 8 && minor == 6;
        const char* native_gemm = std::getenv("INK2_NATIVE_GEMM");
        if (sm86 && !native_gemm) {
            g_native_gemm_fast = true;
            g_native_gemm = TN;
        } else if (sm86 && native_gemm) {
            g_native_gemm_fast = std::strcmp(native_gemm, "fast") == 0;
            g_native_gemm_bf16 = std::strcmp(native_gemm, "bf16") == 0;
            g_native_gemm = g_native_gemm_fast || g_native_gemm_bf16 ? TN : std::atoi(native_gemm);
        }
        CK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));
        if (!std::getenv("INK2_GEMV_MINB") && sm_count > 0) g_gemv_min_blocks = 2 * sm_count;
        if (!std::getenv("INK2_RPW") && sm_count > 0 && sm_count <= 32) g_rpw = 8;
        const int w = std::getenv("INK2_Q8_WIDE") ? std::atoi(std::getenv("INK2_Q8_WIDE")) : (major < 8);
        CK(cudaMemcpyToSymbol(c_q8w, &w, sizeof(int)));
    }
    std::string dir, dump_logits, rec_path, freq_path, placement_path, export_placement_path, replay_tokens_path, wait_trace_path;
    std::string draft_checkpoint;
    std::string save_prompt_state, load_prompt_state;
    std::vector<std::string> vis_paths;   // --image (one per placeholder of --tokens, in order)
    std::string vis_pixels;               // --vis-pixels: the ViT alone on a processor pixel tensor
    std::vector<int> ids, replay_ids;
    int n_gen = 32;
    bool serve = false, spec = false, spec_ngram_mod = false;
    int cc_mib = 0, cc_min = 512;   // --conversation-cache-mib / -min-tokens (ink2_session.cuh)
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--serve") { serve = true; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "option %s needs a value\n", a.c_str()); return 2; }
        const char* v = argv[++i];
        if (a == "--model") dir = v;
        else if (a == "--tokens") ids = parse_ids(v);
        else if (a == "--tokens-file") {
            FILE* f = std::fopen(v, "r");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", v); return 2; }
            std::string text;
            for (int c; (c = std::fgetc(f)) != EOF;) text += (char) c;
            std::fclose(f);
            ids = parse_ids(text.c_str());
        }
        else if (a == "--replay-tokens-file") {
            replay_tokens_path = v;
            FILE* f = std::fopen(v, "r");
            if (!f) { std::fprintf(stderr, "cannot open %s\n", v); return 2; }
            std::string text;
            for (int c; (c = std::fgetc(f)) != EOF;) text += (char) c;
            std::fclose(f);
            replay_ids = parse_ids(text.c_str());
        }
        else if (a == "--n") n_gen = std::atoi(v);
        else if (a == "--ctx" || a == "--max-context") E.ctx = std::atoi(v);
        else if (a == "--dump-logits") dump_logits = v;
        else if (a == "--save-prompt-state") save_prompt_state = v;
        else if (a == "--load-prompt-state") load_prompt_state = v;
        else if (a == "--graph") E.graph = std::atoi(v) != 0;
        else if (a == "--chunk") PF.TP = std::atoi(v);
        else if (a == "--tc") PF.tc = std::atoi(v) != 0;
        else if (a == "--vram-reserve-mib") E.reserve_mib = std::atoi(v);
        else if (a == "--spec") spec = std::atoi(v) != 0;
        else if (a == "--spec-ngram-mod") spec_ngram_mod = std::atoi(v) != 0;
        else if (a == "--spec-ngram-mod-n-match") g_ngram_match = std::atoi(v);
        else if (a == "--spec-ngram-mod-n-min") g_ngram_min = std::atoi(v);
        else if (a == "--spec-ngram-mod-n-max") g_ngram_max = std::atoi(v);
        else if (a == "--draft-checkpoint") draft_checkpoint = v;
        else if (a == "--spec-draft-n-max") g_spec_draft_n_max = std::atoi(v);
        else if (a == "--cpu-threads") E.cpu_threads = std::atoi(v);
        else if (a == "--kv-grow") E.grow = std::atoi(v) != 0;
        else if (a == "--conversation-cache-mib") cc_mib = std::atoi(v);
        else if (a == "--conversation-cache-min-tokens") cc_min = std::atoi(v);
        else if (a == "--kv-grow-step") E.grow_step = std::max(CHUNK, std::atoi(v) / CHUNK * CHUNK);
        else if (a == "--kv") {   // common format aliases: fp16, int8
            const std::string k = v;
            if (k == "f16" || k == "fp16") E.kvm = 1;
            else if (k == "f32" || k == "fp32") E.kvm = 0;
            else if (k == "i8" || k == "int8") E.kvm = 2;
            else if (k == "i8r") E.kvm = 3;
            else if (k == "k8v4") E.kvm = 4;
            else if (k == "k8v8") E.kvm = 5;
            else { std::fprintf(stderr, "--kv %s: this engine has f16 (fp16), f32, i8 (int8), i8r, k8v4 and k8v8\n", v); return 2; }
        }
        // The KV cache is always resident here and prefill has one form.
        else if (a == "--kv-resident" || a == "--prefill" || a == "--conversation-cache-slots") std::fprintf(stderr, "[ink2] %s %s ignored\n", a.c_str(), v);
        else if (a == "--record-routing") { rec_path = v; E.rec_mode = 1; }
        else if (a == "--force-routing") { rec_path = v; E.rec_mode = 2; }
        else if (a == "--expert-placement") placement_path = v;
        else if (a == "--export-placement") export_placement_path = v;
        else if (a == "--wait-trace") wait_trace_path = v;
        else if (a == "--expert-frequencies") freq_path = v;
        else if (a == "--image") vis_paths.push_back(v);
        else if (a == "--vis-pixels") vis_pixels = v;
        else if (a == "--dump-image-emb") g_vis.dump = v;
        else if (a == "--image-max-tokens") g_vis.max_tokens = std::atoi(v);
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (spec_ngram_mod) {
        spec = true;
        g_spec_ngram_mod = true;
        if (!draft_checkpoint.empty() || g_ngram_match < 1 || g_ngram_match > 256 || g_ngram_min < 0 ||
            g_ngram_max < 1 || g_ngram_max >= DBLK || g_ngram_min > g_ngram_max) {
            std::fprintf(stderr, "native ngram-mod needs no draft checkpoint, n-match 1..256, n-min 0..n-max, and n-max 1..%d\n", DBLK - 1);
            return 2;
        }
        g_spec_draft_n_max = g_ngram_max;
        g_ngram_mod = std::make_unique<NativeNgramMod>(g_ngram_match);
        std::fprintf(stderr, "native ngram-mod: n-match=%d n-min=%d n-max=%d cache=%.1f MiB\n",
                     g_ngram_match, g_ngram_min, g_ngram_max, g_ngram_mod->size_bytes() / 1048576.0);
    }
    if (!freq_path.empty()) {
        FILE* f = std::fopen(freq_path.c_str(), "r");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", freq_path.c_str()); return 1; }
        E.expert_freq.assign((size_t) NL * NE, 0);
        int l, e, n, entries = 0;
        for (;;) {
            const int got = std::fscanf(f, "%d %d %d", &l, &e, &n);
            if (got == EOF) break;
            if (got != 3 || l < 0 || l >= NL || e < 0 || e >= NE || n < 0) {
                std::fprintf(stderr, "invalid expert frequency file %s\n", freq_path.c_str());
                std::fclose(f);
                return 1;
            }
            E.expert_freq[(size_t) l * NE + e] += (uint32_t) n;
            ++entries;
        }
        std::fclose(f);
        std::fprintf(stderr, "expert placement: read %d route-count entries\n", entries);
    }
    if (E.grow) vmm_init();
    if (dir.empty() || (ids.empty() && !serve && vis_pixels.empty())) {
        std::fprintf(stderr, "usage: bel-inkling2 --model DIR (--serve | --tokens IDS | --tokens-file F) [--n N] [--ctx N] "
                             "[--chunk N] [--tc 0|1] [--kv f16|fp16|f32|i8|int8|i8r|k8v4|k8v8] [--kv-grow 1 [--kv-grow-step N]] [--vram-reserve-mib N [--cpu-threads N]] [--expert-frequencies FILE] [--record-routing F | --force-routing F] [--replay-tokens-file F] [--expert-placement F] [--export-placement F] [--wait-trace F] [--spec 0|1 [--spec-draft-n-max 1|2] | --spec-ngram-mod 1 [--spec-ngram-mod-n-match N --spec-ngram-mod-n-min N --spec-ngram-mod-n-max N]] [--dump-logits F] [--conversation-cache-mib N [--conversation-cache-min-tokens N]] [--image FILE ... [--image-max-tokens N] [--dump-image-emb F]] [--vis-pixels F]\n");
        return 2;
    }
    if (!replay_tokens_path.empty() && (replay_ids.empty() || (int) replay_ids.size() != n_gen)) {
        std::fprintf(stderr, "--replay-tokens-file must contain exactly --n token IDs\n");
        return 2;
    }
    if (!replay_tokens_path.empty() && E.rec_mode != 2) {
        std::fprintf(stderr, "--replay-tokens-file needs --force-routing for a fixed-route comparison\n");
        return 2;
    }
    for (int id : replay_ids) {
        if (id < 0 || id >= VOCAB) { std::fprintf(stderr, "invalid token ID %d in --replay-tokens-file\n", id); return 2; }
    }
    if (serve && (E.rec_mode || !placement_path.empty() || !export_placement_path.empty() || !replay_tokens_path.empty() || !wait_trace_path.empty())) {
        std::fprintf(stderr, "route and placement replay options need standalone mode\n");
        return 2;
    }
    const char* latent_path = std::getenv("INK2_KV_LATENT");
    const char* sparse_mode = std::getenv("INK2_CISA");
    const bool experimental_attention = (latent_path && *latent_path) || (sparse_mode && std::atoi(sparse_mode) != 0);
    const bool sparse_attention = sparse_mode && std::atoi(sparse_mode) != 0;
    const bool server_audit = serve && !spec && std::getenv("INK2_ALLOW_TUNING_OVERRIDE") &&
                              std::getenv("INK2_SERVER_ATTENTION_AUDIT");
    if ((!save_prompt_state.empty() || !load_prompt_state.empty()) &&
        ((serve && !server_audit) || spec || PF.TP <= 0 || !vis_paths.empty() || !vis_pixels.empty() || !dump_logits.empty() ||
         E.rec_mode || (!save_prompt_state.empty() && !load_prompt_state.empty()))) {
        std::fprintf(stderr, "prompt state needs chunked text decode without speculation, logit dumps or route replay\n");
        return 2;
    }
    if (!save_prompt_state.empty() && std::filesystem::exists(save_prompt_state)) {
        std::fprintf(stderr, "prompt state already exists: %s\n", save_prompt_state.c_str());
        return 2;
    }
    if (experimental_attention) {
        if (spec && (!g_spec_ngram_mod || sparse_attention)) {
            std::fprintf(stderr, "latent attention supports native ngram-mod only with dense attention; DSpark and sparse CISA are unsupported\n");
            return 2;
        }
        if (E.ctx <= 0 || E.ctx > 262144) {
            std::fprintf(stderr, "latent attention development supports up to 262144 positions\n");
            return 2;
        }
    }
    g_spec_sequential = spec && !draft_checkpoint.empty();
    if (!draft_checkpoint.empty() && (!g_spec_sequential || !serve || DBLK != 8 ||
                                      g_spec_draft_n_max < 1 || g_spec_draft_n_max >= DBLK)) {
        std::fprintf(stderr, "--draft-checkpoint needs --serve, --spec 1, a block of 8, and 1 to 7 proposals\n");
        return 2;
    }
    if (g_spec_sequential) {
        g_draft_abl = 0;
        const char* mode = std::getenv("INK2_DSPARK_VERIFY");
        if (mode && std::strcmp(mode, "batched") == 0) g_spec_batch = true;
        else if (mode && std::strcmp(mode, "sequential") != 0) {
            std::fprintf(stderr, "INK2_DSPARK_VERIFY expects batched or sequential\n");
            return 2;
        }
        if (g_spec_batch) {
            int verify_margin = VERIFY_GRAPH_MARGIN_MIB;
            if (const char* vm = std::getenv("INK2_VERIFY_GRAPH_MARGIN_MIB")) verify_margin = std::atoi(vm);
            g_off_margin_mib += verify_margin;
            std::fprintf(stderr, "DSpark verifier: batched GPU, batched oracle=%d\n", E.oracle_on ? 1 : 0);
        }
    }
    if (!g_spec_ngram_mod && !g_spec_sequential && (g_spec_draft_n_max < 0 || g_spec_draft_n_max > 2)) {
        std::fprintf(stderr, "--spec-draft-n-max must be 1 or 2\n");
        return 2;
    }
    if (!g_spec_ngram_mod && g_spec_draft_n_max > 0 && (!spec || !E.graph || E.cpu_threads <= 0 || E.reserve_mib < 0)) {
        std::fprintf(stderr, "--spec-draft-n-max needs --spec 1, --graph 1, --vram-reserve-mib, and --cpu-threads\n");
        return 2;
    }
    if (serve && PF.TP <= 0) { std::fprintf(stderr, "--serve needs --chunk > 0\n"); return 2; }
    if (E.cpu_threads > 0) {   // CPU decode and verifier misses
        if (E.reserve_mib < 0) { std::fprintf(stderr, "--cpu-threads needs --vram-reserve-mib (expert offload)\n"); return 2; }
        if (spec && !g_spec_ngram_mod && E.graph && g_spec_draft_n_max == 0) {
            std::fprintf(stderr, "--cpu-threads with --spec needs --graph 0 until the captured CPU verifier matches the uncaptured path\n");
            return 2;
        }
        if (!ink2cpu::isa()) { std::fprintf(stderr, "--cpu-threads: this CPU has no AVX2 + FMA + F16C\n"); return 2; }
        E.cpu = true;
    }
    if ((!placement_path.empty() || !export_placement_path.empty()) && (!E.cpu || !E.grow || spec)) {
        std::fprintf(stderr, "placement files need --vram-reserve-mib, --cpu-threads, --kv-grow 1, and --spec 0\n");
        return 2;
    }
    if (!serve && (int) ids.size() + n_gen > E.ctx) { std::fprintf(stderr, "prompt + n exceeds --ctx %d\n", E.ctx); return 2; }
    Ckpt ck;
    Gguf gg;
    g_is_gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;
    if (g_spec_ngram_mod && g_is_gguf) {
        std::fprintf(stderr, "native ngram-mod requires a native safetensors Inkling checkpoint\n");
        return 2;
    }
    if (g_is_gguf && (!save_prompt_state.empty() || !load_prompt_state.empty())) {
        std::fprintf(stderr, "prompt state requires the native safetensors checkpoint\n");
        return 2;
    }
    // CBA: no GGUF CPU expert kernels (ink2_cpu decodes NVFP4 / MXFP8 only) and no drafter tensors in a GGUF: refused
    // until IQ3_S / IQ4_NL / Q8_0 CPU dots and a GGUF drafter exist
    if (g_is_gguf && E.cpu) { std::fprintf(stderr, "--cpu-threads: not with a GGUF model (no GGUF CPU expert kernels yet)\n"); return 2; }
    if (g_is_gguf && spec) { std::fprintf(stderr, "--spec: not with a GGUF model (no drafter for it yet)\n"); return 2; }
    if (g_is_gguf) {   // --model FILE.gguf: llama.cpp's merged inkling2_loop layout
        const std::string e = gg_open(dir, gg);
        if (!e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        g_gg = &gg;
    } else {
        ck.path = dir + "/model-00001-of-00001.safetensors";
        const std::string e = bel::safetensors::read_header(ck.path, ck.st);
        if (!e.empty()) { std::fprintf(stderr, "%s\n", e.c_str()); return 1; }
        if (E.cpu) {
            const std::string m = ck.map_file();
            if (!m.empty()) { std::fprintf(stderr, "%s\n", m.c_str()); return 1; }
        }
        E.ck = &ck;
    }
    if (!vis_pixels.empty()) return vis_cli_pixels(vis_pixels);
    const double t_load = now_ms();
    if (g_is_gguf) load_gguf();
    else load();
    if (PF.TP > 0) {
        PF_RING_EXTRA = PF.TP;
        if (const char* p = std::getenv("INK2_RING_EXTRA")) {
            const int extra = std::atoi(p);
            if (extra > 0) {
                if (extra < PF.TP || extra > E.ctx) {
                    std::fprintf(stderr, "INK2_RING_EXTRA must be between --chunk and --max-context\n");
                    return 2;
                }
                PF_RING_EXTRA = extra;
            }
        }
    }
    if (g_spec_batch) PF_RING_EXTRA = std::max(PF_RING_EXTRA, SMALL_T);
    if (!load_prompt_state.empty()) {
        PF_RING_EXTRA = 0;
        g_slide_compact = true;
    }
    g_latent.init_from_env();
    g_cisa.init_from_env();
    if (g_cisa.sparse_prefill && (!save_prompt_state.empty() || !load_prompt_state.empty())) {
        std::fprintf(stderr, "prompt state requires dense prefill\n");
        return 2;
    }
    alloc_state();
    if (server_audit) E.audit_demand = (unsigned long long*) dalloc(NL * sizeof(unsigned long long));
    // Small-batch DSpark uses a compact verify workspace after the prompt buffers are released.
    g_pf_elastic = E.grow && E.offload && (!spec || g_spec_draft_n_max > 0);
    if (PF.TP > 0) alloc_prefill(!dump_logits.empty());
    const size_t rec_n = (size_t) NCALLS * E.ctx * TOPK;
    if (E.rec_mode) {
        E.rec = (int*) dalloc(rec_n * sizeof(int));
        if (E.rec_mode == 1) CK(cudaMemset(E.rec, 0xff, rec_n * sizeof(int)));
    }
    if (!wait_trace_path.empty()) {
        E.wait_ticks = (unsigned long long*) dalloc((size_t) NCALLS * E.ctx * sizeof(unsigned long long));
        CK(cudaMemset(E.wait_ticks, 0, (size_t) NCALLS * E.ctx * sizeof(unsigned long long)));
    }
    if (E.rec_mode == 2) {
        std::vector<int> r(rec_n);
        FILE* f = std::fopen(rec_path.c_str(), "rb");
        if (!f || std::fread(r.data(), sizeof(int), rec_n, f) != rec_n) { std::fprintf(stderr, "cannot read %s (same --ctx?)\n", rec_path.c_str()); return 1; }
        std::fclose(f);
        const size_t needed = ids.size() + (replay_tokens_path.empty() ? (size_t) n_gen : replay_ids.size());
        for (int slot = 0; slot < NCALLS; ++slot)
            for (size_t pos = 0; pos < needed; ++pos)
                for (int k = 0; k < TOPK; ++k) {
                    const int id = r[((size_t) slot * E.ctx + pos) * TOPK + k];
                    if (id < 0 || id >= NE) {
                        std::fprintf(stderr, "routing file %s has no valid route at visit %d position %zu\n", rec_path.c_str(), slot, pos);
                        return 1;
                    }
                }
        CK(cudaMemcpy(E.rec, r.data(), rec_n * sizeof(int), cudaMemcpyHostToDevice));
    }
    if (spec && !g_spec_ngram_mod) {
        if (PF.TP < 256) { std::fprintf(stderr, "--spec needs --chunk >= 256\n"); return 2; }
        draft_load(g_spec_sequential ? draft_checkpoint : dir + "/mtp.safetensors");
        const size_t features = (size_t) PF.TP * 4 * H * sizeof(__nv_bfloat16);
        PF.feat = (__nv_bfloat16*) pf_alloc(features);
        const size_t decode_features = (size_t) (g_spec_sequential ? 1 : FRING) * 4 * H * sizeof(__nv_bfloat16);
        g_fring = (__nv_bfloat16*) dalloc(decode_features);
        std::fprintf(stderr, "INK2_DSPARK_FEATURES prompt_max=%zu decode=%zu\n", features, decode_features);
    }
    if (spec && !g_spec_sequential) {
        PF.spm = dfloats((size_t) SPLIT_MAX * AQ * NQ);
        PF.spl = dfloats((size_t) SPLIT_MAX * AQ * NQ);
        PF.spo = dfloats((size_t) SPLIT_MAX * AQ * QD);
        PF.am = (int*) dalloc(DBLK * 4);
        CK(cudaHostAlloc((void**) &PF.rows_host, (size_t) DBLK * VOCAB * 4, cudaHostAllocDefault));
        if (spec_diag && E.cpu) {
            PF.verify_cpu_unique = (unsigned*) dalloc(NL * 4);
            PF.verify_cpu_rows = (unsigned*) dalloc(NL * 4);
        }
    }
    if (g_spec_batch) {
        if (const char* kernel = std::getenv("INK2_VERIFY_EXPERT_KERNEL")) {
            if (std::strcmp(kernel, "gemv") == 0) g_verify_kernel = VerifyExpertKernel::gemv;
            else if (std::strcmp(kernel, "prefill") == 0) g_verify_kernel = VerifyExpertKernel::prefill;
            else if (std::strcmp(kernel, "grouped") == 0) g_verify_kernel = VerifyExpertKernel::grouped;
            else if (std::strcmp(kernel, "native") == 0) g_verify_kernel = VerifyExpertKernel::native;
            else throw std::runtime_error("invalid INK2_VERIFY_EXPERT_KERNEL");
        }
        if (const char* tile = std::getenv("INK2_VERIFY_TILE_ROWS")) {
            if (std::strlen(tile) != 1 || tile[0] < '1' || tile[0] > '4')
                throw std::runtime_error("INK2_VERIFY_TILE_ROWS expects 1 to 4");
            g_verify_tile_rows = tile[0] - '0';
        }
        if (const char* fetch = std::getenv("INK2_VERIFY_FETCH_ORDER")) {
            if (std::strcmp(fetch, "serial") == 0) g_verify_fetch = VerifyFetchOrder::serial;
            else if (std::strcmp(fetch, "early") == 0) g_verify_fetch = VerifyFetchOrder::early;
            else if (std::strcmp(fetch, "overlap") != 0) throw std::runtime_error("invalid INK2_VERIFY_FETCH_ORDER");
        }
        if (g_verify_kernel == VerifyExpertKernel::native && (!g_nv_h16 || g_sel_rpw != 2)) {
            g_verify_kernel = VerifyExpertKernel::gemv;
            std::fprintf(stderr, "DSpark verifier: repeated GEMV for custom decode expert settings\n");
        }
        alloc_verify(g_spec_draft_n_max + 1);
    }
    if (E.offload) setup_offload();
    if (E.cpu) setup_cpu();
    if (serve) sess_init(cc_mib, cc_min);

    vec logits(VOCAB);
    const char* debug_pos_env = std::getenv("INK2_DEBUG_LOGIT_POS");
    const int debug_logit_pos = debug_pos_env ? std::atoi(debug_pos_env) : -1;
    FILE* debug_step_logits = std::getenv("INK2_DEBUG_STEP_LOGITS")
        ? std::fopen(std::getenv("INK2_DEBUG_STEP_LOGITS"), "wb") : nullptr;
    FILE* debug_verify_logits = std::getenv("INK2_DEBUG_VERIFY_LOGITS")
        ? std::fopen(std::getenv("INK2_DEBUG_VERIFY_LOGITS"), "wb") : nullptr;
    auto step = [&](int tok, int pos, bool want_logits, int skip_tok = -1) {
        kv_fit(pos + 1);
        full_split_fit(pos);
        g_slide_last_pos = pos;
        E.h_pos[0] = pos;
        E.h_pos[1] = skip_tok;
        CK(cudaMemcpyAsync(E.d_pos, E.h_pos, 8, cudaMemcpyHostToDevice));
        upload_embed(tok);
        if (!E.graph) {
            forward_device();
        } else {
            if (!E.exec) {   // built once: every launch reads the position from E.d_pos
                cudaGraph_t g;
                CK(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeRelaxed));
                forward_device();
                CK(cudaStreamEndCapture(cudaStreamPerThread, &g));
                CK(cudaGraphInstantiate(&E.exec, g, 0));
            }
            CK(cudaGraphLaunch(E.exec, cudaStreamPerThread));
        }
        if (want_logits) {
            CK(cudaMemcpy(logits.data(), E.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            if (debug_step_logits && pos == debug_logit_pos) {
                std::fwrite(logits.data(), 4, VOCAB, debug_step_logits);
                std::fflush(debug_step_logits);
            }
        }
    };
    auto step_greedy_launch = [&](int tok, int pos, int skip_tok = -1) {
        step(tok, pos, false, skip_tok);
        CK(cudaMemcpyAsync(E.h_argmax, E.d_argmax, 4, cudaMemcpyDeviceToHost));
    };
    auto step_greedy_wait = [&]() {
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        return *E.h_argmax;
    };
    auto step_greedy = [&](int tok, int pos, int skip_tok = -1) {
        step_greedy_launch(tok, pos, skip_tok);
        return step_greedy_wait();
    };
    const char* oracle_dump_dir = std::getenv("INK2_ORACLE_DUMP_DIR");
    FILE* oracle_dump_fp = nullptr;
    int oracle_req_id = 0;
    if (oracle_dump_dir && oracle_dump_dir[0]) {
        std::filesystem::create_directories(oracle_dump_dir);
        E.oracle_d = (Engine::OracleStep*) dalloc(sizeof(Engine::OracleStep));
        CK(cudaMemset(E.oracle_d, 0, sizeof(Engine::OracleStep)));
        CK(cudaHostAlloc((void**) &E.oracle_h, sizeof(Engine::OracleStep), cudaHostAllocDefault));
        const auto dump_path = std::filesystem::path(oracle_dump_dir) / "oracle_traj.bin";
#ifdef _WIN32
        oracle_dump_fp = _wfopen(dump_path.c_str(), L"wb");
#else
        oracle_dump_fp = std::fopen(dump_path.c_str(), "wb");
#endif
        if (!oracle_dump_fp) { std::fprintf(stderr, "cannot open oracle trajectory dump\n"); std::exit(1); }
    }
    if (g_spec_batch && spec_audit && !E.oracle_d) {
        E.oracle_d = (Engine::OracleStep*) dalloc(sizeof(Engine::OracleStep));
    }
    // warm-up at position 0 (builds the decode graph outside any timing; position 0 is rewritten by the first prompt)
    step(0, 0, false);
    CK(cudaDeviceSynchronize());
    std::fprintf(stderr, "load %.1f s, %.2f GiB in VRAM (ctx %d)\n", (now_ms() - t_load) / 1000, g_vram / 1073741824.0, E.ctx);

    // Speculative continuation (--spec): `first` was sampled for position p (not fed yet; already emitted by the
    // caller). The target checks a fixed window or the selected prefix until emit() returns false, max_new tokens in all,
    // or stop. Its per-row distributions decide (greedy: the draft is the row's argmax; sampling: accept the draft d with
    // probability P(d), else draw from P without d, which leaves the output distribution exactly the target's).
    // Near the context end: the one-token path.  Returns the number of tokens emitted (first included).
    // Adaptive: after plain probes, compare the EMA time per emitted token and keep the rest of the response plain
    // once a verify round shows that drafting is slower. The drafter's context follows plain tokens through the
    // decode graph's feature ring.
    constexpr int PLAIN_PROBE = 4, SPEC_MIN = 1;
    constexpr double SPEC_MIN_GAIN = 0.05;
    const int spec_window = g_spec_draft_n_max > 0 ? g_spec_draft_n_max : DBLK - 1;
    const bool spec_force = std::getenv("INK2_SPEC_FORCE") != nullptr;   // tests: never fall back
    auto spec_continue = [&](int first, int p, int max_new, Sampler& s, const std::vector<int>& prompt,
                             const std::function<bool(int)>& emit,
                             const std::atomic<bool>* stop) {
        int n = 1, anchor = first, spec_iters = 0;
        double ms_plain = 0.0, ms_spec = 0.0;   // EMA, ms per emitted token (0: not measured yet)
        bool go = true, spec_disabled = false;
        std::vector<int> ngram_history;
        size_t ngram_next_start = 0;
        if (g_spec_ngram_mod) {
            g_ngram_mod->reset();
            ngram_history = prompt;
            ngram_history.push_back(first);
            g_ngram_mod->add_ready(ngram_history, ngram_next_start);
        }
        if (!spec_force && D.spec_committed > 0 && D.plain_samples > 0) {
            const double historical_spec = D.spec_ms / D.spec_committed;
            const double historical_plain = D.plain_ms / D.plain_samples;
            if (historical_spec >= (1.0 - SPEC_MIN_GAIN) * historical_plain) {
                spec_disabled = true;
                ++D.gated;
                std::fprintf(stderr, "spec gate: %.2f ms/token vs %.2f plain; need at least %.0f%% gain\n",
                             historical_spec, historical_plain, SPEC_MIN_GAIN * 100.0);
            }
        }
        int plain_left = spec_disabled || spec_force ? 0 : PLAIN_PROBE;
        while (go && n < max_new && !(stop && stop->load())) {
            if (plain_left > 0 || spec_disabled || p + (g_spec_ngram_mod ? 1 : DBLK) > E.ctx) {   // one token: decode graph, drafter context from its features
                const double t0 = now_ms();
                step(anchor, p, true);
                CK(cudaDeviceSynchronize());
                const double step_ms = now_ms() - t0;
                if (!g_spec_ngram_mod && !spec_disabled) draft_context(g_fring + (size_t) (p % FRING) * 4 * H, p, 1);
                ++p;
                anchor = sample(logits, s);
                if (g_spec_ngram_mod) {
                    ngram_history.push_back(anchor);
                    g_ngram_mod->add_ready(ngram_history, ngram_next_start);
                }
                ++n;
                go = emit(anchor);
                CK(cudaDeviceSynchronize());
                ms_plain = ms_plain > 0.0 ? 0.9 * ms_plain + 0.1 * step_ms : step_ms;
                D.plain_ms += step_ms;
                ++D.plain_samples;
                if (!g_spec_ngram_mod && plain_left > 0 && --plain_left == 0)
                    draft_frnn(g_fring + (size_t) ((p - 1) % FRING) * 4 * H);
                else if (g_spec_ngram_mod && plain_left > 0) --plain_left;
                ++D.plain;
                continue;
            }
            if (g_spec_ngram_mod) {
                const double t0 = now_ms();
                const double td = now_ms();
                const int remain = std::max(0, max_new - n);
                auto candidates = g_ngram_mod->draft(ngram_history, std::min(g_ngram_max, remain), g_ngram_min);
                const double draft_ms = now_ms() - td;
                D.draft_ms += draft_ms;
                const int context_room = std::max(0, E.ctx - p - 1);
                if ((int) candidates.size() > context_room) candidates.resize(context_room);
                if (candidates.empty()) {
                    const double t0 = now_ms();
                    step(anchor, p, true);
                    CK(cudaDeviceSynchronize());
                    const double step_ms = now_ms() - t0;
                    ++p;
                    anchor = sample(logits, s);
                    ngram_history.push_back(anchor);
                    g_ngram_mod->add_ready(ngram_history, ngram_next_start);
                    ++n;
                    go = emit(anchor);
                    CK(cudaDeviceSynchronize());
                    ms_plain = ms_plain > 0.0 ? 0.9 * ms_plain + 0.1 * step_ms : step_ms;
                    D.plain_ms += step_ms;
                    ++D.plain_samples;
                    ++D.plain;
                    continue;
                }

                const int offered = (int) candidates.size();
                const int T = offered + 1;
                std::vector<int> draft(T);
                draft[0] = anchor;
                std::copy(candidates.begin(), candidates.end(), draft.begin() + 1);
                kv_fit(p + T);
                PF.rows_argmax = true;
                const bool copy_rows = s.temp > 0.0f || s.has_penalties();
                PF.rows_copy = copy_rows;
                forward_prefill(draft.data(), T, p, nullptr);
                int target[DBLK] = {};
                CK(cudaMemcpy(target, PF.am, (size_t) T * sizeof(int), cudaMemcpyDeviceToHost));
                Sampler verified = s;
                int accepted = 0;
                int next = -1;
                for (int row = 0; row < T; ++row) {
                    const float * row_logits = copy_rows ? PF.rows_host + (size_t) row * VOCAB : nullptr;
                    if (row == offered) {
                        if (row_logits) {
                            next = sample(row_logits, verified);
                        } else {
                            next = target[row];
                            verified.accept(next);
                        }
                        break;
                    }
                    if (verified.temp <= 0.0f) {
                        int expected = target[row];
                        Sampler row_state = verified;
                        if (verified.has_penalties()) {
                            expected = sample(row_logits, row_state);
                        }
                        if (draft[row + 1] != expected) {
                            next = expected;
                            if (!verified.has_penalties()) verified.accept(next);
                            else verified = std::move(row_state);
                            break;
                        }
                        if (!verified.has_penalties()) verified.accept(draft[row + 1]);
                        else verified = std::move(row_state);
                        ++accepted;
                    } else {
                        std::vector<float> adjusted = adjust_logits(row_logits, verified);
                        const float * distribution_logits = adjusted.empty() ? row_logits : adjusted.data();
                        const Dist distribution = make_dist(distribution_logits, verified);
                        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(verified.rng);
                        if (u < prob(distribution, draft[row + 1])) {
                            verified.accept(draft[row + 1]);
                            ++accepted;
                        } else {
                            next = draw(distribution, verified.rng, draft[row + 1]);
                            verified.accept(next);
                            break;
                        }
                    }
                }
                PF.rows_argmax = PF.rows_copy = false;
                if (next < 0) {
                    throw std::runtime_error("native ngram verifier did not produce a target token");
                }
                s = std::move(verified);
                const int n0 = n;
                for (int j = 1; j <= accepted && go; ++j) {
                    ++n;
                    go = emit(draft[j]) && n < max_new;
                    ngram_history.push_back(draft[j]);
                    g_ngram_mod->add_ready(ngram_history, ngram_next_start);
                }
                if (go) {
                    ++n;
                    go = emit(next);
                    ngram_history.push_back(next);
                    g_ngram_mod->add_ready(ngram_history, ngram_next_start);
                }
                p += accepted + 1;
                g_slide_last_pos = p - 1;
                anchor = next;
                ++D.verifies;
                D.accepted += accepted;
                D.offered += offered;
                ++D.hk[accepted];
                CK(cudaDeviceSynchronize());
                const double dt = now_ms() - t0;
                const int committed = std::max(1, n - n0);
                D.spec_ms += dt;
                D.verify_ms += std::max(0.0, dt - draft_ms);
                D.spec_committed += committed;
                const double per_token = dt / committed;
                ms_spec = ms_spec > 0.0 ? 0.8 * ms_spec + 0.2 * per_token : per_token;
                if (++spec_iters >= SPEC_MIN && ms_plain > 0.0 && ms_spec >= (1.0 - SPEC_MIN_GAIN) * ms_plain && !spec_force) {
                    spec_disabled = true;
                    ++D.switches;
                    std::fprintf(stderr, "ngram-mod switch: %.2f ms/token vs %.2f plain; continuing without drafts\n", ms_spec, ms_plain);
                }
                continue;
            }
            const double t0 = now_ms();
            const double td = now_ms();
            kv_fit(p + DBLK);
            draft_run(anchor, p);
            int d[DBLK], g[DBLK];
            CK(cudaMemcpy(d, D.drafts, DBLK * 4, cudaMemcpyDeviceToHost));
            const double draft_ms = now_ms() - td;
            double tv = now_ms();
            PF.rows_argmax = true;
            const float* rows = s.temp > 0.0f ? PF.rows_host : nullptr;
            PF.rows_copy = rows != nullptr;
            int k = 0, next = -1;
            double verify_ms = 0.0;
            if (g_spec_draft_n_max > 0) {
                const int T = spec_window + 1;
                const bool dump_rows = debug_verify_logits && debug_logit_pos >= p && debug_logit_pos < p + T;
                PF.rows_copy = rows != nullptr || dump_rows;
                forward_prefill(d, T, p, nullptr);
                if (dump_rows) {
                    const int r = debug_logit_pos - p;
                    std::fwrite(PF.rows_host + (size_t) r * VOCAB, 4, VOCAB, debug_verify_logits);
                    std::fflush(debug_verify_logits);
                }
                CK(cudaMemcpy(g, PF.am, (size_t) T * 4, cudaMemcpyDeviceToHost));
                int used = 0;
                for (int r = 0; r < T; ++r) {
                    ++used;
                    if (r == spec_window) {
                        next = rows ? sample(rows + (size_t) r * VOCAB, s) : g[r];
                        k = r;
                        break;
                    }
                    if (!rows) {
                        if (d[r + 1] != g[r]) { next = g[r]; k = r; break; }
                    } else {
                        const Dist dist = make_dist(rows + (size_t) r * VOCAB, s);
                        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(s.rng);
                        if (u >= prob(dist, d[r + 1])) { next = draw(dist, s.rng, d[r + 1]); k = r; break; }
                    }
                    k = r + 1;
                }
                CK(cudaMemcpyAsync(D.vfeat, PF.feat, (size_t) used * 4 * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice,
                                   cudaStreamPerThread));
                verify_ms += now_ms() - tv;
                CK(cudaStreamSynchronize(cudaStreamPerThread));
            } else {
                for (int off = 0; off < DBLK && next < 0; off += 2) {
                    const int t = std::min(2, DBLK - off);
                    const bool dump_rows = debug_verify_logits && debug_logit_pos >= p + off && debug_logit_pos < p + off + t;
                    PF.rows_copy = rows != nullptr || dump_rows;
                    forward_prefill(d + off, t, p + off, nullptr);
                    if (dump_rows) {
                        const int r = debug_logit_pos - p - off;
                        std::fwrite(PF.rows_host + (size_t) r * VOCAB, 4, VOCAB, debug_verify_logits);
                        std::fflush(debug_verify_logits);
                    }
                    CK(cudaMemcpy(g + off, PF.am, (size_t) t * 4, cudaMemcpyDeviceToHost));
                    const float* chunk_rows = rows;
                    int used = 0;
                    for (int r = 0; r < t; ++r) {
                        const int idx = off + r;
                        ++used;
                        if (idx == DBLK - 1) {
                            next = chunk_rows ? sample(chunk_rows + (size_t) r * VOCAB, s) : g[idx];
                            k = idx;
                            break;
                        }
                        if (!chunk_rows) {
                            if (d[idx + 1] != g[idx]) { next = g[idx]; k = idx; break; }
                        } else {
                            const Dist dist = make_dist(chunk_rows + (size_t) r * VOCAB, s);
                            const double u = std::uniform_real_distribution<double>(0.0, 1.0)(s.rng);
                            if (u >= prob(dist, d[idx + 1])) { next = draw(dist, s.rng, d[idx + 1]); k = idx; break; }
                        }
                        k = idx + 1;
                    }
                    CK(cudaMemcpyAsync(D.vfeat + (size_t) off * 4 * H, PF.feat, (size_t) used * 4 * H * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, cudaStreamPerThread));
                    verify_ms += now_ms() - tv;
                    CK(cudaStreamSynchronize(cudaStreamPerThread));
                    tv = now_ms();
                }
            }
            PF.rows_argmax = PF.rows_copy = false;
            const int n0 = n;
            for (int j = 1; j <= k && go; ++j) { ++n; go = emit(d[j]) && n < max_new; }
            if (go) { ++n; go = emit(next); }
            draft_context(D.vfeat, p, k + 1);
            draft_frnn(D.vfeat + (size_t) k * 4 * H);
            p += k + 1;
            g_slide_last_pos = p - 1;
            anchor = next;
            ++D.verifies;
            D.accepted += k;
            D.offered += spec_window;
            ++D.hk[k];
            CK(cudaDeviceSynchronize());
            const double dt = now_ms() - t0;
            const int committed = std::max(1, n - n0);
            D.spec_ms += dt;
            D.spec_committed += committed;
            D.draft_ms += draft_ms;
            D.verify_ms += verify_ms;
            const double per_token = dt / committed;
            ms_spec = ms_spec > 0.0 ? 0.8 * ms_spec + 0.2 * per_token : per_token;
            if (++spec_iters >= SPEC_MIN && ms_plain > 0.0 && ms_spec >= (1.0 - SPEC_MIN_GAIN) * ms_plain && !spec_force) {
                spec_disabled = true;
                ++D.switches;
                std::fprintf(stderr, "spec switch: %.2f ms/token vs %.2f plain; continuing without drafts\n", ms_spec,
                             ms_plain);
            }
        }
        return n;
    };

    if (serve) {
        // Embedded engine protocol: READY <ctx> stop; GEN <max_new>[ k=v ...] <ids>;
        // T <id> per token; DONE <gen> <prompt> <prompt_ms> <decode_ms> <finish>; PP <read> <total> <ms> <tok/s>;
        // STOP (read by its own thread; cleared when the next GEN starts); EOF / QUIT ends.
        std::atomic<bool> stop{false};
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::string> q;
        bool eof = false;
        std::thread reader([&] {
            std::string line;
            while (ink2_read_line(line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (line == "STOP") { stop.store(true); continue; }
                { std::lock_guard<std::mutex> lk(mu); q.push_back(line); }
                cv.notify_one();
            }
            { std::lock_guard<std::mutex> lk(mu); eof = true; }
            cv.notify_one();
        });
        reader.detach();
        ink2_emit("INFO images=%d", vis_available() ? 1 : 0);   // GEN takes image=<path> keys
        size_t kv_allocated_bytes = 0;
        for (const Slot & slot : E.S) {
            if (slot.K && slot.V) {
                kv_allocated_bytes += (size_t) slot.cap * (kv_cell_bytes(0) + kv_cell_bytes(1) + kv_cell_bytes(2) + kv_cell_bytes(3));
            }
        }
        ink2_emit("READY %d stop nv_slots=%d mx_slots=%d core_slots=%d total_experts=%d kv_allocated_bytes=%zu",
                  E.ctx, E.nslot_nv, E.nslot_mx, std::min(E.nslot_nv, LOOP_NV_SLOTS), NL * NE, kv_allocated_bytes);
        std::vector<int> hist;   // tokens whose KV / conv state is in the slots; last_logits follow hist.back()
        vec last_logits;
        Sampler smp;
        bool audited = false;
        std::vector<int> teacher;
        const char* teacher_out = server_audit ? std::getenv("INK2_SERVER_TEACHER_LOGITS") : nullptr;
        if (const char* teacher_path = server_audit ? std::getenv("INK2_SERVER_TEACHER_IDS") : nullptr) {
            std::ifstream file(teacher_path);
            std::string ids_text;
            if (file) std::getline(file, ids_text);
            teacher = parse_ids(ids_text.c_str());
            if (teacher.empty() || teacher.size() >= (size_t) E.ctx ||
                std::any_of(teacher.begin(), teacher.end(), [](int t) { return t < 0 || t >= VOCAB; })) {
                std::fprintf(stderr, "attention audit: invalid teacher IDs\n");
                return 2;
            }
        }
        for (;;) {
            std::string line;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return eof || !q.empty(); });
                if (q.empty()) break;
                line = q.front();
                q.pop_front();
            }
            if (line == "QUIT") break;
            if (line.rfind("GEN ", 0) != 0) { ink2_emit("ERR unsupported command"); continue; }
            stop.store(false);
            std::vector<std::string> f;
            for (size_t p = 0; p < line.size();) {
                const size_t s2 = line.find(' ', p);
                f.push_back(line.substr(p, s2 == std::string::npos ? std::string::npos : s2 - p));
                if (s2 == std::string::npos) break;
                p = s2 + 1;
            }
            if (f.size() < 3) { ink2_emit("ERR malformed GEN"); continue; }
            int max_new = std::atoi(f[1].c_str());
            std::vector<int> pr = parse_ids(f.back().c_str());
            Sampler s;
            bool cache_prompt = true;
            s.rng = std::move(smp.rng);
            std::vector<std::string> imgs;   // image=<path> keys, one per placeholder (ink2_vision.cuh)
            for (size_t k = 2; k + 1 < f.size(); ++k) {   // unknown keys are ignored
                const size_t eq = f[k].find('=');
                if (eq == std::string::npos) continue;
                const std::string key = f[k].substr(0, eq), val = f[k].substr(eq + 1);
                if (key == "temperature") s.temp = std::strtof(val.c_str(), nullptr);
                else if (key == "top_p") s.top_p = std::strtof(val.c_str(), nullptr);
                else if (key == "top_k") s.top_k = std::atoi(val.c_str());
                else if (key == "min_p") s.min_p = std::strtof(val.c_str(), nullptr);
                else if (key == "ignore_eos") s.ignore_eos = std::atoi(val.c_str()) != 0;
                else if (key == "cache_prompt") cache_prompt = std::atoi(val.c_str()) != 0;
                else if (key == "seed") s.rng.seed(std::strtoull(val.c_str(), nullptr, 10));
                else if (key == "repeat_last_n") s.repeat_last_n = std::max(0, std::atoi(val.c_str()));
                else if (key == "repeat_penalty") s.repeat_penalty = std::strtof(val.c_str(), nullptr);
                else if (key == "frequency_penalty") s.frequency_penalty = std::strtof(val.c_str(), nullptr);
                else if (key == "presence_penalty") s.presence_penalty = std::strtof(val.c_str(), nullptr);
                else if (key == "image") imgs.push_back(ink2img::pct_decode(val));
            }
            if (!std::isfinite(s.repeat_penalty) || s.repeat_penalty <= 0.0f ||
                !std::isfinite(s.frequency_penalty) || !std::isfinite(s.presence_penalty)) {
                ink2_emit("ERR repetition penalty parameters must be finite and repeat_penalty must be greater than zero");
                smp.rng = std::move(s.rng);
                continue;
            }
            if (spec && !g_spec_ngram_mod && s.has_penalties()) {
                ink2_emit("ERR native DSpark requires repetition penalties to be disabled for exact target verification");
                smp.rng = std::move(s.rng);
                continue;
            }
            for (const int token : pr) s.accept(token);
            if (pr.empty()) { ink2_emit("ERR empty prompt"); smp.rng = std::move(s.rng); continue; }
            if (const std::string ve = vis_prepare(pr, imgs); !ve.empty()) {   // placeholders -> image tokens
                ink2_emit("ERR image: %s", ve.c_str());
                smp.rng = std::move(s.rng);
                continue;
            }
            if ((int) pr.size() >= E.ctx) {
                ink2_emit("ERR prompt of %zu tokens exceeds the context %d", pr.size(), E.ctx);
                smp.rng = std::move(s.rng);
                continue;
            }
            max_new = std::max(0, std::min(max_new, E.ctx - (int) pr.size()));
            if (server_audit && (audited || !imgs.empty() || max_new <= 0 ||
                (!teacher.empty() && teacher.size() != (size_t) max_new))) {
                ink2_emit("ERR attention audit needs one text request and a matching positive generation count");
                continue;
            }
            if (!cache_prompt) {
                hist.clear();
                last_logits.clear();
                if (g_sess.on) sess_discard_live();
                for (int si = 0; si < NCALLS; ++si) {
                    Slot& S = E.S[si];
                    CK(cudaMemsetAsync(S.khist, 0, (size_t) HR * KVD * sizeof(float), cudaStreamPerThread));
                    CK(cudaMemsetAsync(S.vhist, 0, (size_t) HR * KVD * sizeof(float), cudaStreamPerThread));
                    CK(cudaMemsetAsync(S.ahist, 0, (size_t) HR * H * sizeof(float), cudaStreamPerThread));
                    CK(cudaMemsetAsync(S.mhist, 0, (size_t) HR * H * sizeof(float), cudaStreamPerThread));
                }
                CK(cudaDeviceSynchronize());
            }
            const bool reuse = cache_prompt && !hist.empty() && pr.size() >= hist.size() && std::equal(hist.begin(), hist.end(), pr.begin());
            size_t start = reuse ? hist.size() : 0;
            if (g_sess.on && cache_prompt) start = sess_begin(pr, hist, last_logits, start);   // conversation cache (ink2_session.cuh)
            kv_trim((int) pr.size() + 1);
            if (spec && !g_spec_ngram_mod && !g_spec_sequential && start == pr.size()) start = pr.size() - 1;   // re-fed: the drafter needs its features
            if (E.decode_misses) CK(cudaMemset(E.decode_misses, 0, NL * sizeof(unsigned long long)));
            if (PF.verify_cpu_unique) {
                CK(cudaMemsetAsync(PF.verify_cpu_unique, 0, NL * sizeof(unsigned), cudaStreamPerThread));
                CK(cudaMemsetAsync(PF.verify_cpu_rows, 0, NL * sizeof(unsigned), cudaStreamPerThread));
                CK(cudaStreamSynchronize(cudaStreamPerThread));
            }
            const double t0 = now_ms();
            const long acc0 = D.accepted, ver0 = D.verifies, off0 = D.offered;
            const long plain_tokens0 = D.plain_samples, spec_tokens0 = D.spec_committed;
            const double plain_ms0 = D.plain_ms, spec_ms0 = D.spec_ms;
            if (const std::string ve = vis_encode(start); !ve.empty()) {
                ink2_emit("ERR image: %s", ve.c_str());
                smp.rng = std::move(s.rng);
                continue;
            }
            const bool restore = server_audit && !load_prompt_state.empty();
            if (restore) {
                if (!prompt_state_io(load_prompt_state, pr, logits, false)) {
                    ink2_emit("ERR unable to restore this prompt state");
                    continue;
                }
                start = pr.size();
                pools_fill(false);
                gpu_fetch_enable();
                refill_lazy_pool();
                full_split_fit(g_slide_last_pos);
                capture_decode_graph();
            } else if (start == pr.size()) {
                logits = last_logits;
            } else {
                slide_expand((int) start - 1, (int) (pr.size() - start));
                for (size_t p0 = start, Tz = 0; p0 < pr.size(); p0 += Tz) {
                    const int T = sess_chunk((int) p0, pf_fit((int) std::min((size_t) PF.TP, pr.size() - p0), (int) p0));
                    if (g_pf_full) { context_full(hist, p0, pr.size()); break; }   // ink2_grow_guard.cuh
                    Tz = (size_t) T;
                    if (T < g_pf_mapped_T) pf_unmap(false);
                    pf_map(T);
                    forward_prefill(&pr[p0], T, (int) p0, nullptr);
                    if (spec && !g_spec_ngram_mod) {
                        draft_context(PF.feat, (int) p0, T);
                        if (g_spec_sequential || p0 + T == pr.size()) draft_frnn(PF.feat + (size_t) (T - 1) * 4 * H);
                    }
                    if (cache_prompt) sess_after_chunk((int) (p0 + T));
                    const double ms = now_ms() - t0;
                    ink2_emit("PP %zu %zu %.0f %.1f", p0 + T, pr.size(), ms, 1000.0 * (p0 + T - start) / std::max(ms, 1.0));
                }
                if (g_ctx_full) {
                    g_ctx_full = false;
                    g_vis.pending = false;
                    smp.rng = std::move(s.rng);
                    continue;
                }
                CK(cudaMemcpy(logits.data(), E.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            }
            const double t_pf_end = now_ms();
            if (start < pr.size()) {
                pf_unmap();
                if (spec && !g_spec_sequential && max_new > 0) slide_expand((int) pr.size() - 1);
                if (spec && !g_spec_sequential && max_new > 0 && g_spec_draft_n_max > 0 && g_pf_elastic) pf_map(g_spec_draft_n_max + 1);
            }
            if (server_audit && !save_prompt_state.empty() && !prompt_state_io(save_prompt_state, pr, logits, true)) {
                ink2_emit("ERR unable to save the prompt state");
                continue;
            }
            if (cache_prompt) sess_prompt_end(pr, logits);
            audited = true;
            DecodeTrace profile;
            if (server_audit && !profile.begin(std::getenv("INK2_DECODE_CUPTI_LIBRARY"))) {
                ink2_emit("ERR unable to start CUPTI");
                continue;
            }
            std::unique_ptr<FILE, decltype(&std::fclose)> audit_logits(nullptr, std::fclose);
            if (teacher_out) {
#ifdef _WIN32
                audit_logits.reset(std::fopen(teacher_out, "wbx"));
#else
                const int fd = open(teacher_out, O_WRONLY | O_CREAT | O_EXCL, 0600);
                if (fd >= 0) {
                    if (FILE* fp = fdopen(fd, "wb")) audit_logits.reset(fp);
                    else close(fd);
                }
#endif
                if (!audit_logits) {
                    if (profile.stop) profile.stop();
                    ink2_emit("ERR cannot create attention audit logits file");
                    continue;
                }
            }
            unsigned long long bytes_before = 0;
            if (E.audit_demand) CK(cudaMemset(E.audit_demand, 0, NL * sizeof(unsigned long long)));
            if (server_audit && E.fbytes) CK(cudaMemcpy(&bytes_before, E.fbytes, 8, cudaMemcpyDeviceToHost));
            const double t1 = now_ms();
            const double pure_prompt_ms = (start == pr.size()) ? 0.0 : (t_pf_end - t0);
            const double transition_ms = restore ? t1 - t0 : (start == pr.size()) ? 0.0 : (t1 - t_pf_end);
            double ttft_ms = t1 - t0;
            bool got_first_tok = false;
            auto emit_tok = [&](int tok) {
                if (!got_first_tok) {
                    ttft_ms = now_ms() - t0;
                    got_first_tok = true;
                }
                ink2_emit("T %d", tok);
            };
            const double draft_ms0 = D.draft_ms, verify_ms0 = D.verify_ms;
            const size_t verify_staging0 = PF.fbytes;
            std::vector<int> gen;
            const char* finish = "length";
            int pos = (int) pr.size();
            const bool legacy_verify = spec && !g_spec_sequential;
            if (legacy_verify && max_new > 0 && !stop.load()) {
                const int first = sample(logits, s);
                gen.push_back(first);
                emit_tok(first);
                if (first == EOS_ID) finish = "stop";
                else spec_continue(first, pos, max_new, s, pr, [&](int t) {
                    gen.push_back(t);
                    emit_tok(t);
                    if (t == EOS_ID) { finish = "stop"; return false; }
                    return true;
                }, &stop);
                if (stop.load() && std::strcmp(finish, "stop") != 0) finish = "cancel";
            }
            const bool fast_greedy = !legacy_verify && s.temp <= 0.0f && !s.has_penalties() &&
                !debug_step_logits && !audit_logits && E.d_argmax;
            const int skip_tok = s.ignore_eos ? EOS_ID : -1;
            auto oracle_record = [&](int tok_in, int tok_pos, int tok_out) {
                if (!oracle_dump_fp || !E.oracle_d) return;
                CK(cudaMemcpy(E.oracle_h, E.oracle_d, sizeof(Engine::OracleStep), cudaMemcpyDeviceToHost));
                E.oracle_h->tok_in = tok_in;
                E.oracle_h->pos = tok_pos;
                E.oracle_h->next_tok = tok_out;
                E.oracle_h->req_id = oracle_req_id;
                std::fwrite(E.oracle_h, sizeof(Engine::OracleStep), 1, oracle_dump_fp);
            };
            const bool oracle_active_req = E.oracle_ready && E.oracle_rt && !legacy_verify;
            if (oracle_active_req) oracle_req_begin();
            int next_tok = (!legacy_verify && max_new > 0 && !stop.load()) ? sample(logits, s) : 0;
            int proposals[DBLK] = {};
            int proposal = 0, width = 0;
            int offered_at[DBLK] = {}, checked_at[DBLK] = {}, accepted_at[DBLK] = {};
            // Sampling uses the sequential distribution and consumes exactly one draw per emitted token.
            const bool batch_request = g_spec_batch && s.temp <= 0.0f;
            const float* last_batch_logits = nullptr;
            int near_ties = 0;
            int batch_rounds = 0, graph_rounds = 0, bonus = 0, corrections = 0, wasted_rows = 0, single_steps = 0;
            int accepted_prefix[DBLK] = {}, rejected_at[DBLK] = {};
            double commit_ms = 0.0, audit_sq = 0.0, audit_max = 0.0, audit_min_gap = INFINITY;
            int audit_rows = 0, audit_different = 0, audit_bit_diffs = 0;
            int audit_position[DBLK] = {}, audit_position_diff[DBLK] = {};
            double audit_position_sq[DBLK] = {}, audit_position_max[DBLK] = {};
            int audit_route_diffs[NCALLS] = {};
            unsigned long long verify_bytes0 = 0;
            bool oracle_pre_armed = false;
            const bool orc_batch = oracle_active_req && E.gpu_fetch_active && E.oracle_batch_io_d != nullptr;
            if (batch_request) {
                if (spec_diag) CK(cudaMemcpy(&verify_bytes0, E.fbytes, sizeof(verify_bytes0), cudaMemcpyDeviceToHost));
                CK(cudaMemsetAsync(V.counts, 0, (size_t) NCALLS * VERIFY_VISIT_COUNTS * sizeof(unsigned long long)));
                bool go = max_new > 0 && !stop.load();
                auto emit = [&](int tok) {
                    gen.push_back(tok);
                    emit_tok(tok);
                    if (!s.ignore_eos && tok == EOS_ID) {
                        finish = "stop";
                        go = false;
                    }
                };
                if (go) emit(next_tok);
                while (go && gen.size() < (size_t) max_new && !stop.load()) {
                    const int remaining = max_new - (int) gen.size();
                    const int offered = std::min(g_spec_draft_n_max, remaining);
                    const int T = std::min(offered + 1, remaining);
                    const int need = pos + T;
                    bool batch = T >= 2 && pos + DBLK <= E.ctx && verify_available(need);
                    if (batch) {
                        kv_fit(need);
                        batch = verify_available(need);
                    }
                    if (!batch) {
                        if (!kv_room(pos + 1)) break;
                        const double tv = now_ms();
                        const int anchor = gen.back();
                        int token;
                        if (fast_greedy) {
                            token = step_greedy(anchor, pos, skip_tok);
                        } else {
                            step(anchor, pos, true, skip_tok);
                            token = sample(logits, s);
                        }
                        D.verify_ms += now_ms() - tv;
                        ++single_steps;
                        if (orc_batch) {
                            CK(cudaMemcpy(E.oracle_batch_io_h->outer_ids[0], E.oracle_rec_ids_d, 12 * TOPK, cudaMemcpyDeviceToHost));
                            E.oracle_rt->commit_batch_routes(pos, 1);
                        }
                        draft_context(g_fring, pos++, 1);
                        draft_frnn(g_fring);
                        if (orc_batch && E.oracle_rt->pre_enabled() && !spec_audit && go) {
                            const bool need_emb = E.oracle_rt->pre_needs_emb();
                            if (need_emb) upload_embed(token);
                            k_oracle_tap_pre_batch<<<dim3(1, 1), 256>>>(
                                E.mn, need_emb ? E.emb_in : nullptr, E.embed_norm, E.slot_of,
                                pos, 1, need_emb ? 1 : 0, E.oracle_pre_seq_d, E.oracle_batch_io_d);
                            oracle_pre_armed = true;
                        }
                        last_batch_logits = nullptr;
                        emit(token);
                        continue;
                    }

                    const double td = now_ms();
                    if (oracle_pre_armed) {
                        E.oracle_rt->wait_pre_ready(300);
                        oracle_launch_plan(0, true, false);
                        oracle_pre_armed = false;
                    }
                    draft_run(gen.back(), pos, skip_tok);
                    CK(cudaMemcpy(proposals, D.drafts, DBLK * sizeof(int), cudaMemcpyDeviceToHost));
                    D.draft_ms += now_ms() - td;
                    const double tv = now_ms();
                    full_split_fit(need - 1);
                    int best[DBLK];
                    float margin[DBLK];
                    graph_rounds += verify_run(proposals, T, pos, skip_tok, spec_audit, best, margin);
                    D.verify_ms += now_ms() - tv;

                    if (spec_audit) {
                        if (check_transaction && batch_rounds == 0) {
                            const vec original(V.host_logits, V.host_logits + (size_t) T * VOCAB);
                            int changed[DBLK], ignored_best[DBLK];
                            float ignored_margin[DBLK];
                            int failures = 0;
                            for (int retained = 1; retained < T; ++retained) {
                                std::copy_n(proposals, T, changed);
                                for (int r = retained; r < T; ++r) changed[r] = (changed[r] + 1) % VOCAB;
                                verify_run(changed, T, pos, skip_tok, true, ignored_best, ignored_margin);
                                failures += std::memcmp(original.data(), V.host_logits,
                                                        (size_t) retained * VOCAB * sizeof(float)) != 0;
                            }
                            verify_run(proposals, T, pos, skip_tok, true, best, margin);
                            const bool rewind = std::memcmp(original.data(), V.host_logits,
                                                            (size_t) T * VOCAB * sizeof(float)) == 0;
                            std::fprintf(stderr, "INK2_VERIFY_TRANSACTION pos=%d tested_prefixes=%d failures=%d rewind_exact=%d\n",
                                         pos, T - 1, failures, rewind);
                        }
                        const int nr = T * TOPK;
                        std::vector<int> routes((size_t) NCALLS * nr);
                        CK(cudaMemcpy(routes.data(), V.ids, routes.size() * sizeof(int), cudaMemcpyDeviceToHost));
                        for (int r = 0; r < T; ++r) {
                            step(proposals[r], pos + r, true, skip_tok);
                            uint8_t reference[NCALLS][TOPK];
                            CK(cudaMemcpy(reference, E.oracle_d->ids, sizeof(reference), cudaMemcpyDeviceToHost));
                            for (int v = 0; v < NCALLS; ++v) {
                                const int* row = routes.data() + v * nr + r * TOPK;
                                audit_route_diffs[v] += !std::equal(row, row + TOPK, reference[v]);
                            }
                            const float* batched = V.host_logits + (size_t) r * VOCAB;
                            audit_bit_diffs += std::memcmp(batched, logits.data(), (size_t) VOCAB * sizeof(float)) != 0;
                            int first = -1, second = -1;
                            for (int i = 0; i < VOCAB; ++i) {
                                const double err = (double) batched[i] - logits[i];
                                audit_sq += err * err;
                                audit_position_sq[r] += err * err;
                                audit_max = std::max(audit_max, std::abs(err));
                                audit_position_max[r] = std::max(audit_position_max[r], std::abs(err));
                                if (i == skip_tok) continue;
                                if (first < 0 || logits[i] > logits[first]) {
                                    second = first;
                                    first = i;
                                } else if (second < 0 || logits[i] > logits[second]) {
                                    second = i;
                                }
                            }
                            if (first != best[r]) {
                                ++audit_different;
                                ++audit_position_diff[r];
                                audit_min_gap = std::min(audit_min_gap, (double) logits[first] - logits[second]);
                            }
                            ++audit_rows;
                            ++audit_position[r];
                            CK(cudaMemcpyAsync(V.feat + (size_t) r * 4 * H, g_fring, 4 * H * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice));
                        }
                    }

                    const double tc = now_ms(), before_retries = D.verify_ms;
                    int used = 0, accepted = 0;
                    bool retried = false;
                    for (int r = 0; r < offered; ++r) ++offered_at[r];
                    while (used < T && go && !stop.load()) {
                        const int r = used++;
                        int token = best[r];
                        const bool retry = !verify_exact() && margin[r] < 0.10f;
                        if (retry) {
                            if (g_place_freq && !spec_audit && r)
                                k_verify_commit_routes<<<NL, NE>>>(E.cnt, V.ids, T, r, g_decay);
                            const double retry_start = now_ms();
                            step(proposals[r], pos + r, true, skip_tok);
                            token = sample(logits, s);
                            CK(cudaMemcpyAsync(V.lg + (size_t) r * VOCAB, E.logits, (size_t) VOCAB * sizeof(float),
                                               cudaMemcpyDeviceToDevice));
                            CK(cudaMemcpyAsync(V.feat + (size_t) r * 4 * H, g_fring, 4 * H * sizeof(__nv_bfloat16),
                                               cudaMemcpyDeviceToDevice));
                            D.verify_ms += now_ms() - retry_start;
                            ++near_ties;
                            retried = true;
                        }
                        emit(token);
                        if (r == offered) {
                            ++bonus;
                            break;
                        }
                        ++checked_at[r];
                        if (token != proposals[r + 1]) {
                            ++corrections;
                            ++rejected_at[r];
                            break;
                        }
                        ++accepted_at[r];
                        ++accepted;
                        if (retry) break;
                    }
                    // Rows written ahead of the frontier cannot alias its live window or convolution inputs.
                    // Only committed features update the draft cache. Future rounds overwrite the rejected rows.
                    if (used) {
                        if (g_place_freq && !spec_audit && !retried)
                            k_verify_commit_routes<<<NL, NE>>>(E.cnt, V.ids, T, used, g_decay);
                        if (orc_batch) {
                            if (retried) {
                                CK(cudaMemcpy(E.oracle_batch_io_h->outer_ids[used - 1], E.oracle_rec_ids_d,
                                              12 * TOPK, cudaMemcpyDeviceToHost));
                            }
                            E.oracle_rt->commit_batch_routes(pos, used);
                            if (E.oracle_rt->pre_enabled() && !spec_audit) {
                                const float* pre_mn = retried ? E.mn : (V.mn + (size_t) (used - 1) * H);
                                const int next_anchor = gen.back();
                                const bool need_emb = E.oracle_rt->pre_needs_emb();
                                if (need_emb) upload_embed(next_anchor);
                                k_oracle_tap_pre_batch<<<dim3(1, 1), 256>>>(
                                    pre_mn, need_emb ? E.emb_in : nullptr, E.embed_norm, E.slot_of,
                                    pos + used, 1, need_emb ? 1 : 0, E.oracle_pre_seq_d, E.oracle_batch_io_d);
                                oracle_pre_armed = true;
                            }
                        }
                        draft_context(V.feat, pos, used);
                        draft_frnn(V.feat + (size_t) (used - 1) * 4 * H);
                        pos += used;
                        if (cache_prompt) {
                            CK(cudaMemcpyAsync(V.saved_logits, V.lg + (size_t) (used - 1) * VOCAB,
                                               (size_t) VOCAB * sizeof(float), cudaMemcpyDeviceToDevice));
                            last_batch_logits = V.saved_logits;
                        }
                    }
                    g_slide_last_pos = pos - 1;
                    commit_ms += now_ms() - tc - (D.verify_ms - before_retries);
                    wasted_rows += T - used;
                    ++accepted_prefix[accepted];
                    ++batch_rounds;
                    ++D.verifies;
                    D.accepted += accepted;
                    D.offered += offered;
                }
                if (stop.load() && std::strcmp(finish, "stop") != 0) finish = "cancel";
                if (cache_prompt && pos > (int) pr.size()) {
                    CK(cudaMemcpy(logits.data(), last_batch_logits ? last_batch_logits : E.logits,
                                  (size_t) VOCAB * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
            bool write_ok = true;
            for (int k = 0; k < (legacy_verify || batch_request ? 0 : max_new); ++k) {
                if (stop.load()) { finish = "cancel"; break; }
                if (audit_logits && std::fwrite(logits.data(), sizeof(float), logits.size(), audit_logits.get()) != logits.size()) {
                    write_ok = false;
                    break;
                }
                const int next = teacher.empty() ? next_tok : teacher[k];
                gen.push_back(next);
                if (!s.ignore_eos && next == EOS_ID) {
                    emit_tok(next);
                    finish = "stop";
                    break;
                }
                if (k + 1 < max_new || server_audit) {
                    if (!kv_room(pos + 1)) {
                        emit_tok(next);
                        std::fprintf(stderr, "kv-grow: the answer ends at %d tokens: the K/V cannot grow\n", pos);
                        break;
                    }
                    if (g_spec_sequential && proposal == width && pos + DBLK <= E.ctx) {
                        const double td = now_ms();
                        draft_run(next, pos, skip_tok);
                        width = std::min(g_spec_draft_n_max, max_new - k - 1);
                        proposal = 0;
                        CK(cudaMemcpy(proposals, D.drafts, (size_t) (width + 1) * sizeof(int), cudaMemcpyDeviceToHost));
                        D.draft_ms += now_ms() - td;
                        ++D.verifies;
                        D.offered += width;
                        for (int i = 0; i < width; ++i) ++offered_at[i];
                    }
                    const double tv = g_spec_sequential ? now_ms() : 0.0;
                    if (profile.mark) profile.mark("begin", pos);
                    if (fast_greedy) {
                        const int step_pos = pos++;
                        if (k > 0) {
                            step_greedy_launch(next, step_pos, skip_tok);
                            emit_tok(next);
                            next_tok = step_greedy_wait();
                        } else {
                            emit_tok(next);
                            next_tok = step_greedy(next, step_pos, skip_tok);
                        }
                        oracle_record(next, step_pos, next_tok);
                    } else {
                        const int step_pos = pos++;
                        emit_tok(next);
                        step(next, step_pos, true, skip_tok);
                        next_tok = sample(logits, s);
                        oracle_record(next, step_pos, next_tok);
                    }
                    if (profile.mark) profile.mark("end", pos - 1);
                    if (g_spec_sequential) {
                        D.verify_ms += now_ms() - tv;
                        // Use only the token drawn by the original target sampler. No proposal writes target state.
                        if (proposal < width) {
                            ++checked_at[proposal];
                            if (proposals[proposal + 1] == next_tok) {
                                ++D.accepted;
                                ++accepted_at[proposal++];
                            } else {
                                proposal = width;
                            }
                        }
                        draft_context(g_fring, pos - 1, 1);
                        draft_frnn(g_fring);
                    }
                } else {
                    emit_tok(next);
                }
            }
            if (oracle_active_req) oracle_req_end_and_log(gen.size());
            if (oracle_dump_fp) {
                std::fflush(oracle_dump_fp);
                ++oracle_req_id;
            }
            const size_t n_fed = g_spec_sequential || server_audit ? (size_t) pos - pr.size() : gen.empty() ? 0 : gen.size() - 1;
            if (!batch_request && fast_greedy && cache_prompt && n_fed > 0) {
                CK(cudaMemcpy(logits.data(), E.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
            }
            if (g_spec_sequential && spec_diag) {
                size_t free = 0, total = 0;
                CK(cudaMemGetInfo(&free, &total));
                const size_t dkv_bpc = dkv_row_bytes(D.qcfg.kv);
                const size_t global_bytes = 2 * (E.grow ? VRange::up((size_t) E.kv_cells * dkv_bpc) : E.ctx * dkv_bpc);
                std::fprintf(stderr, "INK2_DSPARK_REQUEST width=%d blocks=%ld offered=%ld accepted=%ld draft_ms=%.3f verify_ms=%.3f global_kv=%zu nv_slots=%d mx_slots=%d device_used=%zu session_pinned=%zu",
                             g_spec_draft_n_max, D.verifies - ver0, D.offered - off0, D.accepted - acc0,
                             D.draft_ms - draft_ms0, D.verify_ms - verify_ms0, global_bytes, E.nslot_nv, E.nslot_mx, total - free, sess_used());
                for (int i = 0; i < g_spec_draft_n_max; ++i)
                    std::fprintf(stderr, " p%d=%d/%d/%d", i + 1, accepted_at[i], checked_at[i], offered_at[i]);
                std::fputc('\n', stderr);
            }
            if (batch_request && spec_diag) {
                unsigned long long visits[NCALLS][VERIFY_VISIT_COUNTS];
                CK(cudaMemcpy(visits, V.counts, sizeof(visits), cudaMemcpyDeviceToHost));
                unsigned long long verify_bytes = 0;
                CK(cudaMemcpy(&verify_bytes, E.fbytes, sizeof(verify_bytes), cudaMemcpyDeviceToHost));
                unsigned long long totals[4] = {};
                for (int v = 0; v < NCALLS; ++v)
                    for (int i = 0; i < 4; ++i) totals[i] += visits[v][i];
                std::fprintf(stderr, "INK2_VERIFY rounds=%d graph_rounds=%d bonus=%d corrections=%d discarded=%d singles=%d near_ties=%d commit_ms=%.3f assignments=%llu unique=%llu resident=%llu h2d=%llu h2d_total=%llu prefix=",
                             batch_rounds, graph_rounds, bonus, corrections, wasted_rows, single_steps, near_ties, commit_ms,
                             totals[0], totals[1], totals[2], totals[3], verify_bytes - verify_bytes0);
                for (int i = 0; i <= g_spec_draft_n_max; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", accepted_prefix[i]);
                std::fprintf(stderr, " rejected=");
                for (int i = 0; i < g_spec_draft_n_max; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", rejected_at[i]);
                std::fputc('\n', stderr);
                if (g_verify_kernel == VerifyExpertKernel::native) {
                    std::fprintf(stderr, "INK2_VERIFY_EXPERTS");
                    for (int v = 0; v < NCALLS; ++v) {
                        std::fprintf(stderr, " %d:%llu", v, visits[v][4]);
                        for (int m = 1; m <= SMALL_T; ++m) std::fprintf(stderr, "/%llu", visits[v][4 + m]);
                    }
                    std::fputc('\n', stderr);
                }
                std::fprintf(stderr, "INK2_VERIFY_VISITS");
                for (int v = 0; v < NCALLS; ++v)
                    std::fprintf(stderr, " %d:%llu/%llu/%llu/%llu", v, visits[v][1], visits[v][0], visits[v][2], visits[v][3]);
                std::fputc('\n', stderr);
            }
            if (spec_audit && audit_rows) {
                std::fprintf(stderr, "INK2_VERIFY_AUDIT rows=%d argmax_diff=%d bit_diff_rows=%d rmse=%.7g max_abs=%.7g min_diff_gap=%.7g\n",
                             audit_rows, audit_different, audit_bit_diffs, std::sqrt(audit_sq / ((double) audit_rows * VOCAB)),
                             audit_max, audit_min_gap);
                std::fprintf(stderr, "INK2_VERIFY_AUDIT_POS");
                for (int r = 0; r < DBLK && audit_position[r]; ++r)
                    std::fprintf(stderr, " %d:%d/%d/%.7g/%.7g", r, audit_position_diff[r], audit_position[r],
                                 std::sqrt(audit_position_sq[r] / ((double) audit_position[r] * VOCAB)), audit_position_max[r]);
                std::fputc('\n', stderr);
                std::fprintf(stderr, "INK2_VERIFY_AUDIT_ROUTES");
                for (int v = 0; v < NCALLS; ++v) std::fprintf(stderr, " %d:%d", v, audit_route_diffs[v]);
                std::fputc('\n', stderr);
            }
            if (spec_diag && legacy_verify) {
                const long verifies = D.verifies - ver0;
                const long accepted = D.accepted - acc0;
                const long offered = D.offered - off0;
                unsigned cpu_unique[NL] = {}, cpu_rows[NL] = {};
                if (PF.verify_cpu_unique) {
                    CK(cudaMemcpy(cpu_unique, PF.verify_cpu_unique, sizeof(cpu_unique), cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(cpu_rows, PF.verify_cpu_rows, sizeof(cpu_rows), cudaMemcpyDeviceToHost));
                }
                unsigned core_unique = 0, outer_unique = 0, core_rows = 0, outer_rows = 0;
                for (int l = 0; l < NL; ++l) {
                    const bool core = l >= LOOP_BEGIN && l < LOOP_END;
                    (core ? core_unique : outer_unique) += cpu_unique[l];
                    (core ? core_rows : outer_rows) += cpu_rows[l];
                }
                const double mean_verifies = std::max(1L, verifies);
                const size_t staged = PF.fbytes - verify_staging0;
                std::fprintf(stderr,
                             "INK2_SPEC_METRICS n_max=%d rows=%d graph=%d verifies=%ld accepted=%ld offered=%ld acceptance=%.4f tokens_per_verify=%.3f draft_ms=%.2f verify_ms=%.2f staged_mb_per_verify=%.4f cpu_unique_core_per_verify=%.3f cpu_unique_outer_per_verify=%.3f cpu_routes_core_per_verify=%.3f cpu_routes_outer_per_verify=%.3f\n",
                             g_spec_draft_n_max, g_spec_draft_n_max + 1, E.graph, verifies, accepted, offered,
                             offered ? (double) accepted / offered : 0.0,
                             verifies ? 1.0 + (double) accepted / verifies : 0.0,
                             (D.draft_ms - draft_ms0) / mean_verifies, (D.verify_ms - verify_ms0) / mean_verifies,
                             staged / 1e6 / mean_verifies, core_unique / mean_verifies, outer_unique / mean_verifies,
                             core_rows / mean_verifies, outer_rows / mean_verifies);
            }
            const double t2 = now_ms();
            if (profile.stop) profile.stop();
            if (audit_logits && std::fflush(audit_logits.get()) != 0) write_ok = false;
            if (!write_ok) { ink2_emit("ERR writing attention audit logits"); continue; }
            if (server_audit) {
                if (g_cisa.d_candidate_trace) {
                    std::vector<int> trace((size_t) Ink2Cisa::TRACE_TOKENS * Ink2Cisa::NV * NQ * Ink2Cisa::TRACE_ROW);
                    CK(cudaMemcpy(trace.data(), g_cisa.d_candidate_trace, trace.size() * sizeof(int), cudaMemcpyDeviceToHost));
                    const char* path = std::getenv("INK2_CISA_CANDIDATE_TRACE");
                    FILE* file = std::fopen(path, "wbx");
                    bool ok = file != nullptr;
                    if (file) {
                        ok = std::fwrite(trace.data(), sizeof(int), trace.size(), file) == trace.size();
                        if (std::fclose(file) != 0) ok = false;
                    }
                    if (!ok) { ink2_emit("ERR writing CISA candidate trace"); continue; }
                }
                unsigned long long bytes_after = bytes_before;
                if (E.fbytes) CK(cudaMemcpy(&bytes_after, E.fbytes, 8, cudaMemcpyDeviceToHost));
                size_t bytes_per_row = 0;
                for (int slot = 0; slot < NCALLS; ++slot) if (E.S[slot].full)
                    for (int a = 0; a < 4; ++a) bytes_per_row += lat_slot_cell_bytes(slot, a);
                size_t free = 0, total = 0;
                CK(cudaMemGetInfo(&free, &total));
                std::fprintf(stderr, "INK2_ATTENTION_AUDIT prompt=%zu fed=%zu restored=%d global_kv=%zu mapped_kv=%zu "
                             "nv_slots=%d mx_slots=%d expert_pool=%zu device_free=%zu device_total=%zu expert_transfer=%llu teacher=%d\n",
                             pr.size(), n_fed, restore ? 1 : 0, (pr.size() + n_fed) * bytes_per_row, kv_mapped_for(E.kv_cells),
                             E.nslot_nv, E.nslot_mx, (size_t) E.nslot_nv * NV_BYTES + (size_t) E.nslot_mx * MX_BYTES,
                             free, total, bytes_after - bytes_before, teacher.empty() ? 0 : 1);
                unsigned long long demand[NL] = {};
                CK(cudaMemcpy(demand, E.audit_demand, sizeof(demand), cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "INK2_ATTENTION_DEMAND");
                for (int l = 0; l < NL; ++l) std::fprintf(stderr, " %d:%llu", l, demand[l]);
                std::fputc('\n', stderr);
            }
            if (legacy_verify && g_spec_draft_n_max > 0 && g_pf_elastic) pf_unmap();
            if (E.decode_misses) {
                unsigned long long misses[NL] = {};
                CK(cudaMemcpy(misses, E.decode_misses, sizeof(misses), cudaMemcpyDeviceToHost));
                std::fprintf(stderr, "INK2_DECODE_MISSES");
                for (int l = 0; l < NL; ++l) std::fprintf(stderr, " %d:%llu", l, misses[l]);
                std::fputc('\n', stderr);
            }
            g_vis.pending = false;
            if (cache_prompt) {
                hist = pr;
                hist.insert(hist.end(), gen.begin(), gen.begin() + n_fed);
                last_logits = logits;
            } else {
                hist.clear();
                last_logits.clear();
            }
            smp.rng = std::move(s.rng);
            // + drafts accepted / offered, prompt tokens not read (DONE fields 6-8: usage.cached_tokens, 9-10: transition/ttft)
            ink2_emit("DONE %zu %zu %.0f %.0f %s %ld %ld %zu %.1f %.1f %.3f %ld %.3f %ld %ld", gen.size(), pr.size(),
                      pure_prompt_ms, t2 - t1, finish, D.accepted - acc0, D.offered - off0, start, transition_ms, ttft_ms,
                      D.plain_ms - plain_ms0, D.plain_samples - plain_tokens0, D.spec_ms - spec_ms0,
                      D.spec_committed - spec_tokens0, D.verifies - ver0);
        }
        return 0;
    }

    if (!vis_paths.empty() || std::count(ids.begin(), ids.end(), IMAGE_TOKEN)) {   // pictures (ink2_vision.cuh)
        std::string ve = PF.TP > 0 ? vis_prepare(ids, vis_paths) : "pictures need --chunk > 0";
        if (ve.empty() && (int) ids.size() + n_gen > E.ctx) ve = "prompt + n exceeds --ctx " + std::to_string(E.ctx);
        if (ve.empty()) ve = vis_encode(0);
        if (!ve.empty()) { std::fprintf(stderr, "%s\n", ve.c_str()); return 1; }
    }
    if (spec) {   // speculative decoding: prompt in chunks, then draft and verify
        const double s0 = now_ms();
        for (size_t p0 = 0; p0 < ids.size();) {
            int T = (int) std::min((size_t) PF.TP, ids.size() - p0);
            if (g_pf_elastic) {
                T = pf_fit(T, (int) p0);
                if (T < g_pf_mapped_T) pf_unmap(false);
                pf_map(T);
            }
            forward_prefill(&ids[p0], T, (int) p0, nullptr);
            if (!g_spec_ngram_mod) {
                draft_context(PF.feat, (int) p0, T);
                if (p0 + T == ids.size()) draft_frnn(PF.feat + (size_t) (T - 1) * 4 * H);
            }
            p0 += T;
        }
        if (g_pf_elastic) {
            pf_unmap();
            slide_expand((int) ids.size() - 1);
            if (g_spec_draft_n_max > 0) pf_map(g_spec_draft_n_max + 1);
        }
        CK(cudaMemcpy(logits.data(), E.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
        const double s1 = now_ms();
        const size_t prompt_staging = PF.fbytes;
        Sampler smp;   // INK2_TEMP / INK2_SEED (tests): sampled speculative decoding
        if (const char* t = std::getenv("INK2_TEMP")) smp.temp = std::strtof(t, nullptr);
        if (const char* t = std::getenv("INK2_SEED")) smp.rng.seed(std::strtoull(t, nullptr, 10));
        std::vector<int> out = {sample(logits, smp)};
        spec_continue(out[0], (int) ids.size(), n_gen, smp, ids, [&](int t) { out.push_back(t); return true; }, nullptr);
        CK(cudaDeviceSynchronize());
        const double s2 = now_ms();
        out.resize(std::min((size_t) n_gen, out.size()));
        std::printf("gen:");
        for (int t : out) std::printf(" %d", t);
        std::printf("\nprompt %zu tokens %.0f ms (%.1f tok/s), decode %zu tokens %.0f ms (%.1f tok/s)\n", ids.size(),
                    s1 - s0, 1000.0 * ids.size() / (s1 - s0), out.size(), s2 - s1, 1000.0 * out.size() / (s2 - s1));
        std::printf("spec: %ld verifies, %.3f acceptance (%.2f drafts accepted per verify, %.2f offered); accepted-count histogram:",
                    D.verifies, (double) D.accepted / std::max(1L, D.offered),
                    (double) D.accepted / std::max(1L, D.verifies), (double) D.offered / std::max(1L, D.verifies));
        for (int k = 0; k < DBLK; ++k) std::printf(" %ld", D.hk[k]);
        std::printf("; %ld plain tokens, %ld switches to plain, %ld requests gated\n", D.plain, D.switches, D.gated);
        if (E.lazy_experts) {
            const size_t verify_staging = PF.fbytes - prompt_staging;
            std::printf("verify expert staging: %.1f MB/token (%.1f MB total)\n",
                        verify_staging / 1e6 / std::max<size_t>(1, out.size()), verify_staging / 1e6);
        }
        if (D.verifies)
            std::printf("mean spec phase per verify: draft %.1f ms, target verify %.1f ms, remaining %.1f ms\n",
                        D.draft_ms / D.verifies, D.verify_ms / D.verifies,
                        (D.spec_ms - D.draft_ms - D.verify_ms) / D.verifies);
        if (g_pf_elastic) pf_unmap();
        if (debug_step_logits) std::fclose(debug_step_logits);
        if (debug_verify_logits) std::fclose(debug_verify_logits);
        return 0;
    }
    FILE* fg = dump_logits.empty() ? nullptr : std::fopen(dump_logits.c_str(), "wb");
    const double t0 = now_ms();
    if (!load_prompt_state.empty()) {
        if (!prompt_state_io(load_prompt_state, ids, logits, false)) return 1;
        pools_fill(false);
        gpu_fetch_enable();
        refill_lazy_pool();
        full_split_fit(g_slide_last_pos);
    } else if (PF.TP > 0) {   // chunked prefill
        const bool report_progress = std::getenv("INK2_PREFILL_PROGRESS") != nullptr;
        size_t next_progress = 16384;
        std::vector<float> all(fg ? (size_t) PF.TP * VOCAB : 0);
        for (size_t p0 = 0, T = 0; p0 < ids.size(); p0 += T) {
            T = (size_t) pf_fit((int) std::min((size_t) PF.TP, ids.size() - p0), (int) p0);
            if ((int) T < g_pf_mapped_T) pf_unmap(false);
            pf_map((int) T);
            forward_prefill(&ids[p0], T, (int) p0, fg ? all.data() : nullptr);
            if (fg) std::fwrite(all.data(), 4, (size_t) T * VOCAB, fg);
            const size_t done = p0 + T;
            if (report_progress && (done >= next_progress || done == ids.size())) {
                std::fprintf(stderr, "prefill progress: %zu/%zu tokens in %.1f s\n", done, ids.size(), (now_ms() - t0) / 1000);
                next_progress = done + 16384;
            }
        }
        CK(cudaMemcpy(logits.data(), E.logits, (size_t) VOCAB * 4, cudaMemcpyDeviceToHost));
        pf_unmap();
    } else {
        for (size_t t = 0; t < ids.size(); ++t) {
            step(ids[t], (int) t, fg != nullptr || t + 1 == ids.size());
            if (fg) std::fwrite(logits.data(), 4, logits.size(), fg);
        }
    }
    CK(cudaDeviceSynchronize());
    const double t1 = now_ms();
    if (fg) std::fclose(fg);
    if (!save_prompt_state.empty() && !prompt_state_io(save_prompt_state, ids, logits, true)) return 1;
    if (E.grow) kv_fit((int) ids.size() + n_gen);
    write_placement_file(export_placement_path);
    apply_placement_file(placement_path);
    if (!placement_path.empty()) warm_cpu_workers((int) ids.size(), n_gen);
    if (!load_prompt_state.empty()) capture_decode_graph();
    DecodeTrace profile;
    if (!profile.begin(std::getenv("INK2_DECODE_CUPTI_LIBRARY"))) return 1;
    const double t_decode0 = now_ms();
    unsigned long long fb1 = 0, fb2 = 0;
    if (E.offload) CK(cudaMemcpy(&fb1, E.fbytes, 8, cudaMemcpyDeviceToHost));
    oracle_req_begin();
    std::printf("gen:");
    int pos = (int) ids.size();
    if (!replay_tokens_path.empty()) {
        for (int next : replay_ids) {
            std::printf(" %d", next);
            if (profile.mark) profile.mark("begin", pos);
            step(next, pos++, false);
            if (profile.mark) {
                CK(cudaStreamSynchronize(cudaStreamPerThread));
                profile.mark("end", pos - 1);
            }
        }
    } else {
        int next = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        for (int k = 0; k < n_gen; ++k) {
            std::printf(" %d", next);
            if (profile.mark) profile.mark("begin", pos);
            if (!debug_step_logits && E.d_argmax) {
                next = step_greedy(next, pos++);
            } else {
                step(next, pos++, true);
                next = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
            }
            if (profile.mark) profile.mark("end", pos - 1);
        }
    }
    CK(cudaDeviceSynchronize());
    const double t2 = now_ms();
    if (profile.stop) profile.stop();
    oracle_req_end_and_log((size_t) n_gen);
    if (E.offload) {
        CK(cudaMemcpy(&fb2, E.fbytes, 8, cudaMemcpyDeviceToHost));
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::printf("\nexpert fetch: prompt %.1f MB/token, decode %.1f MB/token; VRAM used %.2f GiB of %.2f\n",
                    (fb1 + PF.fbytes) / 1e6 / std::max<size_t>(1, ids.size()), (fb2 - fb1) / 1e6 / std::max(1, n_gen),
                    (tot - fr) / 1073741824.0, tot / 1073741824.0);
        if (E.gpu_fetch_active && E.fetch_stats) {
            int st[4] = {};
            CK(cudaMemcpy(st, E.fetch_stats, sizeof(st), cudaMemcpyDeviceToHost));
            std::printf("gpu fetch: %d fetches, %d slot hits, %d evictions, %d cpu-eligible misses\n", st[0], st[1], st[2], st[3]);
        }
    }
    if (E.rec_mode == 1) {
        std::vector<int> r(rec_n);
        CK(cudaMemcpy(r.data(), E.rec, rec_n * sizeof(int), cudaMemcpyDeviceToHost));
        FILE* f = std::fopen(rec_path.c_str(), "wb");
        if (!f || std::fwrite(r.data(), sizeof(int), rec_n, f) != rec_n) {
            std::fprintf(stderr, "cannot write routing record %s\n", rec_path.c_str());
            return 1;
        }
        std::fclose(f);
    }
    if (E.wait_ticks) {
        std::vector<unsigned long long> ticks((size_t) NCALLS * E.ctx);
        CK(cudaMemcpy(ticks.data(), E.wait_ticks, ticks.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        int clock_khz = 0;
        CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
        std::ofstream f(wait_trace_path);
        if (!f) { std::fprintf(stderr, "cannot write wait trace %s\n", wait_trace_path.c_str()); return 1; }
        f << "position,visit,layer,wait_ticks,wait_us,cpu_us_per_job\n";
        for (int slot = 0; slot < NCALLS; ++slot) {
            const int layer = slot < NL ? slot : LOOP_BEGIN + (slot - NL) % NLOOP;
            float cpu_us = 0.0f;
            for (int n = 0; n < E.cpu_nodes; ++n)
                if (E.bell[n]) cpu_us += E.bell[n]->us_job_layer[layer] / E.cpu_nodes;
            if (!(cpu_us > 0.0f)) {
                for (int n = 0; n < E.cpu_nodes; ++n)
                    if (E.bell[n]) cpu_us += (layer < MXFP8_FIRST ? E.bell[n]->us_job_nv : E.bell[n]->us_job_mx) / E.cpu_nodes;
            }
            for (int p = (int) ids.size(); p < (int) ids.size() + n_gen; ++p) {
                const unsigned long long value = ticks[(size_t) slot * E.ctx + p];
                const double us = value / (clock_khz / 1000.0);
                f << p << ',' << slot << ',' << layer << ',' << value << ',' << us << ',' << cpu_us << '\n';
            }
        }
    }
    if (debug_step_logits) std::fclose(debug_step_logits);
    if (debug_verify_logits) std::fclose(debug_verify_logits);
    std::printf("\nprompt %zu tokens %.0f ms (%.1f tok/s), decode %d tokens %.0f ms (%.1f tok/s)\n", ids.size(), t1 - t0,
                1000.0 * ids.size() / (t1 - t0), n_gen, t2 - t_decode0,
                n_gen > 0 ? 1000.0 * n_gen / (t2 - t_decode0) : 0.0);
    return 0;
}

namespace ink2 {
int engine_main(int argc, char ** argv) {
    return ink2_engine_main(argc, argv);
}
}  // namespace ink2
