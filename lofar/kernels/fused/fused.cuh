// Fused layer kernels: the non-attention work of one decoder layer in as few launches as possible.
//
//   combine   h += y, RMSNorm of h or of y            one launch instead of about 8 tensor kernels
//   qkv       packed QKV -> QK norm, every RoPE variant of q and k, cache / ring writes     instead of about 25
//   merge     log-sum-exp merge of the attention passes                                     instead of about 15
//   merge_parts   LoFaR decode: sink_merge on the unmerged splits of the far and the near attention call
//             (LOFAR_DECODE_PARTS)                                     instead of two split combines and sink_merge
//   near_parts, merge_chunks   LoFaR decode: the recent field and the sinks in chunks on a branch beside the far attention call,
//             then one merge of the far splits and the chunks (LOFAR_FUSED_DECODE, long contexts)
//   gemv      a decode row's matrix-vector product, read at the speed of the memory (LOFAR_GEMV)   instead of cuBLAS GEMM
//   gate      silu(gate) * up                                                               instead of about 6
//   sink_merge  LoFaR decode: the sink pass, the sink reference, the pivot constant and the merge of the three passes
//             (LOFAR_FUSED_DECODE)                                         instead of an attention call, merge and about 9
//
// All kernels work on rows: a row is one slot of a decode step or one token of a prefill chunk, so the same kernel serves
// both.  bf16 in and out; every operation rounds to bf16 where the reference's tensor operation does (rnd), because sums over a million
// keys are sensitive to it.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "fused_args.h"

namespace lc {

__device__ __forceinline__ float rnd(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// The two bf16 values of a 32-bit word (little endian: the first one is the low half) as float32.
__device__ __forceinline__ float bf_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

__device__ __forceinline__ float reduce_warp(float x) {
#pragma unroll
    for (int s = kWarp / 2; s > 0; s /= 2) x += __shfl_xor_sync(0xffffffff, x, s);
    return x;
}



// The norm over the whole projection in a block of one warp (qkv_kernel<true>): eight heads' words of this lane's two planes, and
// the squares of eight heads summed over the lanes.  The sums are reduce_warp's, stage by stage: eight shuffles in a row that do
// not wait for each other, where a head's five stages one after the other each wait for the one before.
__device__ __forceinline__ void whole_load8(const uint32_t* base, int h0, int heads, int P_, int lane, uint32_t* wx, uint32_t* wy) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (h0 + k < heads) {
            wx[k] = base[(h0 + k) * P_ + lane];
            wy[k] = base[(h0 + k) * P_ + P_ / 2 + lane];
        }
    }
}
__device__ __forceinline__ float whole_sum8(const uint32_t* wx, const uint32_t* wy, int h0, int heads, int lane, float own) {
    float s[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        s[k] = 0.f;
        if (h0 + k < heads) {
            const float hx[2] = {bf_lo(wx[k]), bf_hi(wx[k])}, hy[2] = {bf_lo(wy[k]), bf_hi(wy[k])};
#pragma unroll
            for (int i = 0; i < 2; i++) s[k] += hx[i] * hx[i] + hy[i] * hy[i];
        }
    }
#pragma unroll
    for (int m = kWarp / 2; m > 0; m /= 2) {
#pragma unroll
        for (int k = 0; k < 8; k++) s[k] += __shfl_xor_sync(0xffffffff, s[k], m);
    }
#pragma unroll
    for (int k = 0; k < 8; k++)
        if (h0 + k == lane) own = s[k];
    return own;
}

// One block per (row, source, group of 32 heads).  A warp holds one head, a thread `planes_per_thread` planes.
// kPerHead: one block per (row, output, head) instead (decode rows); only this variant carries the per-output scale, which the
// 1024-thread variant has no registers left for.  With the norm over the whole projection: head width 128 and up to 32 heads.
template <bool kPerHead>
__global__ void __launch_bounds__(1024) qkv_kernel(QkvArgs a) {   // 1024 threads: at most 64 registers a thread (sm_80 needs the cap)
    const int lane = threadIdx.x % kWarp;
    // A block holds 32 heads (more query heads take more blocks per row), or with per_head one head: a decode step has few rows, and
    // its heads then spread over the SMs instead of sharing one.
    const int G = kPerHead ? a.H : (a.H + kWarp - 1) / kWarp;
    const int head = kPerHead ? blockIdx.x % G : threadIdx.x / kWarp + (blockIdx.x % G) * kWarp;
    // kPerHead: a block also holds one output only (its source's norm is computed again by every output's block).  A thread waits
    // for a load where it first uses the value, so a block that writes its source's outputs one after the other waits for each
    // output's mask and table in turn.
    const int only = kPerHead ? (blockIdx.x / G) % a.n_out : -1;
    const int r = blockIdx.x / ((kPerHead ? a.n_out : 3) * G);
    const int src = kPerHead ? a.out[only].src : (blockIdx.x / G) % 3;
    const int heads = src == 0 ? a.H : a.Hk;
    const int P_ = a.d / 2;
    const int ppt = P_ / kWarp;                                  // planes per thread: P_ is a multiple of the warp size
    const bool mine = head < heads;
    const bool whole = a.norm == 2 && src < 2;
    __shared__ float sum[kWarp];

    float x[8], y[8];                                            // planes of this thread: first / second half
    const __nv_bfloat16* row = a.P + (int64_t)r * ((a.H + 2 * a.Hk) * a.d) + (src == 0 ? 0 : (src == 1 ? a.H : a.H + a.Hk)) * a.d + head * a.d;
    float ss = 0.f;
    float nwx[8], nwy[8];                                        // the QK norm's weights of these planes, asked for with the row
    if (mine) {
#pragma unroll
        for (int i = 0; i < ppt && i < 8; i++) {
            x[i] = __bfloat162float(row[lane * ppt + i]);
            y[i] = __bfloat162float(row[P_ + lane * ppt + i]);
        }
        if (a.norm && src < 2) {
            const __nv_bfloat16* w = a.w[src];
            const int base = whole ? head * a.d : 0;
#pragma unroll
            for (int i = 0; i < ppt && i < 8; i++) {
                nwx[i] = __bfloat162float(w[base + lane * ppt + i]);
                nwy[i] = __bfloat162float(w[base + P_ + lane * ppt + i]);
            }
        }
    }
    const int64_t slot = a.slot[r];
    const int pos = a.pos[r];
    if (mine) {
#pragma unroll
        for (int i = 0; i < ppt && i < 8; i++) ss += x[i] * x[i] + y[i] * y[i];
    }
    float g = 1.f;
    if (kPerHead && whole) {
        // The norm over the whole projection in a block that holds one head: the squares of every head of the source, summed as
        // the 32-head block sums them (per head over the lanes, then over the heads), so the two layouts give the same bits.
        // Head width 128 (two planes per lane: one 32-bit word for the first halves, one for the second) and at most 32 heads.
        // Every load first, in four arrays of eight words each way (one array of 32 stays in local memory, and a thread that
        // stores each word there before it asks for the next waits for 64 loads in turn), then the sums.
        const uint32_t* base = reinterpret_cast<const uint32_t*>(row - head * a.d);
        uint32_t x0[8], y0[8], x1[8], y1[8], x2[8], y2[8], x3[8], y3[8];
        whole_load8(base, 0, heads, P_, lane, x0, y0);
        whole_load8(base, 8, heads, P_, lane, x1, y1);
        whole_load8(base, 16, heads, P_, lane, x2, y2);
        whole_load8(base, 24, heads, P_, lane, x3, y3);
        float own = 0.f;
        own = whole_sum8(x0, y0, 0, heads, lane, own);
        own = whole_sum8(x1, y1, 8, heads, lane, own);
        own = whole_sum8(x2, y2, 16, heads, lane, own);
        own = whole_sum8(x3, y3, 24, heads, lane, own);
        g = rsqrtf(reduce_warp(own) / (heads * a.d) + a.eps);
    } else if (a.norm && src < 2) {
        ss = reduce_warp(ss);
        if (whole) {
            if (lane == 0) sum[head] = mine ? ss : 0.f;
            __syncthreads();
            float t = lane < (int)(blockDim.x / kWarp) ? sum[lane] : 0.f;
            t = reduce_warp(t);
            g = rsqrtf(t / (heads * a.d) + a.eps);
        } else if (mine) {
            g = rsqrtf(ss / a.d + a.eps);
        }
    }
    if (!mine) return;
    if (a.norm && src < 2) {
#pragma unroll
        for (int i = 0; i < ppt && i < 8; i++) {
            x[i] = rnd((a.norm_single ? x[i] * g : rnd(x[i] * g)) * nwx[i]);
            y[i] = rnd((a.norm_single ? y[i] * g : rnd(y[i] * g)) * nwy[i]);
        }
    }
    if (src == 0 && a.qscale) {                                  // values are bf16 here (read, or rounded after the norm)
        const float l = a.qscale[r];
#pragma unroll
        for (int i = 0; i < ppt && i < 8; i++) {
            x[i] = rnd(x[i] * l);
            y[i] = rnd(y[i] * l);
        }
    }
    for (int o = kPerHead ? only : 0; o < (kPerHead ? only + 1 : a.n_out); o++) {
        const Out& u = a.out[o];
        if (u.src != src) continue;
        int rowi = u.row_off < 0 ? 0 : pos - u.row_off;
        if (u.period) rowi %= u.period;
        if (u.row_max && rowi >= u.row_max) continue;
        for (int c = 0; c < u.rep; c++) {
            const int oh = head * u.rep + c;
            __nv_bfloat16* dst = u.dst + slot * u.slot_stride + (int64_t)rowi * u.row_stride + (int64_t)oh * u.width;
#pragma unroll
            for (int i = 0; i < ppt && i < 8; i++) {
                const int j = lane * ppt + i;
                if (j < u.plane0) continue;
                float cs = 1.f, sn = 0.f;
                if (u.cos) {
                    bool first = true;
                    if (u.mask) first = u.mask[(u.mask_stride ? oh * u.mask_stride : 0) + j];
                    if (first) {
                        const int64_t t = (int64_t)(u.tab_stride ? pos * u.tab_stride : 0) + j;
                        cs = u.cos[t]; sn = u.sin[t];
                    } else if (u.cos2) {
                        const int64_t t = (int64_t)(u.tab2_stride ? pos * u.tab2_stride : 0) + j;
                        cs = u.cos2[t]; sn = u.sin2[t];
                    }
                }
                float a1 = !u.cos ? x[i] : (a.norm_single ? x[i] * cs - y[i] * sn : rnd(x[i] * cs) - rnd(y[i] * sn));
                float a2 = !u.cos ? y[i] : (a.norm_single ? y[i] * cs + x[i] * sn : rnd(y[i] * cs) + rnd(x[i] * sn));
                if (kPerHead && u.scale) {                       // (bf16 output).float() * scale, rounded: two roundings, as the tensors do
                    const float l = u.scale[r];
                    a1 = rnd(a1) * l;
                    a2 = rnd(a2) * l;
                }
                if (u.plane0 == 0 && u.width == a.d) {
                    dst[j] = __float2bfloat16_rn(a1);
                    dst[P_ + j] = __float2bfloat16_rn(a2);
                } else {                                         // compact layout
                    const int w = P_ - u.plane0;
                    dst[j - u.plane0] = __float2bfloat16_rn(a1);
                    dst[w + j - u.plane0] = __float2bfloat16_rn(a2);
                }
            }
            if (u.plane0 || u.width != a.d) {                    // zero pad of the compact layout, written by the block's last warp lanes
                const int w = 2 * (P_ - u.plane0);
                for (int e = w + lane; e < u.width; e += kWarp) dst[e] = __float2bfloat16_rn(0.f);
            }
        }
    }
}


__device__ __forceinline__ void load16(const __nv_bfloat16* p, float* v) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    float2 f;
#define LC_UNPACK(w, i) f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(w))); v[i] = f.x; v[(i) + 1] = f.y;
    LC_UNPACK(a.x, 0) LC_UNPACK(a.y, 2) LC_UNPACK(a.z, 4) LC_UNPACK(a.w, 6)
    LC_UNPACK(b.x, 8) LC_UNPACK(b.y, 10) LC_UNPACK(b.z, 12) LC_UNPACK(b.w, 14)
#undef LC_UNPACK
}

__device__ __forceinline__ void store16(__nv_bfloat16* p, const float* v) {
    uint4 a, b;
#define LC_PACK(w, i) { __nv_bfloat162 t = __float22bfloat162_rn(make_float2(v[i], v[(i) + 1])); w = *reinterpret_cast<const uint*>(&t); }
    LC_PACK(a.x, 0) LC_PACK(a.y, 2) LC_PACK(a.z, 4) LC_PACK(a.w, 6)
    LC_PACK(b.x, 8) LC_PACK(b.y, 10) LC_PACK(b.z, 12) LC_PACK(b.w, 14)
#undef LC_PACK
    *reinterpret_cast<uint4*>(p) = a;
    *reinterpret_cast<uint4*>(p + 8) = b;
}

// 16 elements per thread, one 32-byte load and store per stream; a block is one row, D / 16 threads, so D is a multiple of 512.
__device__ __forceinline__ void round16(float* v) {
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        const float2 f = __bfloat1622float2(__float22bfloat162_rn(make_float2(v[i], v[i + 1])));
        v[i] = f.x; v[i + 1] = f.y;
    }
}

__global__ void __launch_bounds__(1024) combine_kernel(CombineArgs a) {
    const int r = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t / kWarp, lane = t % kWarp;
    const int warps = blockDim.x / kWarp;
    __shared__ float sum[kMaxCombineWarps];
    const int64_t off = (int64_t)r * a.D + t * 16;
    const bool on = t * 16 < a.D;                 // blocks are rounded up to whole warps: D a multiple of 16 (Gemma-2-2B: 2304)
    float v[16], u[16], wt[16];
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = 0.f;
    if (a.mode == 0) {
        if (on) load16(a.h + off, v);
        if (a.y && on) {
            load16(a.y + off, u);
#pragma unroll
            for (int i = 0; i < 16; i++) v[i] += u[i];
            round16(v);
            store16(a.h + off, v);
        }
    } else if (on) {
        load16(a.y + off, v);
    }
    if (!a.w && !a.w32) return;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i++) ss += v[i] * v[i];
    ss = reduce_warp(ss);
    if (lane == 0) sum[warp] = ss;
    __syncthreads();
    float tot = lane < warps ? sum[lane] : 0.f;
    tot = reduce_warp(tot);
    const float g = rsqrtf(tot / a.D + a.eps);
    if (!on) return;
    if (a.w32) {
#pragma unroll
        for (int i = 0; i < 16; i++) wt[i] = a.w32[t * 16 + i];
    } else {
        load16(a.w + t * 16, wt);
    }
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] *= g;
    if (!a.norm_single) round16(v);
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] *= wt[i];
    if (a.mode == 0) {
        if (a.x) store16(a.x + off, v);
    } else {
        round16(v);
        load16(a.h + off, u);
#pragma unroll
        for (int i = 0; i < 16; i++) v[i] += u[i];
        store16(a.h + off, v);
    }
}

// One block per row and group of 32 heads: a warp is a head.
__global__ void __launch_bounds__(1024) merge_kernel(MergeArgs a) {
    // A block holds up to 32 heads of a row (a warp each), or with per_head one head: a decode step has few rows, and 32 warps on
    // one SM take longer than 32 blocks of one warp.
    const int G = a.per_head ? a.H : (a.H + kWarp - 1) / kWarp;
    const int head = a.per_head ? blockIdx.x % G : threadIdx.x / kWarp + (blockIdx.x % G) * kWarp;
    const int lane = threadIdx.x % kWarp;
    const int r = blockIdx.x / G;
    const int ppt = a.d / kWarp;
    if (head >= a.H) return;
    const int be = r / a.S, s = r - be * a.S;
    const int64_t off = (int64_t)r * a.H * a.d + (int64_t)head * a.d + lane * ppt;
    // Every load first, none depending on another: a thread that loads inside the arithmetic waits for each load in turn.
    float l[4], ov[4][16];
    int cnt[4];
#pragma unroll
    for (int p = 0; p < 4; p++) {
        l[p] = -3.4e38f; cnt[p] = 1;
        if (p < a.n) {
            l[p] = a.lse[p][(int64_t)be * a.H * a.S + (int64_t)head * a.S + s];
            if (a.count[p]) cnt[p] = a.count[p][r];
#pragma unroll
            for (int e = 0; e < 16; e++)
                if (e < ppt) ov[p][e] = __bfloat162float(a.o[p][off + e]);
        }
    }
    float mx = -3.4e38f;
    for (int p = 0; p < a.n; p++) {
        if (cnt[p] <= 0) l[p] = -3.4e38f;
        if (l[p] > mx) mx = l[p];
    }
    float w[4];
    float tot = 0.f;
    for (int p = 0; p < a.n; p++) {
        w[p] = l[p] > -3.0e38f ? expf(l[p] - mx) : 0.f;
        tot += w[p];
    }
    const float inv = 1.f / tot;
#pragma unroll
    for (int e = 0; e < ppt && e < 16; e++) {
        float s = 0.f;
        for (int p = 0; p < a.n; p++) {
            if (w[p] > 0.f) s += w[p] * ov[p][e];
        }
        a.out[off + e] = __float2bfloat16_rn(s * inv);
    }
}


// Block reductions over kSinkThreads threads: every thread gets the result.
__device__ __forceinline__ float block_max(float x, float* red) {
#pragma unroll
    for (int s = kWarp / 2; s > 0; s /= 2) x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, s));
    if (threadIdx.x % kWarp == 0) red[threadIdx.x / kWarp] = x;
    __syncthreads();
    float y = red[0];
#pragma unroll
    for (int i = 1; i < kSinkThreads / kWarp; i++) y = fmaxf(y, red[i]);
    __syncthreads();
    return y;
}
__device__ __forceinline__ float block_sum(float x, float* red) {
    x = reduce_warp(x);
    if (threadIdx.x % kWarp == 0) red[threadIdx.x / kWarp] = x;
    __syncthreads();
    float y = red[0];
#pragma unroll
    for (int i = 1; i < kSinkThreads / kWarp; i++) y += red[i];
    __syncthreads();
    return y;
}

// One block per (row, query head).  The head's sink keys, then their values, are staged in shared memory with 16-byte loads (a thread
// that walks global memory one element at a time waits for every load); thread t scores sink key t, thread e sums output element e
// and merges it with the near and the far pass.  The sink pass in float32 with one rounding of its output to bf16; the merge is the
// arithmetic of merge_kernel on passes (near, sink, far).
__global__ void sink_merge_kernel(SinkMergeArgs a) {
    const int r = blockIdx.x / a.H, head = blockIdx.x % a.H;
    const int kv = head / (a.H / a.Hk);
    const int t = threadIdx.x;
    const int64_t rh = (int64_t)r * a.H + head;
    __shared__ __align__(16) __nv_bfloat16 buf[kSinkElems];
    __shared__ __align__(4) __nv_bfloat16 q[kSinkThreads];
    __shared__ float p[kSinkThreads], red[kSinkThreads / kWarp];
    // What the merge reads, loaded now: it arrives while the sink pass computes.
    const int c_n = a.count[0][r], c_s = a.count[1][r], c_f = a.count[2][r];
    const float lse_n = a.lse_n[rh], lse_f = a.lse_f[rh], oml = a.oml[r], shift = a.shift[r];
    float on = 0.f, of = 0.f;
    if (t < a.d) {
        on = __bfloat162float(a.o_n[rh * a.d + t]);
        of = __bfloat162float(a.o_f[rh * a.d + t]);
    }
    const int n = c_s < 1 ? 1 : (c_s > a.ns ? a.ns : c_s);
    const int upr = a.d / 8;                                     // 16-byte units per row
    const int64_t su = (int64_t)a.Hk * upr;                      // units between rows
    const int units = n * upr;
    uint4* bu = reinterpret_cast<uint4*>(buf);
    const uint4* Ku = reinterpret_cast<const uint4*>(a.K + (int64_t)kv * a.d);
    // Staging: every load of a thread first, then its stores (a store between two loads makes the thread wait for each load).
    uint4 st[kSinkElems / 8 / kSinkThreads];
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Ku[(int64_t)j * su + (u - j * upr)];
    }
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    if (t < a.d) q[t] = a.q[rh * a.d + t];
    __syncthreads();
    float sc = -3.4e38f;
    if (t < n) {
        // Rows are a multiple of 128 bytes apart, so the threads of a warp would read one shared-memory bank if they walked their
        // rows in step; thread t starts at word t instead (a word = two bf16 = one bank slot) and wraps around.
        const int W = a.d / 2;
        const uint32_t* kw = reinterpret_cast<const uint32_t*>(buf) + t * W;
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(q);
        int c = t % W;
        float acc = 0.f;
#pragma unroll 8
        for (int i = 0; i < W; i++) {
            const uint32_t kk = kw[c], qq = qw[c];
            acc += __uint_as_float(qq << 16) * __uint_as_float(kk << 16) + __uint_as_float(qq & 0xffff0000u) * __uint_as_float(kk & 0xffff0000u);
            c = c + 1 == W ? 0 : c + 1;
        }
        sc = acc;
    }
    const float mx = block_max(sc, red);                         // the sink reference: the largest raw score; all threads past the keys
    const float w = t < n ? expf(a.scale * (sc - mx)) : 0.f;
    const float tot = block_sum(w, red);
    p[t] = w;
    const uint4* Vu = reinterpret_cast<const uint4*>(a.V + (int64_t)kv * a.d);
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Vu[(int64_t)j * su + (u - j * upr)];
    }
    __syncthreads();                                             // the scores no longer read the keys
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    __syncthreads();
    if (t >= a.d) return;
    float acc = 0.f;
#pragma unroll 8
    for (int j = 0; j < n; j++) acc += p[j] * __bfloat162float(buf[j * a.d + t]);
    // The merge of merge_kernel: passes near, sink, far; the far pass's lse carries the pivot constant.
    float l[3] = {lse_n, a.scale * mx + logf(tot), lse_f + oml * ((a.zero_ref ? 0.f : mx) - shift)};
    const float o[3] = {on, rnd(acc / tot), of};
    if (c_n <= 0) l[0] = -3.4e38f;
    if (c_s <= 0) l[1] = -3.4e38f;
    if (c_f <= 0) l[2] = -3.4e38f;
    float mxl = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 3; i++)
        if (l[i] > mxl) mxl = l[i];
    float wl[3];
    float totl = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        wl[i] = l[i] > -3.0e38f ? expf(l[i] - mxl) : 0.f;
        totl += wl[i];
    }
    const float inv = 1.f / totl;
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 3; i++)
        if (wl[i] > 0.f) s += wl[i] * o[i];
    a.out[rh * a.d + t] = __float2bfloat16_rn(s * inv);
}

// One block per query head; kSinkThreads threads.  The sink pass is sink_merge_kernel's; then thread p holds the logit of pass p
// (far splits, near splits, the sink pass) and thread e sums output element e over the passes.
__global__ void merge_parts_kernel(MergePartsArgs a) {
    const int head = blockIdx.x;
    const int kv = head / (a.H / a.Hk);
    const int t = threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 buf[kSinkElems];
    __shared__ __align__(4) __nv_bfloat16 q[kSinkThreads];
    __shared__ float p[kSinkThreads], red[kSinkThreads / kWarp];
    // What the merge reads, asked for now: it arrives while the sink pass computes.
    const int c_n = a.count[0][0], c_s = a.count[1][0], c_f = a.count[2][0];
    const float oml = a.oml[0], shift = a.shift[0];
    const int Sf = a.fsplit ? (a.fsplit[0] < a.S ? a.fsplit[0] : a.S) : a.S;
    const int Sn = a.nsplit ? (a.nsplit[0] < a.Sn ? a.nsplit[0] : a.Sn) : a.Sn;
    const bool f1 = !a.fo || Sf <= 1, n1 = !a.no || Sn <= 1;     // the pass is one split: the call's own output holds it
    const int N = a.S + a.Sn;                                    // the sink pass is pass N
    float l = -3.4e38f;
    if (t < a.S) {
        if (c_f > 0 && t < (f1 ? 1 : Sf)) l = f1 ? a.fl1[head] : a.fl[(int64_t)t * a.H + head];
    } else if (t < N) {
        const int k = t - a.S;
        if (c_n > 0 && k < (n1 ? 1 : Sn)) l = n1 ? a.nl1[head] : a.nl[(int64_t)k * a.H + head];
    }
    // Output element t of the first kEarly passes, also asked for now (a split the scheduler did not use is read too: its value
    // stays out of the sum below).  More passes than that are read in waves at the end.
    float early[kEarly];
    if (t < a.d) {
#pragma unroll
        for (int i = 0; i < kEarly; i++) {
            const int k = i < N ? i : N - 1;
            if (k < a.S) early[i] = f1 ? __bfloat162float(a.fo16[(int64_t)head * a.d + t]) : a.fo[((int64_t)k * a.H + head) * a.d + t];
            else early[i] = n1 ? __bfloat162float(a.no16[(int64_t)head * a.d + t]) : a.no[((int64_t)(k - a.S) * a.H + head) * a.d + t];
        }
    }
    const int n = c_s < 1 ? 1 : (c_s > a.ns ? a.ns : c_s);
    const int upr = a.d / 8;                                     // 16-byte units per row
    const int64_t su = (int64_t)a.Hk * upr;                      // units between rows
    const int units = n * upr;
    uint4* bu = reinterpret_cast<uint4*>(buf);
    const uint4* Ku = reinterpret_cast<const uint4*>(a.K + (int64_t)kv * a.d);
    uint4 st[kSinkElems / 8 / kSinkThreads];
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Ku[(int64_t)j * su + (u - j * upr)];
    }
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    if (t < a.d) q[t] = a.q[(int64_t)head * a.d + t];
    if (t == 0 && head == 0) {
        if (a.zero[0]) *a.zero[0] = 0;
        if (a.zero[1]) *a.zero[1] = 0;
    }
    __syncthreads();
    float sc = -3.4e38f;
    if (t < n) {
        const int W = a.d / 2;
        const uint32_t* kw = reinterpret_cast<const uint32_t*>(buf) + t * W;
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(q);
        int c = t % W;
        float acc = 0.f;
#pragma unroll 8
        for (int i = 0; i < W; i++) {
            const uint32_t kk = kw[c], qq = qw[c];
            acc += __uint_as_float(qq << 16) * __uint_as_float(kk << 16) + __uint_as_float(qq & 0xffff0000u) * __uint_as_float(kk & 0xffff0000u);
            c = c + 1 == W ? 0 : c + 1;
        }
        sc = acc;
    }
    const float mx = block_max(sc, red);                         // the sink reference: the largest raw score
    const float ws = t < n ? expf(a.scale * (sc - mx)) : 0.f;
    const float tot = block_sum(ws, red);
    p[t] = ws;
    const uint4* Vu = reinterpret_cast<const uint4*>(a.V + (int64_t)kv * a.d);
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Vu[(int64_t)j * su + (u - j * upr)];
    }
    __syncthreads();                                             // the scores no longer read the keys
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    __syncthreads();
    float os = 0.f;                                              // the sink pass's output element t
    if (t < a.d) {
#pragma unroll 8
        for (int j = 0; j < n; j++) os += p[j] * __bfloat162float(buf[j * a.d + t]);
        os /= tot;
    }
    // The logits of the passes: the far splits with the pivot constant, the near splits, the sink pass (thread N).
    if (t < a.S && l > -3.0e38f) l += oml * ((a.zero_ref ? 0.f : mx) - shift);
    if (t == N && c_s > 0) l = a.scale * mx + logf(tot);
    if (!(l > -3.0e38f)) l = -3.4e38f;                           // a pass without keys (the attention kernel leaves -inf)
    const float mxl = block_max(l, red);
    const float wt = l > -3.0e38f ? expf(l - mxl) : 0.f;
    const float totl = block_sum(wt, red);
    p[t] = wt;                                                   // block_sum's barrier is behind every read of the sink weights
    __syncthreads();
    if (t >= a.d) return;
    float acc = p[N] > 0.f ? p[N] * os : 0.f;
#pragma unroll
    for (int i = 0; i < kEarly; i++) {
        const float wp = i < N ? p[i] : 0.f;
        if (wp > 0.f) acc += wp * early[i];
    }
    // The passes beyond kEarly: eight loads, then their eight products (a thread that uses each value before it asks for the next
    // waits for every load).  A pass of weight 0 may hold anything: its value stays out of the sum.
    for (int p0 = kEarly; p0 < N; p0 += 8) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int k = p0 + i < N ? p0 + i : N - 1;
            if (k < a.S) v[i] = f1 ? __bfloat162float(a.fo16[(int64_t)head * a.d + t]) : a.fo[((int64_t)k * a.H + head) * a.d + t];
            else v[i] = n1 ? __bfloat162float(a.no16[(int64_t)head * a.d + t]) : a.no[((int64_t)(k - a.S) * a.H + head) * a.d + t];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float wp = p0 + i < N ? p[p0 + i] : 0.f;
            if (wp > 0.f) acc += wp * v[i];
        }
    }
    a.out[(int64_t)head * a.d + t] = __float2bfloat16_rn(acc / totl);
}

// One block per (KV head, chunk); kSinkThreads threads.  The staging is sink_merge_kernel's (16-byte loads, all loads of a thread
// before its stores).  Scores and outputs are spread over the threads as items: item w of G x 128 goes to thread w mod 256.
__global__ void near_parts_kernel(NearPartsArgs a) {
    const int G = a.H / a.Hk;
    const int kv = blockIdx.x % a.Hk, c = blockIdx.x / a.Hk;
    const int t = threadIdx.x;
    const bool sink = c == a.chunks;
    const int h0 = kv * G;                                       // the block's first query head
    __shared__ __align__(16) __nv_bfloat16 buf[kSinkElems];
    __shared__ __align__(16) __nv_bfloat16 q[kMaxGroup * kSinkThreads];
    __shared__ float sc[kMaxGroup * kPartKeys], red[kSinkThreads / kWarp];
    const int first = sink ? 0 : c * kPartKeys;
    int n = (sink ? min(a.count_s[0], a.ns) : min(a.count_n[0], a.cap)) - first;
    n = n > kPartKeys ? kPartKeys : n;
    float* pl = a.pl + (int64_t)c * a.H + h0;
    if (n <= 0) {
        if (t < G) {
            pl[t] = -3.4e38f;
            if (sink) a.ref[h0 + t] = 0.f;
        }
        return;
    }
    const int upr = a.d / 8;                                     // 16-byte units per row
    const int64_t su = (int64_t)a.Hk * upr;                      // units between rows
    const int units = n * upr;
    uint4* bu = reinterpret_cast<uint4*>(buf);
    const uint4* Ku = reinterpret_cast<const uint4*>((sink ? a.Ks : a.Kn) + ((int64_t)first * a.Hk + kv) * a.d);
    uint4 st[kSinkElems / 8 / kSinkThreads];
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Ku[(int64_t)j * su + (u - j * upr)];
    }
    if (t < G * upr) reinterpret_cast<uint4*>(q)[t] = reinterpret_cast<const uint4*>((sink ? a.qs : a.q) + (int64_t)h0 * a.d)[t];
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    __syncthreads();
    // Scores.  A key's words are walked from word j of its row on, wrapping around: rows are a multiple of 128 bytes apart, so the
    // threads of a warp would otherwise read one shared-memory bank.
    const int W = a.d / 2;
    for (int w = t; w < G * kPartKeys; w += kSinkThreads) {
        const int g = w / kPartKeys, j = w - g * kPartKeys;
        if (j >= n) continue;
        const uint32_t* kw = reinterpret_cast<const uint32_t*>(buf) + j * W;
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(q) + g * W;
        int cw = j % W;
        float acc = 0.f;
#pragma unroll 8
        for (int i = 0; i < W; i++) {
            const uint32_t kk = kw[cw], qq = qw[cw];
            acc += __uint_as_float(qq << 16) * __uint_as_float(kk << 16) + __uint_as_float(qq & 0xffff0000u) * __uint_as_float(kk & 0xffff0000u);
            cw = cw + 1 == W ? 0 : cw + 1;
        }
        sc[w] = acc;
    }
    __syncthreads();
    // Per head: the largest score, the weights (which replace the scores) and their sum.
    float mx[kMaxGroup], tot[kMaxGroup];
    for (int g = 0; g < G; g++) {
        const float x = t < n ? sc[g * kPartKeys + t] : -3.4e38f;
        mx[g] = block_max(x, red);
        const float wgt = t < n ? expf(a.scale * (x - mx[g])) : 0.f;
        tot[g] = block_sum(wgt, red);
        if (t < n) sc[g * kPartKeys + t] = wgt;
    }
    const uint4* Vu = reinterpret_cast<const uint4*>((sink ? a.Vs : a.Vn) + ((int64_t)first * a.Hk + kv) * a.d);
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        const int j = u / upr;
        if (u < units) st[i] = Vu[(int64_t)j * su + (u - j * upr)];
    }
    __syncthreads();                                             // the weights are written, the scores no longer read the keys
#pragma unroll
    for (int i = 0; i < kSinkElems / 8 / kSinkThreads; i++) {
        const int u = t + i * kSinkThreads;
        if (u < units) bu[u] = st[i];
    }
    __syncthreads();
    float* po = a.po + ((int64_t)c * a.H + h0) * a.d;
    for (int w = t; w < G * a.d; w += kSinkThreads) {
        const int g = w / a.d, e = w - g * a.d;
        const float* p = sc + g * kPartKeys;
        float acc = 0.f;
#pragma unroll 8
        for (int j = 0; j < n; j++) acc += p[j] * __bfloat162float(buf[j * a.d + e]);
        po[w] = acc / tot[g];
    }
    if (t < G) {
        pl[t] = a.scale * mx[t] + logf(tot[t]);
        if (sink) a.ref[h0 + t] = mx[t];
    }
}

// One block per query head; kSinkThreads threads: thread p holds pass p's logit (far splits, recent splits, chunks), thread e
// sums output element e.
__global__ void merge_chunks_kernel(MergeChunksArgs a) {
    const int head = blockIdx.x, t = threadIdx.x;
    __shared__ float w[kSinkThreads], red[kSinkThreads / kWarp];
    const int c_n = a.count[0][0], c_s = a.count[1][0], c_f = a.count[2][0];
    const int Sf = a.fsplit ? (a.fsplit[0] < a.S ? a.fsplit[0] : a.S) : a.S;
    const int Sn = a.nsplit ? (a.nsplit[0] < a.Sn ? a.nsplit[0] : a.Sn) : a.Sn;
    const bool f1 = !a.fo || Sf <= 1, n1 = !a.no || Sn <= 1;     // the pass is one split: the call's own output holds it
    const int B = a.S + a.Sn, N = B + a.P;
    float l = -3.4e38f;
    if (t < a.S) {
        if (c_f > 0 && t < (f1 ? 1 : Sf)) l = (f1 ? a.fl1[head] : a.fl[(int64_t)t * a.H + head]) + a.oml[0] * ((a.zero_ref ? 0.f : a.ref[head]) - a.shift[0]);
    } else if (t < B) {
        const int k = t - a.S;
        if (c_n > 0 && k < (n1 ? 1 : Sn)) l = n1 ? a.nl1[head] : a.nl[(int64_t)k * a.H + head];
    } else if (t < N) {
        const int p = t - B;
        if (p == a.P - 1 ? c_s > 0 : c_n > 0) l = a.pl[(int64_t)p * a.H + head];
    }
    // Output element t of the first kEarlyChunks passes, asked for now: it arrives while the weights are computed.  A pass of
    // weight 0 may hold anything (a split the scheduler did not use is not written): its value stays out of the sum.
    float early[kEarlyChunks];
    if (t < a.d) {
#pragma unroll
        for (int i = 0; i < kEarlyChunks; i++) {
            const int k = i < N ? i : N - 1;
            if (k < a.S) early[i] = f1 ? __bfloat162float(a.fo16[(int64_t)head * a.d + t]) : a.fo[((int64_t)k * a.H + head) * a.d + t];
            else if (k < B) early[i] = n1 ? __bfloat162float(a.no16[(int64_t)head * a.d + t]) : a.no[((int64_t)(k - a.S) * a.H + head) * a.d + t];
            else early[i] = a.po[((int64_t)(k - B) * a.H + head) * a.d + t];
        }
    }
    if (!(l > -3.0e38f)) l = -3.4e38f;                           // a pass without keys (the attention kernel leaves -inf)
    const float mx = block_max(l, red);
    const float wt = l > -3.0e38f ? expf(l - mx) : 0.f;
    const float tot = block_sum(wt, red);
    w[t] = wt;
    if (head == 0 && t == 0) {
        if (a.zero[0]) *a.zero[0] = 0;
        if (a.zero[1]) *a.zero[1] = 0;
    }
    __syncthreads();
    if (t >= a.d) return;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kEarlyChunks; i++) {
        const float wp = i < N ? w[i] : 0.f;
        if (wp > 0.f) acc += wp * early[i];
    }
    for (int p0 = kEarlyChunks; p0 < N; p0 += 8) {               // more passes: eight loads, then their eight products
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const int k = p0 + i < N ? p0 + i : N - 1;
            if (k < a.S) v[i] = f1 ? __bfloat162float(a.fo16[(int64_t)head * a.d + t]) : a.fo[((int64_t)k * a.H + head) * a.d + t];
            else if (k < B) v[i] = n1 ? __bfloat162float(a.no16[(int64_t)head * a.d + t]) : a.no[((int64_t)(k - a.S) * a.H + head) * a.d + t];
            else v[i] = a.po[((int64_t)(k - B) * a.H + head) * a.d + t];
        }
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const float wp = p0 + i < N ? w[p0 + i] : 0.f;
            if (wp > 0.f) acc += wp * v[i];
        }
    }
    a.out[(int64_t)head * a.d + t] = __float2bfloat16_rn(acc / tot);
}

// One warp per group of rpw consecutive rows; a block is kGemvThreads threads.  A decode step reads every weight once, so the
// product is as fast as the weights can be read: a thread keeps kGemvBatch 16-byte loads in flight (it asks for the next batch
// before it uses the current one), a warp's loads are 512 contiguous bytes, and the rows of a warp are contiguous.  x is staged in
// shared memory as float32 in the order the lanes read it: word 32 k + lane of a chunk is element k of the lane's eight, so the
// 32 lanes of a warp read 32 different banks.
template <int kBatch>
__global__ void gemv_kernel(GemvArgs a) {
    extern __shared__ __align__(16) float xs[];
    const int t = threadIdx.x, lane = t % kWarp;
    const int64_t j0 = ((int64_t)blockIdx.x * (kGemvThreads / kWarp) + t / kWarp) * a.rpw;
    const int rows = j0 >= a.M ? 0 : (a.M - j0 < a.rpw ? (int)(a.M - j0) : a.rpw);
    const int cpr = a.D / 256;                                   // 512-byte chunks per row
    const int total = rows * cpr;
    const int xunits = a.D / 8;
    const uint4* xu = reinterpret_cast<const uint4*>(a.x);
    uint4 xr[kGemvXLoads];
#pragma unroll
    for (int i = 0; i < kGemvXLoads; i++) {
        const int u = t + i * kGemvThreads;
        if (u < xunits) xr[i] = xu[u];
    }
    const uint4* wu = reinterpret_cast<const uint4*>(a.W + j0 * a.D) + lane;
    uint4 cur[kBatch], nxt[kBatch];
#pragma unroll
    for (int i = 0; i < kBatch; i++)
        if (i < total) cur[i] = wu[kWarp * i];
#pragma unroll
    for (int i = 0; i < kGemvXLoads; i++) {
        const int u = t + i * kGemvThreads;                      // unit u: chunk u / 32, lane u % 32
        if (u < xunits) {
            float* d = xs + (u / kWarp) * 256 + u % kWarp;
            d[0] = bf_lo(xr[i].x); d[32] = bf_hi(xr[i].x); d[64] = bf_lo(xr[i].y); d[96] = bf_hi(xr[i].y);
            d[128] = bf_lo(xr[i].z); d[160] = bf_hi(xr[i].z); d[192] = bf_lo(xr[i].w); d[224] = bf_hi(xr[i].w);
        }
    }
    __syncthreads();
    float acc = 0.f;
    int c = 0;                                                   // chunk within the row
    int64_t j = j0;
    for (int c0 = 0; c0 < total; c0 += kBatch) {
#pragma unroll
        for (int i = 0; i < kBatch; i++)
            if (c0 + kBatch + i < total) nxt[i] = wu[kWarp * (c0 + kBatch + i)];
#pragma unroll
        for (int i = 0; i < kBatch; i++) {
            if (c0 + i < total) {
                const float* xp = xs + c * 256 + lane;
                const uint4 w = cur[i];
                // four sums of two products, then their sum: a chain of eight products would make every one wait for the last
                const float s0 = bf_lo(w.x) * xp[0] + bf_hi(w.x) * xp[32], s1 = bf_lo(w.y) * xp[64] + bf_hi(w.y) * xp[96];
                const float s2 = bf_lo(w.z) * xp[128] + bf_hi(w.z) * xp[160], s3 = bf_lo(w.w) * xp[192] + bf_hi(w.w) * xp[224];
                acc += (s0 + s1) + (s2 + s3);
                if (++c == cpr) {
                    acc = reduce_warp(acc);
                    if (lane == 0) a.y[j] = __float2bfloat16_rn(acc);
                    j++; c = 0; acc = 0.f;
                }
            }
        }
#pragma unroll
        for (int i = 0; i < kBatch; i++) cur[i] = nxt[i];
    }
}

__global__ void gate_kernel(GateArgs a) {
    // Blocks walk the rows in chunks of kGateThreads elements per thread group.
    const int64_t i = (int64_t)blockIdx.x * kGateThreads + threadIdx.x;
    const int64_t r = i / a.M, c = i - r * a.M;
    if (r >= a.rows) return;
    const float g = __bfloat162float(a.gu[r * 2 * a.M + c]);
    const float u = __bfloat162float(a.gu[r * 2 * a.M + a.M + c]);
    float act;
    if (a.act == 1) {                                     // PyTorch's GeLU, tanh approximation, in float as its CUDA kernel computes it
        const float kBeta = 0.7978845608028654f, kKappa = 0.044715f;
        act = 0.5f * g * (1.f + tanhf(kBeta * (g + kKappa * g * g * g)));
    } else {
        act = g / (1.f + expf(-g));
    }
    a.out[i] = __float2bfloat16_rn(u * rnd(act));
}

// Row copy from a prefill buffer into slots: blocks walk the rows of an element, each thread copies one 16-byte unit per row chunk.


__global__ void copy_rows_kernel(CopyArgs a) {
    const int e = blockIdx.x / a.blocks_per_elem;
    const int64_t bi = blockIdx.x % a.blocks_per_elem;
    const int64_t first = a.first[e], n = a.n[e];
    if (n <= first) return;
    const int64_t elems = (n - first) * a.row_elems;
    const int64_t per_block = kCopyThreads * 8;                  // 16 bytes per thread, 8 rounds
    const int64_t se = a.src_fixed ? 0 : e;
    for (int round = 0; round < 8; round++) {
        const int64_t i = (bi * per_block + round * kCopyThreads + threadIdx.x) * 8;     // element of this 16-byte unit
        if (i >= elems) return;
        const int64_t row = first + i / a.row_elems, c = i % a.row_elems;
        const int64_t dst_row = a.period ? row % a.period : row;
        const int64_t di = (int64_t)a.slot[e] * a.dst_rows * a.row_elems + dst_row * a.row_elems + c;
        const int64_t si = se * a.src_rows * a.row_elems + row * a.row_elems + c;
        *reinterpret_cast<uint4*>(a.dst + di) = *reinterpret_cast<const uint4*>(a.src + si);
    }
}

}  // namespace lc
