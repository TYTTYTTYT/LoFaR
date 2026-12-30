// Launch arguments of the fused kernels: plain structs shared by the device code (nvcc) and the torch bindings (g++).
#pragma once
#include <cstdint>

#include <cuda_bf16.h>

namespace lc {

constexpr int kWarp = 32;
constexpr int kMaxOut = 12;
constexpr int kMaxCombineWarps = 32;
constexpr int kGateThreads = 256;
constexpr int kCopyThreads = 256;

// One output of the qkv kernel.
struct Out {
    __nv_bfloat16* dst;           // (slots, rows, heads, width)
    int64_t slot_stride;          // elements
    int64_t row_stride;           // elements
    int32_t period;               // row index modulo period (rings); 0: none
    int32_t row_off;              // row index = pos - row_off; -1: always row 0
    int32_t rep;                  // output heads per source head (DPE keys: one copy per query head)
    int32_t plane0;               // first plane kept; > 0 or width < d: compact layout [first halves | second halves | zero pad]
    int32_t width;                // output head width
    const float* cos;             // (rows, planes) or (planes,) if tab_stride == 0; null: no rotation
    const float* sin;
    const float* cos2;            // second table, chosen per plane by mask
    const float* sin2;
    int32_t tab_stride;           // planes between table rows
    int32_t tab2_stride;
    const uint8_t* mask;          // (heads, planes) or (planes,) if mask_stride == 0: 1 = first table, 0 = second
    int32_t mask_stride;
    int32_t src;                  // 0 q, 1 k, 2 v
    int32_t row_max;              // rows at or beyond this index are not written (the sink keys); 0: no limit
    const float* scale;           // (rows,) the output's values, rounded to bf16, times scale[row], rounded again (the LoFaR far
                                  // query times lambda, as the tensor product computes it); null: none
};

struct QkvArgs {
    const __nv_bfloat16* P;       // (rows, (H + 2 Hk) d)
    const int32_t* slot;          // (rows,)
    const int32_t* pos;           // (rows,)
    const float* qscale;          // (rows,) query scale applied after the QK norm and before the rotation, the product rounded to bf16
                                  // (ReRoPE log-n, as its reference scales the bf16 query); null: none
    const __nv_bfloat16* w[2];    // QK norm weights: (d,) head mode, (H d,) whole mode
    int32_t rows, H, Hk, d, n_out;
    int32_t norm;                 // 0 none, 1 per head, 2 over the whole projection
    int32_t norm_single;          // the family that computes in float32 and rounds the result once: RMSNorm (weight * x), not (weight * rounded x),
                                  // and the rotation on float32 tables, not on bf16 tables with every product rounded
    float eps;
    int32_t per_head;             // one block per (row, source, head): few rows, no whole-projection norm
    Out out[kMaxOut];
};

struct CombineArgs {
    __nv_bfloat16* h;             // (rows, D)
    const __nv_bfloat16* y;       // (rows, D) added to h; null: nothing to add
    __nv_bfloat16* x;             // (rows, D) RMSNorm output; null: none
    const __nv_bfloat16* w;       // (D,) norm weight
    const float* w32;             // (D,) the norm weight in float32 instead (Gemma 2: 1 + weight, as its RMSNorm multiplies)
    int32_t rows, D, mode;        // 0: h += y, x = norm(h).  1: h += norm(y)
    int32_t norm_single;
    float eps;
};

struct MergeArgs {
    const __nv_bfloat16* o[4];    // (rows, H, d) per pass
    const float* lse[4];          // (rows, H)
    const int32_t* count[4];      // (rows,) keys of the pass per row; null: every row has keys
    __nv_bfloat16* out;           // (rows, H d)
    int32_t rows, H, d, n;
    int32_t S;                    // query rows per batch element of the attention call: lse is (rows / S, H, S)
    int32_t per_head;             // one block per (row, head) instead of one per (row, 32 heads)
};

constexpr int kSinkThreads = 256;
constexpr int kSinkElems = 16384;      // sinks x head width staged in shared memory (32 KB)

// LoFaR decode row, pivot-only calibration (LOFAR_FUSED_DECODE): the sink pass and the merge of the three passes in one launch.
// The scores of the sink keys give the sink pass's attention output and log-sum-exp and, by their maximum, the sink reference; the
// pivot constant oml (reference - shift) goes on the far pass's lse; then the passes merge as in MergeArgs (near, sink, far).
struct SinkMergeArgs {
    const __nv_bfloat16* q;       // (rows, H, d) the query of the sink pass
    const __nv_bfloat16* K;       // (ns, Hk, d) sink keys
    const __nv_bfloat16* V;       // (ns or more, Hk, d) their values
    const int32_t* count[3];      // (rows,) keys of the near, sink and far pass; 0: the pass has none
    const float* oml;             // (rows,) scale (1 - lambda)
    const float* shift;           // (rows,) delta / scale, taken off the reference
    const __nv_bfloat16* o_n;     // (rows, H, d) near pass
    const float* lse_n;           // (rows, H)
    const __nv_bfloat16* o_f;     // (rows, H, d) far pass, its query already times lambda
    const float* lse_f;           // (rows, H)
    __nv_bfloat16* out;           // (rows, H d)
    int32_t rows, H, Hk, d, ns;
    int32_t zero_ref;             // ablation: the reference is 0
    float scale;
};

constexpr int kEarly = 32;             // passes whose values merge_parts asks for before its sink pass
constexpr int kMaxParts = 255;         // far splits + near splits merge_parts can merge with the sink pass

// LoFaR decode row, pivot-only calibration (LOFAR_FUSED_DECODE, LOFAR_DECODE_PARTS): sink_merge on the far and the near pass
// as their attention kernels leave them before their own combine, the splits of the keys (float32 output and log-sum-exp per
// split).  The sink pass as in SinkMergeArgs; every far split's log-sum-exp gets the pivot constant oml (reference - shift); then
// one merge of all splits and the sink pass, with one rounding, of the merged output.  An attention call that did not split its
// keys, or whose scheduler used one split for this key count, has written its bf16 output and its log-sum-exp instead: both forms
// of a pass are given, and the scheduler's count tells which one holds the result.  One block per query head.
struct MergePartsArgs {
    const __nv_bfloat16* q;       // (H, d) the query of the sink pass
    const __nv_bfloat16* K;       // (ns, Hk, d) sink keys
    const __nv_bfloat16* V;       // (ns or more, Hk, d) their values
    const __nv_bfloat16* fo16;    // (H, d) the far call's output, valid if it ran as one split
    const float* fl1;             // (H,) and its log-sum-exp
    const float* fo;              // (S, H, d) far splits; null: the call cannot split (S = 1)
    const float* fl;              // (S, H)
    const int32_t* fsplit;        // (1,) far splits in use (the attention scheduler's count); null: all S
    const __nv_bfloat16* no16;    // the near call likewise
    const float* nl1;
    const float* no;              // (Sn, H, d)
    const float* nl;              // (Sn, H)
    const int32_t* nsplit;
    const int32_t* count[3];      // (1,) keys of the near, sink and far pass; 0: the pass has none
    const float* oml;             // (1,) scale (1 - lambda)
    const float* shift;           // (1,) delta / scale
    __nv_bfloat16* out;           // (H d)
    int32_t* zero[2];             // words this kernel sets to 0: the attention scheduler's semaphore of the far and of the near
                                  // call, which their skipped combine kernels would have reset; null: none
    int32_t H, Hk, d, ns, S, Sn;
    int32_t zero_ref;             // ablation: the reference is 0
    float scale;
};

constexpr int kPartKeys = 128;         // keys per chunk of near_parts: with the head width, what a block stages (kSinkElems)
constexpr int kMaxGroup = 8;           // query heads per KV head in near_parts
constexpr int kEarlyChunks = 56;       // passes whose values merge_chunks asks for before its reductions

// LoFaR decode row, pivot-only calibration (LOFAR_FUSED_DECODE), the branch beside the far attention call: the recent field
// and the sinks in chunks of kPartKeys keys, one block per (KV head, chunk).  A block stages its keys, then its values, in shared
// memory once for all the query heads of the KV head, and writes each head's attention output over the chunk (float32,
// normalized, not rounded) and its log-sum-exp.  The last chunk holds the sinks, scored by their own query; it also writes the
// largest raw sink score of every head, the sink reference.  No tensor cores and 40 KB of shared memory per block, so the blocks
// run on the SMs the far call occupies; alone the kernel is slower than the attention call it replaces.
struct NearPartsArgs {
    const __nv_bfloat16* q;       // (H, d) the query of the recent field
    const __nv_bfloat16* qs;      // (H, d) the query of the sink pass
    const __nv_bfloat16* Kn;      // (cap, Hk, d) recent keys, rows [0, count) in use; cap = 0: the sink chunk alone
    const __nv_bfloat16* Vn;      // (cap, Hk, d)
    const __nv_bfloat16* Ks;      // (ns, Hk, d) sink keys
    const __nv_bfloat16* Vs;      // (ns or more, Hk, d) their values
    const int32_t* count_n;       // (1,) recent keys in use
    const int32_t* count_s;       // (1,) sinks in use
    float* po;                    // (chunks + 1, H, d)
    float* pl;                    // (chunks + 1, H); a chunk without keys: -3.4e38
    float* ref;                   // (H,)
    int32_t H, Hk, d, ns, cap, chunks;      // chunks = ceil(cap / kPartKeys) recent chunks
    float scale;
};

// The merge behind the two branches: the far call's splits (or its bf16 output, as in MergePartsArgs), the recent call's if the
// recent field ran as an attention call, and the chunks of near_parts (the recent field if it did not, the sinks last).  The far
// log-sum-exp gets the pivot constant oml (reference - shift); passes without keys drop out; one rounding, of the merged output.
// One block per query head.
struct MergeChunksArgs {
    const __nv_bfloat16* fo16;    // (H, d) the far call's output, valid if it ran as one split
    const float* fl1;             // (H,) and its log-sum-exp
    const float* fo;              // (S, H, d) far splits; null: the call cannot split (S = 1)
    const float* fl;              // (S, H)
    const int32_t* fsplit;        // (1,) far splits in use (the attention scheduler's count); null: all S
    const __nv_bfloat16* no16;    // the recent call likewise; null: no recent call (Sn = 0), the chunks hold the recent field
    const float* nl1;
    const float* no;              // (Sn, H, d)
    const float* nl;              // (Sn, H)
    const int32_t* nsplit;
    const float* po;              // (P, H, d) chunks of near_parts, the sink chunk last
    const float* pl;              // (P, H)
    const float* ref;             // (H,)
    const int32_t* count[3];      // (1,) keys of the near, sink and far pass
    const float* oml;             // (1,) scale (1 - lambda)
    const float* shift;           // (1,) delta / scale
    __nv_bfloat16* out;           // (H d)
    int32_t* zero[2];             // the scheduler semaphores of the far and the recent call, reset here; null: none
    int32_t H, d, S, Sn, P;
    int32_t zero_ref;             // ablation: the reference is 0
};

constexpr int kGemvThreads = 256;
constexpr int kGemvXLoads = 8;         // 16-byte loads of x per thread: D up to 8 * 256 * 8 = 16384

// A matrix-vector product of a decode row: y = W x.  W (M, D) bf16, one output per row (the layout of nn.Linear), x (D,) bf16.
// A warp streams its rows 512 bytes at a time against x in shared memory and sums in float32, with one rounding per output.
struct GemvArgs {
    const __nv_bfloat16* W;       // (M, D), D a multiple of 256
    const __nv_bfloat16* x;       // (D,)
    __nv_bfloat16* y;             // (M,)
    int32_t M, D;
    int32_t rpw;                  // rows per warp
    int32_t batch;                // 16-byte loads of the weights a thread keeps in flight: 4, 8 or 16
};

struct CopyArgs {
    __nv_bfloat16* dst;           // (slots, cap, Hk, width)
    const __nv_bfloat16* src;     // (k, S, Hk, width)
    const int32_t* slot;          // (k,) destination slot of each source element
    const int32_t* n;             // (k,) rows end here
    const int32_t* first;         // (k,) rows start here
    int64_t row_elems;            // elements per row
    int64_t src_rows, dst_rows;   // rows per slot of source and destination
    int32_t k, period;            // period > 0: destination row = source row mod period, keeping the last `period` rows
    int32_t blocks_per_elem;      // grid: k x blocks_per_elem
    int32_t src_fixed;            // 1: every element copies source element 0 (a shared prefix)
};

struct GateArgs {
    const __nv_bfloat16* gu;      // (rows, 2 M): gate | up
    __nv_bfloat16* out;           // (rows, M)
    int64_t rows, M;
    int32_t act;                  // 0: SiLU.  1: GELU, tanh approximation (Gemma 2's gelu_pytorch_tanh)
};

}  // namespace lc

// Launchers, defined in fused_launch.cu: each launches one kernel on the given stream.
extern "C" {
int lc_qkv(const lc::QkvArgs* a, void* stream);
int lc_combine(const lc::CombineArgs* a, void* stream);
int lc_merge(const lc::MergeArgs* a, void* stream);
int lc_sink_merge(const lc::SinkMergeArgs* a, void* stream);
int lc_merge_parts(const lc::MergePartsArgs* a, void* stream);
int lc_near_parts(const lc::NearPartsArgs* a, void* stream);
int lc_merge_chunks(const lc::MergeChunksArgs* a, void* stream);
int lc_gate(const lc::GateArgs* a, void* stream);
int lc_gemv(const lc::GemvArgs* a, void* stream);
int lc_copy_rows(const lc::CopyArgs* a, void* stream);
const char* lc_error(int code);
}
