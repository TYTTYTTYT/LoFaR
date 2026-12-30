// Torch bindings of the fused kernels (ops under torch.ops.lc).  Each op launches on the current stream, so it is capturable
// by torch.cuda.graph; outputs are written in place into caller-owned tensors.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <Python.h>
#include "fused_args.h"

namespace {
using Bf = __nv_bfloat16;
Bf* bf(const at::Tensor& t) { return reinterpret_cast<Bf*>(t.data_ptr()); }

void* current_stream() { return at::cuda::getCurrentCUDAStream().stream(); }
void check(int rc) { TORCH_CHECK(rc == 0, "kernel launch failed: ", lc_error(rc)); }

void qkv(const at::Tensor& P, const at::Tensor& slot, const at::Tensor& pos, const std::optional<at::Tensor>& qw, const std::optional<at::Tensor>& kw,
         int64_t H, int64_t Hk, int64_t d, int64_t norm, int64_t norm_single, double eps, at::TensorList dst, c10::List<std::optional<at::Tensor>> cos,
         c10::List<std::optional<at::Tensor>> sin, c10::List<std::optional<at::Tensor>> cos2, c10::List<std::optional<at::Tensor>> sin2,
         c10::List<std::optional<at::Tensor>> mask, at::IntArrayRef cfg, const std::optional<at::Tensor>& qscale, const std::optional<at::Tensor>& oscale,
         int64_t oscale_out) {
    // oscale (rows,) float32 on output oscale_out: its values, rounded, times the row's scale, rounded again (Out.scale).
    // cfg per output: src, period, row_off, rep, plane0, row_max
    lc::QkvArgs a{};
    a.P = bf(P);
    a.slot = slot.data_ptr<int32_t>();
    a.pos = pos.data_ptr<int32_t>();
    if (qscale) {
        TORCH_CHECK(qscale->scalar_type() == at::kFloat && qscale->is_contiguous() && qscale->numel() == P.size(0), "qscale: (rows,) float32");
        a.qscale = qscale->data_ptr<float>();
    }
    a.w[0] = qw ? bf(*qw) : nullptr;
    a.w[1] = kw ? bf(*kw) : nullptr;
    a.rows = P.size(0); a.H = H; a.Hk = Hk; a.d = d; a.norm = norm; a.norm_single = norm_single; a.eps = eps;
    a.n_out = dst.size();
    TORCH_CHECK(a.n_out <= lc::kMaxOut && (int64_t)cfg.size() == 6 * a.n_out);
    TORCH_CHECK(d % (2 * lc::kWarp) == 0, "head dim must be a multiple of 64");
    TORCH_CHECK(P.size(1) == (H + 2 * Hk) * d);
    TORCH_CHECK(norm != 2 || H <= 32, "whole-projection norm needs at most 32 heads in a block");
    for (int o = 0; o < a.n_out; o++) {
        const at::Tensor& t = dst[o];
        lc::Out& u = a.out[o];
        u.dst = bf(t);
        u.width = t.size(3);
        u.slot_stride = t.size(1) * t.size(2) * t.size(3);
        u.row_stride = t.size(2) * t.size(3);
        u.src = cfg[6 * o]; u.period = cfg[6 * o + 1]; u.row_off = cfg[6 * o + 2]; u.rep = cfg[6 * o + 3]; u.plane0 = cfg[6 * o + 4]; u.row_max = cfg[6 * o + 5];
        TORCH_CHECK((u.plane0 == 0 && u.width == d) || (u.plane0 <= d / 2 && 2 * (d / 2 - u.plane0) <= u.width), "compact layout: planes from ", u.plane0, " do not fit width ", u.width);
        std::optional<at::Tensor> c = cos[o], s = sin[o], c2 = cos2[o], s2 = sin2[o], m = mask[o];
        if (c) { u.cos = c->data_ptr<float>(); u.sin = s->data_ptr<float>(); u.tab_stride = c->dim() == 2 ? c->size(1) : 0; }
        if (c2) { u.cos2 = c2->data_ptr<float>(); u.sin2 = s2->data_ptr<float>(); u.tab2_stride = c2->dim() == 2 ? c2->size(1) : 0; }
        if (m) { u.mask = m->data_ptr<uint8_t>(); u.mask_stride = m->dim() == 2 ? m->size(1) : 0; }
    }
    if (oscale) {
        TORCH_CHECK(oscale->scalar_type() == at::kFloat && oscale->is_contiguous() && oscale->numel() == P.size(0) && oscale_out >= 0 && oscale_out < a.n_out,
                    "oscale: (rows,) float32 on an output");
        a.out[oscale_out].scale = oscale->data_ptr<float>();
    }
    a.per_head = a.rows <= 4 && (norm != 2 || (d == 128 && H <= lc::kWarp));    // the whole-projection norm: see qkv_kernel
    TORCH_CHECK(!oscale || a.per_head, "oscale: decode rows (at most 4); with the whole-projection norm head width 128 and at most 32 heads");                       // the same arithmetic per (row, source, head) either way
    check(lc_qkv(&a, current_stream()));
}

void combine(const at::Tensor& h, const std::optional<at::Tensor>& y, const std::optional<at::Tensor>& x, const std::optional<at::Tensor>& w, int64_t mode, int64_t norm_single, double eps) {
    lc::CombineArgs a{};
    a.h = bf(h); a.y = y ? bf(*y) : nullptr; a.x = x ? bf(*x) : nullptr;
    a.w = w && w->scalar_type() != at::kFloat ? bf(*w) : nullptr;
    if (w && w->scalar_type() == at::kFloat) {
        TORCH_CHECK(w->is_contiguous() && w->numel() == h.size(1), "combine: float32 norm weight (D,)");
        a.w32 = w->data_ptr<float>();
    }
    a.rows = h.size(0); a.D = h.size(1); a.mode = mode; a.norm_single = norm_single; a.eps = eps;
    TORCH_CHECK(a.D % 16 == 0 && a.D <= 16 * lc::kWarp * lc::kMaxCombineWarps, "combine needs D a multiple of 16, at most 16384");
    check(lc_combine(&a, current_stream()));
}

void merge(at::TensorList o, at::TensorList lse, c10::List<std::optional<at::Tensor>> count, const at::Tensor& out, int64_t H, int64_t d, int64_t S) {
    lc::MergeArgs a{};
    a.n = o.size();
    TORCH_CHECK(a.n >= 1 && a.n <= 4);
    for (int p = 0; p < a.n; p++) {
        a.o[p] = bf(o[p]);
        a.lse[p] = lse[p].data_ptr<float>();
        std::optional<at::Tensor> c = count[p];
        a.count[p] = c ? c->data_ptr<int32_t>() : nullptr;
    }
    a.out = bf(out); a.rows = out.size(0); a.H = H; a.d = d; a.S = S;
    a.per_head = a.rows <= 4;                                  // the same arithmetic per (row, head) either way
    check(lc_merge(&a, current_stream()));
}

void sink_merge(const at::Tensor& q, const at::Tensor& K, const at::Tensor& V, at::TensorList count, const at::Tensor& oml, const at::Tensor& shift,
                const at::Tensor& o_n, const at::Tensor& lse_n, const at::Tensor& o_f, const at::Tensor& lse_f, const at::Tensor& out,
                int64_t H, int64_t Hk, int64_t d, int64_t ns, double scale, bool zero_ref) {
    // q, o_n, o_f (rows, H, d); K (ns, Hk, d); V (>= ns, Hk, d); count: near, sink, far (rows,) int32; oml, shift (rows,) float32;
    // lse_n, lse_f (rows, H) float32; out (rows, H d).  Leading dimensions of size 1 are ignored: only the element counts are checked.
    lc::SinkMergeArgs a{};
    TORCH_CHECK(count.size() == 3);
    const int64_t rows = count[0].numel();
    a.rows = rows; a.H = H; a.Hk = Hk; a.d = d; a.ns = ns; a.scale = scale; a.zero_ref = zero_ref;
    TORCH_CHECK(ns >= 1 && ns <= lc::kSinkThreads && d <= lc::kSinkThreads && ns * d <= lc::kSinkElems && d % 8 == 0 && H % Hk == 0,
                "sink_merge: at most 256 sinks, head width 256, sinks x head width 16384");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(K.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(V.data_ptr()) % 16 == 0, "sink_merge: K and V aligned to 16 bytes");
    for (const at::Tensor* t : {&q, &K, &V, &o_n, &o_f, &out})
        TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "sink_merge: contiguous bf16 tensors");
    for (const at::Tensor* t : {&oml, &shift, &lse_n, &lse_f})
        TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(), "sink_merge: contiguous float32 tensors");
    for (int p = 0; p < 3; p++) {
        TORCH_CHECK(count[p].scalar_type() == at::kInt && count[p].is_contiguous() && count[p].numel() == rows);
        a.count[p] = count[p].data_ptr<int32_t>();
    }
    TORCH_CHECK(q.numel() == rows * H * d && o_n.numel() == rows * H * d && o_f.numel() == rows * H * d && out.numel() == rows * H * d);
    TORCH_CHECK(K.numel() == ns * Hk * d && V.numel() >= ns * Hk * d && oml.numel() == rows && shift.numel() == rows && lse_n.numel() == rows * H && lse_f.numel() == rows * H);
    a.q = bf(q); a.K = bf(K); a.V = bf(V); a.oml = oml.data_ptr<float>(); a.shift = shift.data_ptr<float>();
    a.o_n = bf(o_n); a.lse_n = lse_n.data_ptr<float>(); a.o_f = bf(o_f); a.lse_f = lse_f.data_ptr<float>(); a.out = bf(out);
    check(lc_sink_merge(&a, current_stream()));
}

void merge_parts(const at::Tensor& q, const at::Tensor& K, const at::Tensor& V,
                 const at::Tensor& fo16, const at::Tensor& fl1, const std::optional<at::Tensor>& fo, const std::optional<at::Tensor>& fl,
                 const std::optional<at::Tensor>& fmeta,
                 const at::Tensor& no16, const at::Tensor& nl1, const std::optional<at::Tensor>& no, const std::optional<at::Tensor>& nl,
                 const std::optional<at::Tensor>& nmeta,
                 at::TensorList count, const at::Tensor& oml, const at::Tensor& shift, const at::Tensor& out,
                 int64_t H, int64_t Hk, int64_t d, int64_t ns, double scale, bool zero_ref) {
    // q (H, d); K (ns, Hk, d); V (>= ns, Hk, d): the sink pass, as in sink_merge.  The far call: fo16 (H, d) bf16 and fl1 (H,) float32,
    // its output and log-sum-exp; fo (S, H, d) and fl (S, H) float32, its splits, or None if it cannot split; fmeta, the attention
    // scheduler's metadata of the call (int32: the first word is the number of splits in use, the last the semaphore this kernel
    // resets), or None.  The near call likewise.  count: near, sink, far (1,) int32; oml, shift (1,) float32; out (H d) bf16.  One row.
    lc::MergePartsArgs a{};
    a.H = H; a.Hk = Hk; a.d = d; a.ns = ns; a.scale = scale; a.zero_ref = zero_ref;
    TORCH_CHECK(count.size() == 3);
    TORCH_CHECK(ns >= 1 && ns <= lc::kSinkThreads && d <= lc::kSinkThreads && ns * d <= lc::kSinkElems && d % 8 == 0 && H % Hk == 0,
                "merge_parts: at most 256 sinks, head width 256, sinks x head width 16384");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(K.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(V.data_ptr()) % 16 == 0, "merge_parts: K and V aligned to 16 bytes");
    for (const at::Tensor* t : {&q, &K, &V, &out, &fo16, &no16})
        TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "merge_parts: contiguous bf16 tensors");
    for (const at::Tensor* t : {&fl1, &nl1, &oml, &shift})
        TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(), "merge_parts: contiguous float32 tensors");
    for (int p = 0; p < 3; p++) {
        TORCH_CHECK(count[p].scalar_type() == at::kInt && count[p].numel() == 1, "merge_parts: one row, int32 counts");
        a.count[p] = count[p].data_ptr<int32_t>();
    }
    TORCH_CHECK(q.numel() == H * d && out.numel() == H * d && K.numel() == ns * Hk * d && V.numel() >= ns * Hk * d && oml.numel() == 1 && shift.numel() == 1);
    TORCH_CHECK(fo16.numel() == H * d && no16.numel() == H * d && fl1.numel() == H && nl1.numel() == H);
    auto pass = [&](const std::optional<at::Tensor>& o, const std::optional<at::Tensor>& l, const std::optional<at::Tensor>& m,
                    const float*& o32, const float*& l32, const int32_t*& split, int32_t*& zero) -> int32_t {
        int64_t S = 1;
        if (o.has_value()) {
            TORCH_CHECK(l.has_value() && l->scalar_type() == at::kFloat && l->is_contiguous() && l->numel() % H == 0);
            S = l->numel() / H;
            TORCH_CHECK(o->scalar_type() == at::kFloat && o->is_contiguous() && o->numel() == S * H * d, "merge_parts: splits (S, H, d) float32");
            o32 = o->data_ptr<float>(); l32 = l->data_ptr<float>();
        }
        if (m.has_value()) {
            TORCH_CHECK(m->scalar_type() == at::kInt && m->is_contiguous() && m->numel() >= 2);
            split = o.has_value() ? m->data_ptr<int32_t>() : nullptr;
            zero = m->data_ptr<int32_t>() + m->numel() - 1;
        }
        return S;
    };
    a.S = pass(fo, fl, fmeta, a.fo, a.fl, a.fsplit, a.zero[0]);
    a.Sn = pass(no, nl, nmeta, a.no, a.nl, a.nsplit, a.zero[1]);
    TORCH_CHECK(a.S + a.Sn <= lc::kMaxParts, "merge_parts: at most 255 splits");
    a.q = bf(q); a.K = bf(K); a.V = bf(V); a.fo16 = bf(fo16); a.no16 = bf(no16); a.fl1 = fl1.data_ptr<float>(); a.nl1 = nl1.data_ptr<float>();
    a.oml = oml.data_ptr<float>(); a.shift = shift.data_ptr<float>(); a.out = bf(out);
    check(lc_merge_parts(&a, current_stream()));
}

void near_parts(const at::Tensor& q, const at::Tensor& qs, const at::Tensor& Kn, const at::Tensor& Vn, const at::Tensor& Ks, const at::Tensor& Vs,
                const at::Tensor& count_n, const at::Tensor& count_s, const at::Tensor& po, const at::Tensor& pl, const at::Tensor& ref,
                int64_t H, int64_t Hk, int64_t d, int64_t ns, double scale) {
    // q, qs (H, d); Kn, Vn (cap, Hk, d); Ks (ns, Hk, d); Vs (>= ns, Hk, d); count_n, count_s (1,) int32;
    // po (chunks + 1, H, d), pl (chunks + 1, H), ref (H,) float32.  Leading dimensions of size 1 are ignored.
    lc::NearPartsArgs a{};
    a.H = H; a.Hk = Hk; a.d = d; a.ns = ns; a.scale = scale;
    TORCH_CHECK(H % Hk == 0 && H / Hk <= lc::kMaxGroup && d % 8 == 0 && d * lc::kPartKeys <= lc::kSinkElems && ns >= 1 && ns <= lc::kPartKeys,
                "near_parts: at most 8 query heads per KV head, head width 128, 128 sinks");
    TORCH_CHECK(Kn.numel() % (Hk * d) == 0 && Vn.numel() == Kn.numel());
    a.cap = Kn.numel() / (Hk * d);
    a.chunks = (a.cap + lc::kPartKeys - 1) / lc::kPartKeys;
    for (const at::Tensor* t : {&q, &qs, &Kn, &Vn, &Ks, &Vs}) {
        TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "near_parts: contiguous bf16 tensors");
        TORCH_CHECK(t->numel() == 0 || reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "near_parts: tensors aligned to 16 bytes");
    }
    for (const at::Tensor* t : {&po, &pl, &ref})
        TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(), "near_parts: contiguous float32 outputs");
    for (const at::Tensor* t : {&count_n, &count_s})
        TORCH_CHECK(t->scalar_type() == at::kInt && t->numel() == 1, "near_parts: one row, int32 counts");
    TORCH_CHECK(q.numel() == H * d && qs.numel() == H * d && Ks.numel() == ns * Hk * d && Vs.numel() >= ns * Hk * d);
    TORCH_CHECK(po.numel() == (a.chunks + 1) * H * d && pl.numel() == (a.chunks + 1) * H && ref.numel() == H);
    a.q = bf(q); a.qs = bf(qs); a.Kn = bf(Kn); a.Vn = bf(Vn); a.Ks = bf(Ks); a.Vs = bf(Vs);
    a.count_n = count_n.data_ptr<int32_t>(); a.count_s = count_s.data_ptr<int32_t>();
    a.po = po.data_ptr<float>(); a.pl = pl.data_ptr<float>(); a.ref = ref.data_ptr<float>();
    check(lc_near_parts(&a, current_stream()));
}

void merge_chunks(const at::Tensor& fo16, const at::Tensor& fl1, const std::optional<at::Tensor>& fo, const std::optional<at::Tensor>& fl,
                  const std::optional<at::Tensor>& fmeta,
                  const std::optional<at::Tensor>& no16, const std::optional<at::Tensor>& nl1, const std::optional<at::Tensor>& no,
                  const std::optional<at::Tensor>& nl, const std::optional<at::Tensor>& nmeta,
                  const at::Tensor& po, const at::Tensor& pl, const at::Tensor& ref,
                  at::TensorList count, const at::Tensor& oml, const at::Tensor& shift, const at::Tensor& out, int64_t H, int64_t d, bool zero_ref) {
    // The far call as in merge_parts (fo16, fl1: its output and log-sum-exp; fo, fl: its splits or None; fmeta: its scheduler's
    // metadata or None).  The recent call likewise, or no16 = None if the chunks hold the recent field.  po (P, H, d), pl (P, H),
    // ref (H,) from near_parts, the sink chunk last; count: near, sink, far (1,) int32; oml, shift (1,) float32; out (H d) bf16.
    lc::MergeChunksArgs a{};
    a.H = H; a.d = d; a.zero_ref = zero_ref;
    TORCH_CHECK(count.size() == 3 && d <= lc::kSinkThreads);
    for (int p = 0; p < 3; p++) {
        TORCH_CHECK(count[p].scalar_type() == at::kInt && count[p].numel() == 1, "merge_chunks: one row, int32 counts");
        a.count[p] = count[p].data_ptr<int32_t>();
    }
    for (const at::Tensor* t : {&po, &pl, &ref, &oml, &shift})
        TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(), "merge_chunks: contiguous float32 tensors");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.numel() == H * d);
    TORCH_CHECK(pl.numel() % H == 0 && ref.numel() == H && oml.numel() == 1 && shift.numel() == 1);
    a.P = pl.numel() / H;
    TORCH_CHECK(a.P >= 1 && po.numel() == a.P * H * d);
    auto call = [&](const at::Tensor& o16, const at::Tensor& l1, const std::optional<at::Tensor>& o, const std::optional<at::Tensor>& l,
                    const std::optional<at::Tensor>& m, const __nv_bfloat16*& p16, const float*& pl1, const float*& o32, const float*& l32,
                    const int32_t*& split, int32_t*& zero) -> int32_t {
        TORCH_CHECK(o16.scalar_type() == at::kBFloat16 && o16.is_contiguous() && o16.numel() == H * d, "merge_chunks: a call's output (H, d) bf16");
        TORCH_CHECK(l1.scalar_type() == at::kFloat && l1.is_contiguous() && l1.numel() == H);
        p16 = bf(o16); pl1 = l1.data_ptr<float>();
        int64_t S = 1;
        if (o.has_value()) {
            TORCH_CHECK(l.has_value() && l->scalar_type() == at::kFloat && l->is_contiguous() && l->numel() % H == 0);
            S = l->numel() / H;
            TORCH_CHECK(o->scalar_type() == at::kFloat && o->is_contiguous() && o->numel() == S * H * d, "merge_chunks: splits (S, H, d) float32");
            o32 = o->data_ptr<float>(); l32 = l->data_ptr<float>();
        }
        if (m.has_value()) {
            TORCH_CHECK(m->scalar_type() == at::kInt && m->is_contiguous() && m->numel() >= 2);
            split = o.has_value() ? m->data_ptr<int32_t>() : nullptr;
            zero = m->data_ptr<int32_t>() + m->numel() - 1;
        }
        return S;
    };
    a.S = call(fo16, fl1, fo, fl, fmeta, a.fo16, a.fl1, a.fo, a.fl, a.fsplit, a.zero[0]);
    if (no16.has_value()) {
        TORCH_CHECK(nl1.has_value());
        a.Sn = call(*no16, *nl1, no, nl, nmeta, a.no16, a.nl1, a.no, a.nl, a.nsplit, a.zero[1]);
    }
    TORCH_CHECK(a.S + a.Sn + a.P <= lc::kSinkThreads, "merge_chunks: at most 256 passes");
    a.po = po.data_ptr<float>(); a.pl = pl.data_ptr<float>(); a.ref = ref.data_ptr<float>();
    a.oml = oml.data_ptr<float>(); a.shift = shift.data_ptr<float>(); a.out = bf(out);
    check(lc_merge_chunks(&a, current_stream()));
}

void gemv(const at::Tensor& W, const at::Tensor& x, const at::Tensor& y, int64_t blocks, int64_t batch) {
    // W (M, D), x (D,) or (1, D), y (M,) or (1, M), bf16; blocks: about how many blocks the rows are spread over.
    lc::GemvArgs a{};
    TORCH_CHECK(W.dim() == 2 && W.scalar_type() == at::kBFloat16 && x.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16);
    TORCH_CHECK(W.is_contiguous() && x.is_contiguous() && y.is_contiguous());
    a.M = W.size(0); a.D = W.size(1);
    TORCH_CHECK(x.numel() == a.D && y.numel() == a.M && a.D % 256 == 0 && a.D <= lc::kGemvXLoads * lc::kGemvThreads * 8,
                "gemv: a row of W is a multiple of 256 elements, at most 16384");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(W.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "gemv: W and x aligned to 16 bytes");
    const int64_t warps = std::max<int64_t>(1, blocks) * (lc::kGemvThreads / lc::kWarp);
    a.rpw = std::max<int64_t>(1, (a.M + warps - 1) / warps);
    a.W = bf(W); a.x = bf(x); a.y = bf(y); a.batch = batch;
    check(lc_gemv(&a, current_stream()));
}

void gate(const at::Tensor& gu, const at::Tensor& out, int64_t act) {
    lc::GateArgs a{};
    a.gu = bf(gu); a.out = bf(out); a.rows = out.size(0); a.M = out.size(1); a.act = (int32_t)act;
    TORCH_CHECK(act == 0 || act == 1, "gate: act 0 (SiLU) or 1 (GeLU tanh)");
    check(lc_gate(&a, current_stream()));
}
void copy_rows(const at::Tensor& src, const at::Tensor& dst, const at::Tensor& slot, const at::Tensor& first, const at::Tensor& n, int64_t max_rows, int64_t period, bool src_fixed) {
    // src (k, S, Hk, w), dst (slots, cap, Hk, w), rows [first[e], n[e]) of element e into slot[e]; max_rows >= n[e] - first[e].
    // The tensors must be contiguous; a row is a multiple of 16 bytes (head dims here are multiples of 8).
    lc::CopyArgs a{};
    a.src = bf(src); a.dst = bf(dst); a.slot = slot.data_ptr<int32_t>(); a.first = first.data_ptr<int32_t>(); a.n = n.data_ptr<int32_t>();
    a.row_elems = src.size(2) * src.size(3);
    TORCH_CHECK(a.row_elems % 8 == 0 && dst.size(2) * dst.size(3) == a.row_elems);
    a.src_rows = src.size(1); a.dst_rows = dst.size(1); a.k = slot.size(0); a.period = period; a.src_fixed = src_fixed;
    const int64_t per_block = lc::kCopyThreads * 8 * 8;
    a.blocks_per_elem = (max_rows * a.row_elems + per_block - 1) / per_block;
    if (a.blocks_per_elem == 0) return;
    check(lc_copy_rows(&a, current_stream()));
}
}  // namespace

TORCH_LIBRARY(lc, m) {
    m.def("qkv(Tensor P, Tensor slot, Tensor pos, Tensor? qw, Tensor? kw, int H, int Hk, int d, int norm, int norm_single, float eps, "
          "Tensor[] dst, Tensor?[] cos, Tensor?[] sin, Tensor?[] cos2, Tensor?[] sin2, Tensor?[] mask, int[] cfg, Tensor? qscale=None, Tensor? oscale=None, "
          "int oscale_out=-1) -> ()", &qkv);
    m.def("combine", &combine);
    m.def("merge", &merge);
    m.def("sink_merge", &sink_merge);
    m.def("merge_parts", &merge_parts);
    m.def("near_parts", &near_parts);
    m.def("merge_chunks", &merge_chunks);
    m.def("gate(Tensor gu, Tensor out, int act=0) -> ()", &gate);
    m.def("gemv", &gemv);
    m.def("copy_rows", &copy_rows);
}

extern "C" PyObject* PyInit__fused(void) {
    static struct PyModuleDef def = {PyModuleDef_HEAD_INIT, "_fused", NULL, -1, NULL};
    return PyModule_Create(&def);
}
