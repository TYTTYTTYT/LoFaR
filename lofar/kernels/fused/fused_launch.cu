// Launchers of the fused kernels.  Compiled by nvcc without torch headers; the bindings in fused_ops.cpp call them.
#include "fused.cuh"

template <int kBatch>
static int gemv_launch(const lc::GemvArgs* a, void* stream) {
    // Shared memory holds x as float32: more than the default 48 KB for D > 12000.  The attribute is a property of the kernel on one
    // device, so it is set per device (a model spread over GPUs launches this kernel on each of them).
    static int attr[64] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    const int smem = a->D * 4;
    if (dev < 0 || dev >= 64) return cudaErrorInvalidDevice;
    if (smem > attr[dev]) {
        cudaError_t e = cudaFuncSetAttribute(lc::gemv_kernel<kBatch>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return e;
        attr[dev] = smem;
    }
    const int per_block = (lc::kGemvThreads / lc::kWarp) * a->rpw;
    lc::gemv_kernel<kBatch><<<dim3((a->M + per_block - 1) / per_block), dim3(lc::kGemvThreads), smem, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}

extern "C" {
int lc_qkv(const lc::QkvArgs* a, void* stream) {
    if (a->per_head) {
        lc::qkv_kernel<true><<<dim3(a->rows * a->n_out * a->H), dim3(lc::kWarp), 0, (cudaStream_t)stream>>>(*a);
        return cudaPeekAtLastError();
    }
    lc::qkv_kernel<false><<<dim3(a->rows * 3 * ((a->H + lc::kWarp - 1) / lc::kWarp)), dim3(1024), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_combine(const lc::CombineArgs* a, void* stream) {
    lc::combine_kernel<<<dim3(a->rows), dim3((a->D / 16 + lc::kWarp - 1) / lc::kWarp * lc::kWarp), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_merge(const lc::MergeArgs* a, void* stream) {
    if (a->per_head) {
        lc::merge_kernel<<<dim3(a->rows * a->H), dim3(lc::kWarp), 0, (cudaStream_t)stream>>>(*a);
        return cudaPeekAtLastError();
    }
    const int G = (a->H + lc::kWarp - 1) / lc::kWarp;
    lc::merge_kernel<<<dim3(a->rows * G), dim3((a->H < lc::kWarp ? a->H : lc::kWarp) * lc::kWarp), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_sink_merge(const lc::SinkMergeArgs* a, void* stream) {
    lc::sink_merge_kernel<<<dim3(a->rows * a->H), dim3(lc::kSinkThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_merge_parts(const lc::MergePartsArgs* a, void* stream) {
    lc::merge_parts_kernel<<<dim3(a->H), dim3(lc::kSinkThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_near_parts(const lc::NearPartsArgs* a, void* stream) {
    lc::near_parts_kernel<<<dim3(a->Hk * (a->chunks + 1)), dim3(lc::kSinkThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_merge_chunks(const lc::MergeChunksArgs* a, void* stream) {
    lc::merge_chunks_kernel<<<dim3(a->H), dim3(lc::kSinkThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_gemv(const lc::GemvArgs* a, void* stream) {
    return a->batch == 4 ? gemv_launch<4>(a, stream) : a->batch == 16 ? gemv_launch<16>(a, stream) : gemv_launch<8>(a, stream);
}
int lc_gate(const lc::GateArgs* a, void* stream) {
    const int64_t blocks = (a->rows * a->M + lc::kGateThreads - 1) / lc::kGateThreads;
    lc::gate_kernel<<<dim3((unsigned)blocks), dim3(lc::kGateThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
int lc_copy_rows(const lc::CopyArgs* a, void* stream) {
    lc::copy_rows_kernel<<<dim3(a->k * a->blocks_per_elem), dim3(lc::kCopyThreads), 0, (cudaStream_t)stream>>>(*a);
    return cudaPeekAtLastError();
}
const char* lc_error(int code) { return cudaGetErrorString((cudaError_t)code); }
}
