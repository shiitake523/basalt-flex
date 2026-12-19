#include <vector>
// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/warm_gate.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <tuple>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}



// ---------------------------------------------------------------- thin products
// Y[T, N] = X[T, K] . W[N, K]^T for N <= kThinMaxN (a GDN gate pair, a router, a one-row gate): one kernel of our own
// instead of cuBLAS, whose first launch of each shape's kernel costs milliseconds of host heuristics and a lazy module
// load inside the first prompt.  A block takes 64 tokens x 32 rows of W over the whole K in steps of 64 (cp.async, three
// stages), each warp 16 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros.
// The sum order depends on nothing but K, so every card gives the same bits.
constexpr int TH_BM = 64, TH_BN = 32, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                     "{%0,%1,%2,%3};\n"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    float acc[4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else asm volatile("cp.async.commit_group;\n" ::);
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(TH_ST - 2));
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else asm volatile("cp.async.commit_group;\n" ::);
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[4], b[2][4];
            th_ldsm4(a, a_s + th_at(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) th_mma<F16>(acc[nt], a, b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
        const int64_t t = t0 + warp * 16 + rh * 8 + g;
        if (t >= T) continue;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int n = n0 + nt * 8 + 2 * q + e;
                if (n >= N) continue;
                float* y = Y + t * ldy + n;
                *y = beta != 0.0f ? *y + acc[nt][rh * 2 + e] : acc[nt][rh * 2 + e];
            }
    }
}
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    // The prompt path's kernel files, and cuBLAS's products at the prompt's shapes, now, on zeroed memory of its own:
    // each loads its kernels on the first launch (milliseconds to tens of milliseconds each, cuBLAS's heuristics too),
    // which would otherwise stall the first prompt.  The thin products (N <= 256) are our own kernel; cuBLAS keeps the
    // FP16 native projections and the PLE block's key and value products (BF16, at the chunk sizes of the list below).
    warm_prompt_kernels();
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    // The PLE products run over sub-batches of a long chunk (up to the whole chunk), and cuBLAS picks a different kernel
    // for a long M than for a short one: each distinct kernel loads on its first launch (about ten milliseconds the first
    // long one).  Warm a short and the long sizes a prompt chunk reaches; the long ones when the card has the room.
    const int64_t T16 = 256, N16 = 8192, K16 = 2048, E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    std::vector<int64_t> warm_t = {4096};
    for (const int64_t t : {16384, 32768}) {
        const size_t need = (size_t) t * std::max(HD, E) * 4 + (size_t) t * std::max(K16, E) * 2 + (size_t) std::max(N16 * K16, HD * E) * 2 + (96u << 20);
        if (free_b > need + (4ull << 30)) warm_t.push_back(t);   // leave the card's other users their room
    }
    const int64_t kWarmMax = warm_t.back();
    const size_t wb = (size_t) std::max(N16 * K16, HD * E) * 2, xb = (size_t) kWarmMax * std::max(K16, E) * 2,
                 yb = (size_t) kWarmMax * std::max(N16, HD) * 4, wsb = 32u << 20;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, wb + xb + yb + wsb) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;   // no room for the warm-up: the first prompt pays the loads
    }
    cublasHandle_t h = g_prepared[dev];
    void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
    float* Y = (float*) (tmp + wb + xb);
    const float alpha = 1.0f, beta = 0.0f;
    cudaMemset(tmp, 0, wb + xb);
    note(cublasSetWorkspace(h, ws, wsb), "cublasSetWorkspace");
    note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N16, (int) T16, (int) K16, &alpha, W, CUDA_R_16F, (int) K16, X,
                      CUDA_R_16F, (int) K16, &beta, Y, CUDA_R_32F, (int) N16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
         "cublasGemmEx f16 warm-up");
    for (const int64_t wt : warm_t)
        for (const int64_t n : {HD, E})
            note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) wt, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                              CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx bf16 warm-up");
    cudaDeviceSynchronize();
    note(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    cudaFree(tmp);
    mark_ple_warmed(dev, warm_t);   // the prompt path does not warm these row counts again
    return true;
}

// ---------------------------------------------------------------- the PLE warm-ups (P7-N2-4R-2A)
// One worker thread runs them one at a time, each only when warm::admit lets it (warm_gate.hpp); a drain cancels the
// queued ones and waits for the running one (a VRAM change, an own-memory read, the engine's end).
namespace {

struct WarmJob {
    int dev = 0;
    int64_t rows = 0, E = 0, HD = 0;
};

struct Warmer {
    std::mutex mu;
    std::condition_variable cv, idle_cv;
    std::deque<WarmJob> q;
    bool running = false, stop = false;
    std::thread th;
    warm::Table table;
    // the status words' figures (warm::Snapshot)
    std::atomic<uint64_t> buffers{0}, own{0}, planned{0}, inflight{0}, max_admitted{0};
    // what failed releases left held (not counted as back), the warms whose release failed, the products launched
    // (tests), the test-only fault point (warm::Fault)
    std::atomic<uint64_t> unreleased{0}, gemm_calls{0};
    std::atomic<int> release_failed{0}, fault{0}, fatal_code{0};
    bool disabled() const { return warm::warms_disabled(release_failed.load(), unreleased.load(), fatal_code.load()); }
    std::atomic<bool> loaned{false};
    std::atomic<int64_t> start_reserve_mib{0}, live_reserve_mib{0};
    ~Warmer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            q.clear();
            stop = true;
        }
        cv.notify_all();
        if (th.joinable()) th.join();
    }
};
Warmer& warmer() {
    static Warmer w;
    return w;
}

bool trace_on() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_PREFILL_TRACE");
        return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
    }();
    return on;
}
double trace_ms() {   // milliseconds since the first call (the log's own time has whole seconds)
    static const auto t0 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
double mib(uint64_t b) { return (double) b / 1048576.0; }

warm::Reading read_now() {
    warm::Reading r;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
        r.cuda_ok = true;
        r.cuda_free = (uint64_t) f;
    } else {
        (void) cudaGetLastError();
    }
    size_t nf = 0, nt = 0;
    if (basalt::core::nvml_device_memory(nf, nt)) {
        r.nvml_ok = true;
        r.nvml_free = (uint64_t) nf;
    }
    r.nvml_required = basalt::platform::gpu_memory_pages() && !basalt::core::current_device_integrated();
    return r;
}
std::string reading_words(const warm::Reading& r, const char* tag) {
    char b[160];
    std::snprintf(b, sizeof b, "%s_cuda_mib=%s %s_nvml_mib=%s", tag,
                  r.cuda_ok ? std::to_string((long long) (r.cuda_free >> 20)).c_str() : "-", tag,
                  r.nvml_ok ? std::to_string((long long) (r.nvml_free >> 20)).c_str() : "-");
    return b;
}
uint64_t usable(const warm::Reading& r) { return warm::usable_of(r); }

uint64_t warm_floor(const Warmer& w) { return warm::floor_bytes(w.start_reserve_mib.load(), w.live_reserve_mib.load()); }

// the numbers warm::fatal_cuda knows, checked against the runtime's own
static_assert((int) cudaErrorECCUncorrectable == 214 && (int) cudaErrorNvlinkUncorrectable == 220 &&
                  (int) cudaErrorContained == 226 && (int) cudaErrorIllegalAddress == 700 &&
                  (int) cudaErrorLaunchTimeout == 702 && (int) cudaErrorContextIsDestroyed == 709 &&
                  (int) cudaErrorAssert == 710 && (int) cudaErrorHardwareStackError == 714 &&
                  (int) cudaErrorIllegalInstruction == 715 && (int) cudaErrorMisalignedAddress == 716 &&
                  (int) cudaErrorInvalidAddressSpace == 717 && (int) cudaErrorInvalidPc == 718 &&
                  (int) cudaErrorLaunchFailure == 719 && (int) cudaErrorTensorMemoryLeak == 721 &&
                  (int) cudaErrorMpsClientTerminated == 810 && (int) cudaErrorExternalDevice == 911,
              "warm::kFatalCuda no longer matches cudaError_t");

// a step's CUDA result: a fatal error (the context lost) is kept, the first one only
void note_fatal(Warmer& w, cudaError_t e, int64_t rows, const char* what) {
    if (e == cudaSuccess || !warm::fatal_cuda((int) e)) return;
    int none = 0;
    if (w.fatal_code.compare_exchange_strong(none, (int) e))
        basalt::log::error("basalt", "prefill gemm: the warm-up at %lld rows: %s: %s (fatal)", (long long) rows, what,
                           cudaGetErrorString(e));
}

// One warm: the admission on fresh readings, the handle (measured), the admission again with the handle in the
// readings, the buffers, a check that the card did not fall under the reserve meanwhile (another process can take
// memory between a reading and an allocation), the two products, the release.  The CUDA calls are synchronous where
// the state must be known (the stream is synchronized before the memory goes back).  A CUDA or cuBLAS failure is
// logged as a warning whether the trace is on or not (a skip for want of room is not a failure); after a failed step
// nothing that depends on it runs; memory a failed release left held stays counted (Warmer::unreleased) and stops the
// warms for the rest of the process.
warm::State run_warm(Warmer& w, const WarmJob& j, uint64_t& usable_at) {
    const double t0 = trace_ms();
    const warm::Fault fault = (warm::Fault) w.fault.load();
    const int fatal_before = w.fatal_code.load();
    usable_at = 0;
    if (w.disabled()) {   // a warm before this one did not end cleanly (a failed release, a fatal CUDA error)
        if (trace_on())
            basalt::log::info("basalt", "prefill-trace warm rows=%lld decision=refuse why=disabled unreleased_mib=%.0f "
                                        "release_failed=%d fatal=%d at_ms=%.1f",
                              (long long) j.rows, mib(w.unreleased.load()), w.release_failed.load(), w.fatal_code.load(), t0);
        return warm::State::failed;
    }
    {
        const cudaError_t e = fault == warm::Fault::set_device ? cudaErrorInvalidDevice : cudaSetDevice(j.dev);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            basalt::log::warn("basalt", "prefill gemm: the warm-up at %lld rows: cudaSetDevice(%d): %s; not run",
                              (long long) j.rows, j.dev, cudaGetErrorString(e));
            note_fatal(w, e, j.rows, "cudaSetDevice");
            return warm::State::failed;
        }
    }
    const warm::Need need = warm::ple_need(j.rows, j.E, j.HD);
    const uint64_t floor = warm_floor(w);
    const warm::Reading r0 = read_now();
    // others = 0: warms run one at a time, and the prompt's own buffers are allocated (in the readings) before a warm
    // is queued, with every warm drained first (QfnRead::lend)
    const warm::Decision d0 = warm::admit(r0, need.total(), 0, floor);
    usable_at = d0.usable;
    char head[256];
    std::snprintf(head, sizeof head, "prefill-trace warm rows=%lld need_buf_mib=%.0f handle_est_mib=%.0f floor_mib=%.0f %s",
                  (long long) j.rows, mib(need.buffers), mib(need.handle), mib(floor), reading_words(r0, "free0").c_str());
    if (!d0.admit) {
        if (trace_on())
            basalt::log::info("basalt", "%s decision=skip why=%s usable_mib=%.0f want_mib=%.0f at_ms=%.1f", head,
                              warm::why_name(d0.why), mib(d0.usable), mib(need.total() + floor), t0);
        return warm::State::skipped;
    }
    w.inflight = need.total();
    {
        uint64_t m = w.max_admitted.load();
        while (need.total() > m && !w.max_admitted.compare_exchange_weak(m, need.total())) {}
    }
    const auto fail = [&](const char* what, const char* detail) {
        basalt::log::warn("basalt", "prefill gemm: the warm-up at %lld rows: %s: %s", (long long) j.rows, what, detail);
    };
    cublasHandle_t h = nullptr;
    cudaStream_t st = nullptr;
    uint8_t* tmp = nullptr;
    const char* outcome = "done";
    warm::State state = warm::State::done;
    double t_handle = 0, t_alloc = 0, t_gemm = 0, t_free = 0;
    warm::Reading r1, r2, r3;
    const double th0 = trace_ms();
    if (const cublasStatus_t cs = cublasCreate(&h); cs != CUBLAS_STATUS_SUCCESS) {
        h = nullptr;
        fail("cublasCreate", ("cuBLAS status " + std::to_string((int) cs)).c_str());
        outcome = "handle_failed";
        state = warm::State::failed;
    } else if (const cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking); e != cudaSuccess) {
        st = nullptr;
        (void) cudaGetLastError();
        fail("cudaStreamCreateWithFlags", cudaGetErrorString(e));
        note_fatal(w, e, j.rows, "cudaStreamCreateWithFlags");
        outcome = "handle_failed";
        state = warm::State::failed;
    }
    t_handle = trace_ms() - th0;
    r1 = read_now();
    if (state == warm::State::done && !warm::admit(r1, need.buffers, 0, floor).admit) {
        outcome = "aborted_after_handle";
        state = warm::State::aborted;
    }
    if (state == warm::State::done) {
        const double ta0 = trace_ms();
        if (const cudaError_t e = cudaMalloc((void**) &tmp, (size_t) need.buffers); e != cudaSuccess) {
            (void) cudaGetLastError();
            tmp = nullptr;
            char b[96];
            std::snprintf(b, sizeof b, "%s (%.0f MiB)", cudaGetErrorString(e), mib(need.buffers));
            fail("cudaMalloc", b);
            note_fatal(w, e, j.rows, "cudaMalloc");
            outcome = "alloc_refused";
            state = warm::State::failed;
        }
        t_alloc = trace_ms() - ta0;
        r2 = read_now();
        // the card under the reserve with the buffers out: something else took memory since the readings - give it back
        // without running the products
        if (tmp != nullptr && (!r2.cuda_ok || (r2.nvml_required && !r2.nvml_ok) || usable(r2) + warm::kMargin < floor)) {
            outcome = "aborted_below_reserve";
            state = warm::State::aborted;
        }
    }
    if (state == warm::State::done) {
        const double tg0 = trace_ms();
        const size_t wb = (size_t) std::max(j.HD, j.E) * (size_t) j.E * 2, xb = (size_t) j.rows * (size_t) j.E * 2,
                     yb = (size_t) j.rows * (size_t) std::max(j.HD, j.E) * 4;
        void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
        float* Y = (float*) (tmp + wb + xb);
        const float alpha = 1.0f, beta = 0.0f;
        // the set-up: a failed step stops it, and no product runs after it
        const char* setup_failed = nullptr;
        std::string setup_detail;
        if (const cudaError_t e = fault == warm::Fault::setup ? cudaErrorInvalidValue : cudaMemsetAsync(tmp, 0, wb + xb, st);
            e != cudaSuccess) {
            setup_failed = "cudaMemsetAsync";
            setup_detail = cudaGetErrorString(e);
            note_fatal(w, e, j.rows, "cudaMemsetAsync");
        } else if (const cublasStatus_t cs = cublasSetStream(h, st); cs != CUBLAS_STATUS_SUCCESS) {
            setup_failed = "cublasSetStream";
            setup_detail = "cuBLAS status " + std::to_string((int) cs);
        } else if (const cublasStatus_t cs2 = cublasSetWorkspace(h, ws, (size_t) warm::kWorkspace); cs2 != CUBLAS_STATUS_SUCCESS) {
            setup_failed = "cublasSetWorkspace";
            setup_detail = "cuBLAS status " + std::to_string((int) cs2);
        }
        if (setup_failed != nullptr) {
            (void) cudaGetLastError();
            fail(setup_failed, setup_detail.c_str());
            outcome = "setup_failed";
            state = warm::State::failed;
        } else {
            bool first = true;
            for (const int64_t n : {j.HD, j.E}) {   // a failed product stops the rest
                cublasStatus_t cs = CUBLAS_STATUS_EXECUTION_FAILED;
                if (!(first && fault == warm::Fault::first_gemm)) {
                    cs = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) j.rows, (int) j.E, &alpha, W, CUDA_R_16BF,
                                      (int) j.E, X, CUDA_R_16BF, (int) j.E, &beta, Y, CUDA_R_32F, (int) n,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    ++w.gemm_calls;
                }
                first = false;
                if (cs != CUBLAS_STATUS_SUCCESS) {
                    fail("cublasGemmEx", ("cuBLAS status " + std::to_string((int) cs)).c_str());
                    outcome = "gemm_failed";
                    state = warm::State::failed;
                    break;
                }
            }
            if (const cudaError_t e = fault == warm::Fault::fatal ? cudaErrorIllegalAddress : cudaStreamSynchronize(st);
                e != cudaSuccess) {
                (void) cudaGetLastError();
                fail("cudaStreamSynchronize", cudaGetErrorString(e));
                note_fatal(w, e, j.rows, "cudaStreamSynchronize");
                if (state == warm::State::done) outcome = "sync_failed";
                state = warm::State::failed;
            }
        }
        t_gemm = trace_ms() - tg0;
    }
    // the release: each step's result is kept; memory that did not go back is not counted as back
    const double tf0 = trace_ms();
    warm::Release rel;
    if (st != nullptr) {
        const cudaError_t e = cudaStreamSynchronize(st);
        rel.sync_ok = e == cudaSuccess;
        note_fatal(w, e, j.rows, "cudaStreamSynchronize (release)");
    }
    if (tmp != nullptr) {
        const cudaError_t e = fault == warm::Fault::free ? cudaErrorInvalidValue : cudaFree(tmp);
        rel.free_ok = e == cudaSuccess;
        note_fatal(w, e, j.rows, "cudaFree");
    }
    if (h != nullptr) rel.handle_ok = cublasDestroy(h) == CUBLAS_STATUS_SUCCESS;
    if (st != nullptr) {
        const cudaError_t e = cudaStreamDestroy(st);
        rel.stream_ok = e == cudaSuccess && fault != warm::Fault::stream_destroy;
        note_fatal(w, e, j.rows, "cudaStreamDestroy");
    }
    const cudaError_t last = cudaGetLastError();
    t_free = trace_ms() - tf0;
    const uint64_t left = warm::unreleased_bytes(rel, tmp != nullptr, need.buffers, h != nullptr);
    char rel_words[96];
    std::snprintf(rel_words, sizeof rel_words, "sync:%s,free:%s,handle:%s,stream:%s", rel.sync_ok ? "ok" : "fail",
                  rel.free_ok ? "ok" : "fail", rel.handle_ok ? "ok" : "fail", rel.stream_ok ? "ok" : "fail");
    if (!rel.clean()) {
        w.unreleased += left;
        ++w.release_failed;
        char b[192];
        std::snprintf(b, sizeof b, "%s (%s); %.0f MiB not given back, no more warm-ups in this process", rel_words,
                      last != cudaSuccess ? cudaGetErrorString(last) : "no CUDA error", mib(left));
        fail("release", b);
        if (state == warm::State::done) outcome = "release_failed";
        state = warm::State::failed;
    }
    if (w.fatal_code.load() != 0 && fatal_before == 0) {   // this warm met it
        outcome = "fatal_cuda_error";
        state = warm::State::failed;
        basalt::log::error("basalt", "prefill gemm: the warm-up at %lld rows met a fatal CUDA error (%s): the context cannot "
                                     "be used again; no more warm-ups, and the engine stops at its next prompt step",
                           (long long) j.rows, cudaGetErrorString((cudaError_t) w.fatal_code.load()));
    }
    r3 = read_now();
    w.inflight = w.unreleased.load();   // what is still held: 0 after a clean release
    if (trace_on()) {
        const long long handle_mib = r0.nvml_ok && r1.nvml_ok && r0.nvml_free > r1.nvml_free
                                         ? (long long) ((r0.nvml_free - r1.nvml_free) >> 20) : 0;
        basalt::log::info("basalt", "%s decision=admit outcome=%s handle_measured_mib=%lld %s %s %s release=%s "
                                    "unreleased_mib=%.0f handle_ms=%.1f alloc_ms=%.1f gemm_ms=%.1f free_ms=%.1f "
                                    "total_ms=%.1f concurrent=1 at_ms=%.1f",
                          head, outcome, handle_mib, reading_words(r1, "free1").c_str(), reading_words(r2, "free2").c_str(),
                          reading_words(r3, "free3").c_str(), rel_words, mib(left), t_handle, t_alloc, t_gemm, t_free,
                          trace_ms() - t0, t0);
    }
    return state;
}

void warm_loop(Warmer& w) {
    std::unique_lock<std::mutex> lk(w.mu);
    for (;;) {
        w.cv.wait(lk, [&] { return w.stop || !w.q.empty(); });
        if (w.q.empty()) {
            if (w.stop) return;
            continue;
        }
        const WarmJob j = w.q.front();
        w.q.pop_front();
        w.running = true;
        w.table.set(j.dev, j.rows, warm::State::running);
        lk.unlock();
        uint64_t usable_at = 0;
        const warm::State s = run_warm(w, j, usable_at);
        lk.lock();
        w.table.set(j.dev, j.rows, s, usable_at);
        w.running = false;
        w.idle_cv.notify_all();
    }
}

}  // namespace

void Gemm::warm_ple_products(const std::vector<int64_t>& rows, const WarmPlan* plan) {
    warm_ple_products_at(rows, basalt::kernels::ple_n_embd(), basalt::kernels::ple_hc_dim(), plan);
}

void Gemm::warm_ple_products_at(const std::vector<int64_t>& rows, int64_t E, int64_t HD, const WarmPlan* plan) {
    int dev = 0;
    cudaGetDevice(&dev);
    Warmer& w = warmer();
    const warm::Reading r = read_now();
    const uint64_t floor = warm_floor(w);
    uint64_t planned = 0;
    std::string listed;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        if (w.stop) return;
        for (const int64_t n : rows) {
            if (n <= 0) continue;
            const warm::Need need = warm::ple_need(n, E, HD);
            const warm::State was = w.table.get(dev, n);
            // after a failed release (memory left held) the process runs no more warms
            const bool queue = !w.disabled() && w.table.plan(dev, n, usable(r));
            if (queue) {
                w.q.push_back(WarmJob{dev, n, E, HD});
                planned = std::max(planned, need.total());
            }
            if (trace_on()) {
                // the decision the warm would get now (the worker decides again on its own readings)
                const warm::Decision d = warm::admit(r, need.total(), 0, floor);
                char b[160];
                std::snprintf(b, sizeof b, " %lld:%s%s:%.0fMiB:%s", (long long) n, warm::state_name(was),
                              queue ? "->queued" : "", mib(need.total()),
                              w.disabled() ? "disabled" : d.admit ? "fits" : warm::why_name(d.why));
                listed += b;
            }
        }
        w.planned = planned;
        if (!w.q.empty() && !w.th.joinable()) w.th = std::thread([&w] { warm_loop(w); });
    }
    w.cv.notify_all();
    if (trace_on()) {
        std::string chunks;
        if (plan != nullptr)
            for (const int64_t c : plan->chunk_lens) chunks += (chunks.empty() ? "" : ",") + std::to_string((long long) c);
        basalt::log::info("basalt", "prefill-trace plan tokens=%lld chunks=%s sb_max=%lld region_mib=%.0f floor_mib=%.0f %s "
                                    "rows(row:state:need:now)=%s planned_max_mib=%.0f at_ms=%.1f",
                          (long long) (plan ? plan->tokens : 0), chunks.c_str(), (long long) (plan ? plan->sb_max : 0),
                          plan ? mib(plan->region_bytes) : 0.0, mib(floor), reading_words(r, "free").c_str(),
                          listed.c_str(), mib(planned), trace_ms());
    }
}

void Gemm::drain_ple_warms() {
    Warmer& w = warmer();
    std::unique_lock<std::mutex> lk(w.mu);
    const int cancelled = w.table.cancel_queued();
    w.q.clear();
    w.idle_cv.wait(lk, [&] { return !w.running; });
    if (trace_on() && cancelled > 0) basalt::log::info("basalt", "prefill-trace drain cancelled=%d at_ms=%.1f", cancelled, trace_ms());
}

void Gemm::stop_ple_warms() {
    Warmer& w = warmer();
    drain_ple_warms();
    {
        std::lock_guard<std::mutex> lk(w.mu);
        w.stop = true;
    }
    w.cv.notify_all();
    if (w.th.joinable()) w.th.join();
}

void Gemm::set_ple_warm_reserve(int64_t start_mib, int64_t live_mib) {
    warmer().start_reserve_mib = start_mib;
    warmer().live_reserve_mib = live_mib;
}

void Gemm::note_prompt_buffers(uint64_t buffers, uint64_t own, bool loaned) {
    Warmer& w = warmer();
    w.buffers = buffers;
    w.own = own;
    w.loaned = loaned;
    if (trace_on())
        basalt::log::info("basalt", "prefill-trace prompt buffers_mib=%.0f own_mib=%.0f loaned=%d required_new_mib=%.0f at_ms=%.1f",
                          mib(buffers), mib(own), loaned ? 1 : 0, loaned ? 0.0 : mib(own), trace_ms());
}

std::string Gemm::ple_warm_info() {
    Warmer& w = warmer();
    warm::Snapshot s;
    s.buffers = w.buffers;
    s.own = w.own;
    s.loaned = w.loaned;
    s.floor = warm_floor(w);
    s.planned = w.planned;
    s.inflight = w.inflight;
    s.max_admitted = w.max_admitted;
    s.unreleased = w.unreleased;
    s.release_failed = w.release_failed;
    s.fatal = w.fatal_code;
    {
        std::lock_guard<std::mutex> lk(w.mu);
        s.counts = w.table.counts();
    }
    return warm::info_words(s);
}

warm::State Gemm::ple_warm_state(int dev, int64_t rows) {
    Warmer& w = warmer();
    std::lock_guard<std::mutex> lk(w.mu);
    return w.table.get(dev, rows);
}

void Gemm::mark_ple_warmed(int dev, const std::vector<int64_t>& rows) {
    Warmer& w = warmer();
    std::lock_guard<std::mutex> lk(w.mu);
    for (const int64_t n : rows) w.table.set(dev, n, warm::State::done);
}

void Gemm::set_ple_warm_fault(int point) { warmer().fault = point; }

uint64_t Gemm::ple_warm_gemm_calls() { return warmer().gemm_calls.load(); }

int Gemm::ple_warm_fatal() { return warmer().fatal_code.load(); }

void Gemm::exit_if_ple_warm_fatal(const char* where) {
    const int code = warmer().fatal_code.load();
    if (code == 0) return;
    // as the kernels' own checks do on a CUDA error (the context is lost): log and leave; called on the engine's own
    // threads, never the warm worker's (the exit's handlers join that worker)
    basalt::log::error("basalt", "%s: a prefill warm-up met a fatal CUDA error (%s) - the engine stops", where,
                       cudaGetErrorString((cudaError_t) code));
    std::fflush(stdout);
    std::exit(1);
}

void Gemm::trace_free(const char* where) {
    if (!trace_on()) return;
    const warm::Reading r = read_now();
    basalt::log::info("basalt", "prefill-trace free at=%s %s at_ms=%.1f", where, reading_words(r, "free").c_str(), trace_ms());
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && thin_fits(X, W, N, K, beta)) {
        thin(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
        return;
    }
    const float alpha = 1.0f;
    if (lt_ != nullptr && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const auto bc = pinned_layouts(p, type, N, K, T, ldy);
            cublasLtMatmulHeuristicResult_t chk{};
            if (bc.first != nullptr &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &p.algo, &chk) ==
                    CUBLAS_STATUS_SUCCESS) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    if (prefill::i8::plane_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill i8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    if (X != nullptr)
        prefill::i8::quantize(X, x_type == 1 ? prefill::i8::In::F16 : prefill::i8::In::BF16, T, K, K, i8_act_, stream_);
    prefill::i8::Segment seg[prefill::i8::kMaxSegments];
    for (int i = 0; i < n; ++i)
        seg[i] = {outs[i].codes, outs[i].N, outs[i].Y, outs[i].ldy > 0 ? outs[i].ldy : outs[i].N, (const float*) outs[i].scales};
    // the dequantization scratch is free between products: a split-K product's int32 sums
    prefill::i8::gemm_segmented(seg, n, K, i8_act_, T, epi, stream_, scratch_, (size_t) scratch_elems_ * sizeof(uint16_t));
}

void Gemm::bind_i8(void* plane, size_t bytes) {
    i8_act_ = plane;
    i8_act_bytes_ = bytes;
}

void Gemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K,
              int64_t ldy, float beta) {
    const I8Out o{codes, scales, N, Y, ldy};
    i8_multi(X, x_type, T, K, &o, 1, beta != 0.0f ? prefill::i8::Epilogue::Add : prefill::i8::Epilogue::Store);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    bool one_launch = n >= 1 && n <= 3;
    for (int i = 0; one_launch && i < n; ++i) {
        basalt::kernels::Hc8View v;
        one_launch = !(basalt::kernels::hc8_view(segs[i].W, v) && v.owned) && thin_fits(X, segs[i].W, segs[i].N, K, 0.0f);
    }
    if (!one_launch) {
        for (int i = 0; i < n; ++i) bf16_w(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy);
        return;
    }
    ThinSegs sg{};
    sg.n = n;
    for (int i = 0; i < n; ++i) {
        sg.W[i] = segs[i].W; sg.Y[i] = segs[i].Y; sg.N[i] = (int) segs[i].N;
        sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
    }
    thin_launch(false, X, sg, T, K, 0.0f, (cudaStream_t) stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin products: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

namespace {
__global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width,
                                   int64_t ldy) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    dst[r * ldy + c] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
}
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = __uint_as_float((uint32_t) in[i] << 16);
    out[i] = __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
}
__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                       uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float((uint32_t) g[i] << 16), b = __uint_as_float((uint32_t) u[i] << 16);
    const float h = a / (1.0f + __expf(-a)) * b;
    out[i] = __half_as_ushort(__float2half_rn(isnan(h) ? h : fminf(fmaxf(h, -65504.0f), 65504.0f)));
}
unsigned blocks_of(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void Gemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldy) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    // the weight's rows dequantized once (in row slices when the scratch cannot hold them all), then every token of the
    // chunk against them, as many at a time as the FP32 buffer holds
    const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
    if (rows <= 0 || scratch_ == nullptr || nat_ == nullptr || nat_elems_ < rows) {
        basalt::log::error("basalt", "prefill gemm: no buffer for a native product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        const int64_t tb = nat_elems_ / n;
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t m = std::min<int64_t>(tb, T - t0);
            f16(X + t0 * K, scratch_, nat_, m, n, K, n);
            narrow_bf16_kernel<<<blocks_of(m * n), 256, 0, (cudaStream_t) stream_>>>(nat_, Y + t0 * ldy + r0, m, n, ldy);
        }
    }
}

void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, void* stream) {
    if (n > 0) bf16_to_f16_kernel<<<blocks_of(n), 256, 0, (cudaStream_t) stream>>>(in, out, n);
}

void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream) {
    if (rows > 0) swiglu_pair_f16_kernel<<<blocks_of(rows * width), 256, 0, (cudaStream_t) stream>>>(g, u, out, rows * width);
}

}  // namespace basalt::prefill
