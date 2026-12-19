// tests/models/qwen4exp/kernels/expert_k_parity.cpp - CPU/GPU parity & boundary tests for P8-2:
//   * native_router / native_router_multi / native_router_plan (1, few up to 256 threads, full block)
//   * router_top10 generic fallback
//   * prefill::route / prefill::moe_combine / prefill::moe_combine16
//   * native_moe_combine / native_moe_combine_multi / dec_moe_combine (including k=12, 16 dm_combine4<16> WAITC/TAG)
//   * k in {4, 6, 8, 12, 16} x {none, token_alpha(k_train=8)}
//   * k=8 exact non-regression, k=16 OOB canary check, shared-expert invariance, ties / zero-denom / NaN/Inf safety,
//     and explicit refusal of disallowed k (3, 5, 17).
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr double kClamp = 6.103515625e-5;  // 2^-14
constexpr uint32_t kCanaryU32 = 0xDEADBEEFu;

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fail;
    }
}

// Independent CPU reference for softmax + top-k (ties -> lower index) + standard or Watch Your Norms token_alpha.
void cpu_route_ref(const float* logits, int n_expert, int k, bool norm, int norm_k, int32_t* out_ids, float* out_w) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int e = 0; e < n_expert; ++e) {
        if (std::isfinite(logits[e])) mx = std::max(mx, (double) logits[e]);
    }
    const bool mx_fin = std::isfinite(mx);
    std::vector<double> ex((size_t) n_expert, 0.0);
    double sum = 0.0;
    for (int e = 0; e < n_expert; ++e) {
        if (mx_fin && std::isfinite(logits[e])) {
            ex[(size_t) e] = std::exp((double) logits[e] - mx);
            sum += ex[(size_t) e];
        }
    }
    std::vector<double> p((size_t) n_expert, 0.0);
    if (sum > 0.0 && std::isfinite(sum)) {
        for (int e = 0; e < n_expert; ++e) p[(size_t) e] = ex[(size_t) e] / sum;
    }
    std::vector<int> order((size_t) n_expert);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });

    const int nk = (norm && norm_k > 0 && norm_k != k) ? norm_k : k;
    double norm_sum = 0.0;
    for (int i = 0; i < nk; ++i) norm_sum += p[(size_t) order[(size_t) i]];
    const double denom = std::max(norm_sum, kClamp);
    for (int i = 0; i < k; ++i) {
        const int e = order[(size_t) i];
        out_ids[i] = e;
        out_w[i] = norm ? (float) (p[(size_t) e] / denom) : (float) p[(size_t) e];
    }
}

bool check_canaries(const uint32_t* d_buf, size_t guard_words, size_t payload_words) {
    std::vector<uint32_t> h(guard_words * 2 + payload_words);
    ck(cudaMemcpy(h.data(), d_buf, h.size() * 4, cudaMemcpyDeviceToHost), "copy canary");
    for (size_t i = 0; i < guard_words; ++i) {
        if (h[i] != kCanaryU32 || h[guard_words + payload_words + i] != kCanaryU32) return false;
    }
    return true;
}

void init_canaries(uint32_t* d_buf, size_t guard_words, size_t payload_words) {
    std::vector<uint32_t> h(guard_words * 2 + payload_words, 0u);
    for (size_t i = 0; i < guard_words; ++i) {
        h[i] = kCanaryU32;
        h[guard_words + payload_words + i] = kCanaryU32;
    }
    ck(cudaMemcpy(d_buf, h.data(), h.size() * 4, cudaMemcpyHostToDevice), "init canary");
}

uint16_t f32_to_bf16(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
float bf16_to_f32(uint16_t u) {
    uint32_t b = (uint32_t) u << 16;
    float f = 0.0f;
    std::memcpy(&f, &b, 4);
    return f;
}

void test_routers(cudaStream_t cs) {
    constexpr int kGuard = 64;
    std::mt19937 rng(20261217u);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    const int n_experts_list[] = {256, 512};
    const int k_list[] = {4, 6, 8, 12, 16};
    const int tok_counts[] = {1, 2, 4, 8, 16};

    for (int ne : n_experts_list) {
        // Test logits: normal random rows + tie row + extreme finite row
        const int max_t = 16;
        std::vector<float> h_logits((size_t) max_t * ne);
        for (int t = 0; t < max_t; ++t) {
            for (int e = 0; e < ne; ++e) h_logits[(size_t) t * ne + e] = dist(rng);
        }
        // Row 1: exact ties across multiple experts (must pick lowest index first)
        for (int e = 0; e < ne; ++e) h_logits[(size_t) 1 * ne + e] = -5.0f;
        for (int e : {7, 3, 19, 0, 128, 255, 64, 31, 32, 33, 40, 50, 60, 70, 80, 90, 100}) {
            if (e < ne) h_logits[(size_t) 1 * ne + e] = 4.25f;
        }
        // Row 2: large magnitude finite logits
        for (int e = 0; e < ne; ++e) h_logits[(size_t) 2 * ne + e] = -1e10f;
        for (int i = 0; i < 20; ++i) h_logits[(size_t) 2 * ne + (i * 11) % ne] = 1e6f - (float) i * 0.3f;

        float* d_logits = nullptr;
        ck(cudaMalloc(&d_logits, h_logits.size() * 4), "malloc logits");
        ck(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice), "copy logits");

        // All-resident residency table for native_router_plan
        std::vector<int32_t> h_res((size_t) ne);
        for (int e = 0; e < ne; ++e) h_res[(size_t) e] = e;
        int32_t* d_res = nullptr;
        ck(cudaMalloc(&d_res, (size_t) ne * 4), "malloc res");
        ck(cudaMemcpy(d_res, h_res.data(), (size_t) ne * 4, cudaMemcpyHostToDevice), "copy res");

        uint32_t* d_plan_err = nullptr;
        ck(cudaMalloc(&d_plan_err, 16), "malloc plan_err");
        const int64_t capx = (int64_t) max_t * 16;
        const int64_t plan_i32 = (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + (capx + 1) + 16;
        int32_t* d_plan = nullptr;
        ck(cudaMalloc(&d_plan, (size_t) plan_i32 * 4), "malloc plan");

        uint32_t* d_ids_raw = nullptr;
        uint32_t* d_w_raw = nullptr;
        const size_t max_payload = (size_t) max_t * 16;
        ck(cudaMalloc(&d_ids_raw, (max_payload + 2 * kGuard) * 4), "malloc ids");
        ck(cudaMalloc(&d_w_raw, (max_payload + 2 * kGuard) * 4), "malloc w");
        int32_t* d_ids = reinterpret_cast<int32_t*>(d_ids_raw + kGuard);
        float* d_w = reinterpret_cast<float*>(d_w_raw + kGuard);

        for (int k : k_list) {
            for (int norm_k : {0, 8}) {
                expect(basalt::kernels::native_router_supported(ne, k, norm_k), "native_router_supported");

                // Save k=8 norm_k=0 outputs to verify bitwise equality with norm_k=8
                std::vector<int32_t> k8_ids_none;
                std::vector<float> k8_w_none;
                (void) k8_ids_none;
                (void) k8_w_none;

                for (int n_tok : tok_counts) {
                    const size_t n_out = (size_t) n_tok * k;
                    std::vector<int32_t> ref_ids(n_out);
                    std::vector<float> ref_w(n_out);
                    for (int t = 0; t < n_tok; ++t) {
                        cpu_route_ref(h_logits.data() + (size_t) t * ne, ne, k, true, norm_k,
                                      ref_ids.data() + (size_t) t * k, ref_w.data() + (size_t) t * k);
                    }

                    auto verify_out = [&](const char* tag) {
                        ck(cudaStreamSynchronize(cs), tag);
                        expect(check_canaries(d_ids_raw, kGuard, n_out), "ids OOB canary intact");
                        expect(check_canaries(d_w_raw, kGuard, n_out), "weights OOB canary intact");
                        std::vector<int32_t> got_ids(n_out);
                        std::vector<float> got_w(n_out);
                        ck(cudaMemcpy(got_ids.data(), d_ids, n_out * 4, cudaMemcpyDeviceToHost), "d2h ids");
                        ck(cudaMemcpy(got_w.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "d2h w");
                        int id_bad = 0, w_bad = 0;
                        double worst = 0.0;
                        for (size_t i = 0; i < n_out; ++i) {
                            if (got_ids[i] != ref_ids[i]) ++id_bad;
                            if (!std::isfinite(got_w[i])) { ++w_bad; continue; }
                            const double diff = std::fabs((double) got_w[i] - (double) ref_w[i]);
                            const double tol = 2e-5 * std::max(1.0, std::fabs((double) ref_w[i]));
                            worst = std::max(worst, diff);
                            if (diff > tol) ++w_bad;
                        }
                        if (id_bad || w_bad) {
                            std::fprintf(stderr, "FAIL %s (ne=%d k=%d norm_k=%d T=%d): id_bad=%d w_bad=%d worst=%.3e\n",
                                         tag, ne, k, norm_k, n_tok, id_bad, w_bad, worst);
                            ++g_fail;
                        }
                    };

                    // 1) native_router_multi
                    init_canaries(d_ids_raw, kGuard, n_out);
                    init_canaries(d_w_raw, kGuard, n_out);
                    basalt::kernels::native_router_multi(d_logits, d_ids, d_w, n_tok, ne, k, cs, true, norm_k);
                    verify_out("native_router_multi");

                    // 2) native_router (single token)
                    if (n_tok == 1) {
                        init_canaries(d_ids_raw, kGuard, n_out);
                        init_canaries(d_w_raw, kGuard, n_out);
                        basalt::kernels::native_router(d_logits, d_ids, d_w, ne, k, cs, norm_k);
                        verify_out("native_router");
                    }

                    // 3) native_router_plan (covers route_plan1, route_plan_few incl. k=4 T=8 -> 256 threads, and route_plan)
                    init_canaries(d_ids_raw, kGuard, n_out);
                    init_canaries(d_w_raw, kGuard, n_out);
                    ck(cudaMemsetAsync(d_plan_err, 0, 4, cs), "zero plan_err");
                    basalt::kernels::ResidentPlanArgs pa;
                    pa.res = d_res;
                    pa.n_expert = ne;
                    pa.cache_base = reinterpret_cast<const uint8_t*>(0x100000ull);
                    pa.blob = 4096;
                    pa.plan = d_plan;
                    pa.capx = (long long) n_tok * k;
                    pa.plan_err = d_plan_err;
                    basalt::kernels::native_router_plan(d_logits, d_ids, d_w, n_tok, ne, k, true, pa, cs, norm_k);
                    verify_out("native_router_plan");
                    uint32_t perr = 99;
                    int32_t counts[3] = {};
                    ck(cudaMemcpy(&perr, d_plan_err, 4, cudaMemcpyDeviceToHost), "plan_err");
                    ck(cudaMemcpy(counts, d_plan, 12, cudaMemcpyDeviceToHost), "plan counts");
                    expect(perr == 0 && counts[1] == n_tok * k, "native_router_plan valid entry count");

                    // 4) router_top10 generic fallback
                    init_canaries(d_ids_raw, kGuard, n_out);
                    init_canaries(d_w_raw, kGuard, n_out);
                    basalt::kernels::router_top10(d_logits, n_tok, ne, k, d_ids, d_w, cs, true, norm_k);
                    verify_out("router_top10");

                    // 5) prefill::route (A3B shape for ne=256, Flash shape for ne=512)
                    basalt::models::qwen4exp::active_shape_index_ref() =
                        (ne == 256) ? basalt::models::qwen4exp::kA3bShape : basalt::models::qwen4exp::kFlashShape;
                    init_canaries(d_ids_raw, kGuard, n_out);
                    init_canaries(d_w_raw, kGuard, n_out);
                    basalt::prefill::route(d_logits, d_ids, d_w, n_tok, ne, k, cs, true, norm_k);
                    verify_out("prefill::route");
                }
            }

            // Verify k=8 exact bitwise identity between norm_k=0 and norm_k=8
            if (k == 8) {
                const int T = 8;
                const size_t n_out = (size_t) T * 8;
                std::vector<int32_t> id0(n_out), id1(n_out);
                std::vector<float> w0(n_out), w1(n_out);
                basalt::kernels::native_router_multi(d_logits, d_ids, d_w, T, ne, 8, cs, true, 0);
                ck(cudaStreamSynchronize(cs), "k8 none");
                ck(cudaMemcpy(id0.data(), d_ids, n_out * 4, cudaMemcpyDeviceToHost), "id0");
                ck(cudaMemcpy(w0.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "w0");
                basalt::kernels::native_router_multi(d_logits, d_ids, d_w, T, ne, 8, cs, true, 8);
                ck(cudaStreamSynchronize(cs), "k8 token_alpha");
                ck(cudaMemcpy(id1.data(), d_ids, n_out * 4, cudaMemcpyDeviceToHost), "id1");
                ck(cudaMemcpy(w1.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "w1");
                expect(std::memcmp(id0.data(), id1.data(), n_out * 4) == 0 &&
                           std::memcmp(w0.data(), w1.data(), n_out * 4) == 0,
                       "k=8 token_alpha is bitwise identical to none");
            }
        }

        // Edge cases: all-NaN, all -Inf, mixed NaN, all-zero (exact ties -> 0..k-1) -> zero NaN/Inf
        {
            const int T_edge = 4;
            std::vector<float> edge((size_t) T_edge * ne, 0.0f);
            for (int e = 0; e < ne; ++e) edge[(size_t) 0 * ne + e] = std::numeric_limits<float>::quiet_NaN();
            for (int e = 0; e < ne; ++e) edge[(size_t) 1 * ne + e] = -std::numeric_limits<float>::infinity();
            for (int e = 0; e < ne; ++e) edge[(size_t) 2 * ne + e] = (e % 3 == 0) ? std::numeric_limits<float>::quiet_NaN() : -1000.0f;
            for (int e = 0; e < ne; ++e) edge[(size_t) 3 * ne + e] = 0.0f;
            ck(cudaMemcpy(d_logits, edge.data(), edge.size() * 4, cudaMemcpyHostToDevice), "copy edge");
            for (int k : k_list) {
                for (int norm_k : {0, 8}) {
                    const size_t n_out = (size_t) T_edge * k;
                    basalt::kernels::native_router_multi(d_logits, d_ids, d_w, T_edge, ne, k, cs, true, norm_k);
                    ck(cudaStreamSynchronize(cs), "edge native_router_multi");
                    std::vector<int32_t> gi(n_out);
                    std::vector<float> gw(n_out);
                    ck(cudaMemcpy(gi.data(), d_ids, n_out * 4, cudaMemcpyDeviceToHost), "edge ids");
                    ck(cudaMemcpy(gw.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "edge w");
                    for (size_t i = 0; i < n_out; ++i) {
                        expect(gi[i] >= 0 && gi[i] < ne, "edge expert id in bounds");
                        expect(std::isfinite(gw[i]) && gw[i] >= 0.0f, "edge weight finite and non-negative");
                    }
                    // Row 3 (all zeros): ties must pick 0, 1, ..., k-1
                    for (int j = 0; j < k; ++j) expect(gi[(size_t) 3 * k + j] == j, "all-zero tie breaks to lowest index");

                    // Also router_top10 and prefill::route on the same edge cases
                    basalt::kernels::router_top10(d_logits, T_edge, ne, k, d_ids, d_w, cs, true, norm_k);
                    ck(cudaStreamSynchronize(cs), "edge router_top10");
                    ck(cudaMemcpy(gw.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "edge r10 w");
                    for (size_t i = 0; i < n_out; ++i) expect(std::isfinite(gw[i]) && gw[i] >= 0.0f, "router_top10 edge finite");

                    basalt::prefill::route(d_logits, d_ids, d_w, T_edge, ne, k, cs, true, norm_k);
                    ck(cudaStreamSynchronize(cs), "edge prefill::route");
                    ck(cudaMemcpy(gw.data(), d_w, n_out * 4, cudaMemcpyDeviceToHost), "edge pf w");
                    for (size_t i = 0; i < n_out; ++i) expect(std::isfinite(gw[i]) && gw[i] >= 0.0f, "prefill::route edge finite");
                }
            }
        }

        // Disallowed k throws in native_router / native_router_multi
        for (int bad_k : {3, 5, 7, 15, 17}) {
            expect(!basalt::kernels::native_router_supported(ne, bad_k, 0), "disallowed k unsupported");
            bool threw = false;
            try { basalt::kernels::native_router(d_logits, d_ids, d_w, ne, bad_k, cs, 0); }
            catch (const std::invalid_argument&) { threw = true; }
            expect(threw, "native_router rejects disallowed k");
        }

        cudaFree(d_logits);
        cudaFree(d_res);
        cudaFree(d_plan_err);
        cudaFree(d_plan);
        cudaFree(d_ids_raw);
        cudaFree(d_w_raw);
    }
}

void test_combines(cudaStream_t cs) {
    constexpr int kGuard = 64;
    constexpr int64_t N = 2048;  // Qwen4-35B-A3B hidden width
    constexpr int T = 4;
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;

    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    float* d_parts = nullptr;
    float* d_cpu = nullptr;
    float* d_shared = nullptr;
    float* d_w = nullptr;
    float* d_sg = nullptr;
    uint32_t* d_out_raw = nullptr;
    basalt::kernels::DmPlan* d_dm_plan = nullptr;
    unsigned* d_cseen = nullptr;
    uint32_t* h_flag = nullptr;
    uint32_t* m_flag = nullptr;

    ck(cudaMalloc(&d_parts, (size_t) T * 16 * N * 4), "malloc parts");
    ck(cudaMalloc(&d_cpu, (size_t) T * 16 * N * 4), "malloc cpu");
    ck(cudaMalloc(&d_shared, (size_t) T * N * 4), "malloc shared");
    ck(cudaMalloc(&d_w, (size_t) T * 16 * 4), "malloc w");
    ck(cudaMalloc(&d_sg, (size_t) T * 4), "malloc sg");
    ck(cudaMalloc(&d_out_raw, ((size_t) T * N + 2 * kGuard) * 4), "malloc out");
    ck(cudaMalloc(&d_dm_plan, sizeof(basalt::kernels::DmPlan)), "malloc dm_plan");
    ck(cudaMalloc(&d_cseen, 4), "malloc cseen");
    ck(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped), "alloc flag");
    ck(cudaHostGetDevicePointer(&m_flag, h_flag, 0), "dev flag");
    *h_flag = 1u;

    float* d_out = reinterpret_cast<float*>(d_out_raw + kGuard);

    // Prefill combine buffers (BF16)
    uint16_t* d_dm16 = nullptr;
    int32_t* d_slot = nullptr;
    uint16_t* d_sh16 = nullptr;
    uint16_t* d_bo16 = nullptr;
    ck(cudaMalloc(&d_dm16, (size_t) T * 16 * N * 2), "malloc dm16");
    ck(cudaMalloc(&d_slot, (size_t) T * 16 * 4), "malloc slot");
    ck(cudaMalloc(&d_sh16, (size_t) T * N * 2), "malloc sh16");
    ck(cudaMalloc(&d_bo16, (size_t) T * N * 2), "malloc bo16");

    for (int k : {4, 6, 8, 12, 16}) {
        std::vector<float> h_parts((size_t) T * k * N);
        std::vector<float> h_cpu((size_t) T * k * N);
        std::vector<float> h_shared((size_t) T * N);
        std::vector<float> h_w_none((size_t) T * k);
        std::vector<float> h_w_alpha((size_t) T * k);
        std::vector<float> h_sg(T);
        for (float& x : h_parts) x = dist(rng);
        for (float& x : h_cpu) x = dist(rng);
        for (float& x : h_shared) x = dist(rng);
        for (int t = 0; t < T; ++t) {
            h_sg[t] = 0.7f + 0.1f * t;
            float s = 0.0f;
            for (int j = 0; j < k; ++j) {
                h_w_none[(size_t) t * k + j] = 0.05f + 0.02f * (float) (k - j);
                s += h_w_none[(size_t) t * k + j];
            }
            const float alpha = (k < 8) ? 0.72f : (k > 8 ? 1.28f : 1.0f);
            for (int j = 0; j < k; ++j) {
                h_w_none[(size_t) t * k + j] /= s;
                h_w_alpha[(size_t) t * k + j] = h_w_none[(size_t) t * k + j] * alpha;
            }
        }
        ck(cudaMemcpy(d_parts, h_parts.data(), h_parts.size() * 4, cudaMemcpyHostToDevice), "h2d parts");
        ck(cudaMemcpy(d_cpu, h_cpu.data(), h_cpu.size() * 4, cudaMemcpyHostToDevice), "h2d cpu");
        ck(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * 4, cudaMemcpyHostToDevice), "h2d shared");
        ck(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * 4, cudaMemcpyHostToDevice), "h2d sg");

        // 1) native_moe_combine_multi + canary + CPU parity
        for (int mode = 0; mode < 2; ++mode) {
            const auto& hw = (mode == 0) ? h_w_none : h_w_alpha;
            ck(cudaMemcpy(d_w, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice), "h2d w");
            init_canaries(d_out_raw, kGuard, (size_t) T * N);
            basalt::kernels::native_moe_combine_multi(d_parts, d_w, d_shared, d_out, N, k, T, cs);
            ck(cudaStreamSynchronize(cs), "native_moe_combine_multi");
            expect(check_canaries(d_out_raw, kGuard, (size_t) T * N), "combine OOB canary intact");
            std::vector<float> got((size_t) T * N);
            ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "d2h out");
            double worst = 0.0;
            for (int t = 0; t < T; ++t) {
                for (int64_t c = 0; c < N; ++c) {
                    double ref = 0.0;
                    for (int j = 0; j < k; ++j) ref += (double) h_parts[((size_t) t * k + j) * N + c] * hw[(size_t) t * k + j];
                    ref += (double) h_shared[(size_t) t * N + c];
                    worst = std::max(worst, std::fabs((double) got[(size_t) t * N + c] - ref));
                }
            }
            expect(worst < 1e-4, "native_moe_combine_multi parity");
        }

        // 2) Shared-expert invariance check: with routed parts == 0, none vs token_alpha must be bitwise identical
        ck(cudaMemset(d_parts, 0, h_parts.size() * 4), "zero parts");
        std::vector<float> sh_out0((size_t) T * N), sh_out1((size_t) T * N);
        ck(cudaMemcpy(d_w, h_w_none.data(), h_w_none.size() * 4, cudaMemcpyHostToDevice), "h2d w0");
        basalt::kernels::native_moe_combine_multi(d_parts, d_w, d_shared, d_out, N, k, T, cs);
        ck(cudaStreamSynchronize(cs), "sh0");
        ck(cudaMemcpy(sh_out0.data(), d_out, sh_out0.size() * 4, cudaMemcpyDeviceToHost), "d2h sh0");
        ck(cudaMemcpy(d_w, h_w_alpha.data(), h_w_alpha.size() * 4, cudaMemcpyHostToDevice), "h2d w1");
        basalt::kernels::native_moe_combine_multi(d_parts, d_w, d_shared, d_out, N, k, T, cs);
        ck(cudaStreamSynchronize(cs), "sh1");
        ck(cudaMemcpy(sh_out1.data(), d_out, sh_out1.size() * 4, cudaMemcpyDeviceToHost), "d2h sh1");
        expect(std::memcmp(sh_out0.data(), sh_out1.data(), sh_out0.size() * 4) == 0,
               "shared expert output is invariant under token_alpha");
        ck(cudaMemcpy(d_parts, h_parts.data(), h_parts.size() * 4, cudaMemcpyHostToDevice), "restore parts");

        // 3) dec_moe_combine (exercises dm_combine4_kernel<10> for k<=10 and dm_combine4_kernel<16> for k=12,16 with WAITC+TAG)
        basalt::kernels::DmPlan hp{};
        hp.counts[0] = 0; hp.counts[1] = 0; hp.counts[2] = 0; hp.counts[3] = 1;  // has CPU entries -> WAITC active
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < k; ++j) hp.kind[t * k + j] = (j % 3 == 0) ? -1 : 0;  // mix VRAM(0) and CPU(-1)
        }
        ck(cudaMemcpy(d_dm_plan, &hp, sizeof(hp), cudaMemcpyHostToDevice), "h2d dm_plan");
        ck(cudaMemset(d_cseen, 0, 4), "zero cseen");
        ck(cudaMemcpy(d_w, h_w_alpha.data(), h_w_alpha.size() * 4, cudaMemcpyHostToDevice), "h2d w alpha");
        init_canaries(d_out_raw, kGuard, (size_t) T * N);
        basalt::kernels::dec_moe_combine(d_parts, d_cpu, d_cpu, d_dm_plan, d_w, d_shared, d_out, N, k, T,
                                         nullptr, nullptr, 1u, cs, false, m_flag, m_flag, d_cseen, d_sg);
        ck(cudaStreamSynchronize(cs), "dec_moe_combine");
        expect(check_canaries(d_out_raw, kGuard, (size_t) T * N), "dec_moe_combine OOB canary intact");
        std::vector<float> dm_got((size_t) T * N);
        ck(cudaMemcpy(dm_got.data(), d_out, dm_got.size() * 4, cudaMemcpyDeviceToHost), "d2h dm_out");
        double dm_worst = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int64_t c = 0; c < N; ++c) {
                double ref = 0.0;
                for (int j = 0; j < k; ++j) {
                    const float val = (hp.kind[t * k + j] < 0) ? h_cpu[((size_t) t * k + j) * N + c]
                                                               : h_parts[((size_t) t * k + j) * N + c];
                    ref += (double) val * h_w_alpha[(size_t) t * k + j];
                }
                ref += (double) h_shared[(size_t) t * N + c] * (double) h_sg[t];
                dm_worst = std::max(dm_worst, std::fabs((double) dm_got[(size_t) t * N + c] - ref));
            }
        }
        expect(dm_worst < 1e-4, "dec_moe_combine parity (incl. k=12,16 WAITC+TAG)");

        // 4) prefill::moe_combine and prefill::moe_combine16
        std::vector<int32_t> h_slot((size_t) T * k);
        std::iota(h_slot.begin(), h_slot.end(), 0);
        std::vector<uint16_t> h_dm16((size_t) T * k * N), h_sh16((size_t) T * N);
        for (size_t i = 0; i < h_dm16.size(); ++i) h_dm16[i] = f32_to_bf16(h_parts[i]);
        for (size_t i = 0; i < h_sh16.size(); ++i) h_sh16[i] = f32_to_bf16(h_shared[i]);
        ck(cudaMemcpy(d_slot, h_slot.data(), h_slot.size() * 4, cudaMemcpyHostToDevice), "h2d slot");
        ck(cudaMemcpy(d_dm16, h_dm16.data(), h_dm16.size() * 2, cudaMemcpyHostToDevice), "h2d dm16");
        ck(cudaMemcpy(d_sh16, h_sh16.data(), h_sh16.size() * 2, cudaMemcpyHostToDevice), "h2d sh16");

        basalt::prefill::moe_combine(d_parts, d_slot, d_w, d_sh16, d_sg, d_bo16, T, k, cs);
        ck(cudaStreamSynchronize(cs), "prefill::moe_combine");
        basalt::prefill::moe_combine16(d_dm16, d_slot, d_w, d_sh16, d_sg, d_bo16, T, k, cs);
        ck(cudaStreamSynchronize(cs), "prefill::moe_combine16");
        std::vector<uint16_t> got_bo16((size_t) T * N);
        ck(cudaMemcpy(got_bo16.data(), d_bo16, got_bo16.size() * 2, cudaMemcpyDeviceToHost), "d2h bo16");
        double pf_worst = 0.0;
        for (int t = 0; t < T; ++t) {
            const float sgv = 1.0f / (1.0f + std::exp(-h_sg[t]));
            for (int64_t c = 0; c < N; ++c) {
                float s = 0.0f;
                for (int j = 0; j < k; ++j)
                    s = std::fma(h_w_alpha[(size_t) t * k + j], bf16_to_f32(h_dm16[((size_t) t * k + j) * N + c]), s);
                const float ref = bf16_to_f32(f32_to_bf16(s + bf16_to_f32(h_sh16[(size_t) t * N + c]) * sgv));
                pf_worst = std::max(pf_worst, std::fabs((double) bf16_to_f32(got_bo16[(size_t) t * N + c]) - (double) ref));
            }
        }
        expect(pf_worst < 2e-2, "prefill::moe_combine16 parity");
    }

    // Disallowed k > 16 throws in native_moe_combine / dec_moe_combine
    {
        bool t1 = false, t2 = false, t3 = false;
        try { basalt::kernels::native_moe_combine(d_parts, d_w, d_shared, d_out, N, 17, cs); }
        catch (const std::invalid_argument&) { t1 = true; }
        try { basalt::kernels::native_moe_combine_multi(d_parts, d_w, d_shared, d_out, N, 17, 1, cs); }
        catch (const std::invalid_argument&) { t2 = true; }
        try {
            basalt::kernels::dec_moe_combine(d_parts, d_cpu, d_cpu, d_dm_plan, d_w, d_shared, d_out, N, 17, 1,
                                             nullptr, nullptr, 1u, cs);
        } catch (const std::invalid_argument&) { t3 = true; }
        expect(t1 && t2 && t3, "combine rejects k=17");
    }

    cudaFree(d_parts);
    cudaFree(d_cpu);
    cudaFree(d_shared);
    cudaFree(d_w);
    cudaFree(d_sg);
    cudaFree(d_out_raw);
    cudaFree(d_dm_plan);
    cudaFree(d_cseen);
    cudaFreeHost(h_flag);
    cudaFree(d_dm16);
    cudaFree(d_slot);
    cudaFree(d_sh16);
    cudaFree(d_bo16);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream create");
    test_routers(cs);
    test_combines(cs);
    cudaStreamDestroy(cs);
    std::printf("qwen4exp_expert_k_parity: %d failure(s)\n", g_fail);
    return g_fail ? 1 : 0;
}
