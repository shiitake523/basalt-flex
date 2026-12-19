// tests/models/qwen4exp/kernels/hc_fp8_mix_ref_parity.cpp - the hyper-connection read at the 2048-wide shape (hc_fp8_mix.cu)
// with its real geometry (4 streams of 2048, rank 256, E4M3 rows with a BF16 scale a row) and random inputs, in every
// combine mode with and without the injection rows:
//   - every width 1..8 (the stream route, then the encoded route) against a CPU double reference that rounds
//     where the read rounds (BF16 normalized rows, E4M3 activations per K segment, the E4M3 rank vector);
//   - width invariance, bitwise: a token's outputs at every width (either route) equal its outputs alone, and an
//     in-place read (R_out == R) equals the out-of-place one;
//   - the dispatch's own q8_1 rows at every width 1..8, byte for byte against the returned mixed rows quantized apart,
//     and nothing written past the window's rows;
// --dump FILE writes every read's outputs (all modes, widths and tokens, in a fixed order); --compare FILE checks this
// build's outputs against such a file bit for bit, so one build's file is the reference for another.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                                      \
    do {                                                                                                           \
        const cudaError_t e_ = (x);                                                                                \
        if (e_ != cudaSuccess) {                                                                                   \
            std::printf("CUDA error %s at %s:%d: %s\n", cudaGetErrorString(e_), __FILE__, __LINE__, #x);           \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

namespace basalt::kernels::hc_test {

constexpr int kDownParts = 16, H = 2048, S4 = 4, D = H*S4, LR = 256, TM = 8, CK_PARTS = 8;

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

// ---- host rounding --------------------------------------------------------------------------------------------------

uint16_t bf16_bits(double x) {
    const float f = (float) x;   // inputs here are representable or only feed an RNE below
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
double bf16_val(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double bf16_round(double x) {   // RNE to 8 significant bits from the exact value
    if (x == 0) return 0;
    int e;
    const double m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(std::ldexp(m, 8)), e - 8);
}

double g_e4m3[127];   // the non-negative E4M3 values by code
void e4m3_init() {
    for (int c = 0; c < 127; ++c) {
        const int e = c >> 3, m = c & 7;
        g_e4m3[c] = e == 0 ? std::ldexp(m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    }
}
// RNE, saturating at 448
uint8_t e4m3_code(double x) {
    const uint8_t sign = x < 0 ? 0x80 : 0;
    const double a = std::fabs(x);
    if (a >= 448) return sign | 126;
    const int hi = (int) (std::upper_bound(g_e4m3, g_e4m3 + 127, a) - g_e4m3);   // g_e4m3[hi - 1] <= a < g_e4m3[hi]
    const int lo = hi - 1;
    const double dl = a - g_e4m3[lo], dh = g_e4m3[hi] - a;
    const int c = dl < dh ? lo : dh < dl ? hi : (lo % 2 == 0 ? lo : hi);
    return sign | (uint8_t) c;
}
double e4m3_val(uint8_t c) { return (c & 0x80 ? -1.0 : 1.0) * g_e4m3[c & 0x7f]; }
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---- data -----------------------------------------------------------------------------------------------------------

struct HostWeights {
    std::vector<uint8_t> dc, uc;    // down [LR][D], up [D][LR]
    std::vector<uint16_t> ds, us;   // BF16 row scales
};
struct HostInputs {
    std::vector<float> R, bo, parts, cw, shared, inj, wn;
    std::vector<uint16_t> winj;   // [4][D]
};

void quantize_rows(std::mt19937& rng, float sd, int rows, int cols, std::vector<uint8_t>& codes, std::vector<uint16_t>& scales) {
    std::normal_distribution<float> nd(0.f, sd);
    codes.resize((size_t) rows * cols);
    scales.resize(rows);
    std::vector<double> w(cols);
    for (int r = 0; r < rows; ++r) {
        double mx = 0;
        for (auto& x : w) mx = std::max(mx, std::fabs(x = nd(rng)));
        scales[r] = bf16_bits(mx / 448);
        const double s = bf16_val(scales[r]);
        for (int c = 0; c < cols; ++c) codes[(size_t) r * cols + c] = e4m3_code(w[c] / s);
    }
}

struct Ref {
    std::vector<double> Rout, mixed, inject, inject_mag;
};

// One token through the read in double, rounding at the read's rounding points.
Ref reference(const HostInputs& in, const HostWeights& w, Mode mode, bool inject, int t) {
    Ref r;
    r.Rout.resize(D);
    r.mixed.assign(H, 0);
    r.inject.assign(S4, 0);
    r.inject_mag.assign(S4, 0);
    std::vector<double> xn(D);
    for (int s = 0; s < S4; ++s) {
        const double gate = 2 * sigm(in.inj[t * S4 + s] / 4.0);
        double sum = 0;
        for (int d = 0; d < H; ++d) {
            double v = in.R[((size_t) t * S4 + s) * H + d];
            if (mode == Mode::Block) v += (double) in.bo[(size_t) t * H + d] * gate;
            if (mode == Mode::Parts) {
                double b = in.shared[(size_t) t * H + d];
                for (int j = 0; j < CK_PARTS; ++j)
                    b += (double) in.cw[t * CK_PARTS + j] * in.parts[((size_t) t * CK_PARTS + j) * H + d];
                v += b * gate;
            }
            r.Rout[s * H + d] = v;
            sum += v * v;
        }
        const double inv = 1.0 / std::sqrt(sum / H + 1e-6);
        for (int d = 0; d < H; ++d) xn[s * H + d] = bf16_round(r.Rout[s * H + d] * inv * in.wn[s * H + d]);
    }
    if (inject)
        for (int j = 0; j < S4; ++j)
            for (int k = 0; k < D; ++k) {
                const double p = xn[k] * bf16_val(in.winj[(size_t) j * D + k]);
                r.inject[j] += p;
                r.inject_mag[j] += std::fabs(p);
            }
    constexpr int Seg = D / kDownParts;
    std::vector<double> xq(D), sc(kDownParts);
    for (int p = 0; p < kDownParts; ++p) {
        double mx = 0;
        for (int k = 0; k < Seg; ++k) mx = std::max(mx, std::fabs(xn[p * Seg + k]));
        sc[p] = mx / 448;
        for (int k = 0; k < Seg; ++k) xq[p * Seg + k] = sc[p] > 0 ? e4m3_val(e4m3_code(xn[p * Seg + k] / sc[p])) : 0;
    }
    std::vector<double> lo(LR);
    double lmax = 0;
    for (int row = 0; row < LR; ++row) {
        double acc = 0;
        for (int p = 0; p < kDownParts; ++p) {
            double part = 0;
            for (int k = p * Seg; k < (p + 1) * Seg; ++k) part += xq[k] * e4m3_val(w.dc[(size_t) row * D + k]);
            acc += part * sc[p];
        }
        const double z = acc * bf16_val(w.ds[row]) * .25;
        lo[row] = z * sigm(z);
        lmax = std::max(lmax, std::fabs(lo[row]));
    }
    const double ls = lmax / 448;
    for (auto& v : lo) v = ls > 0 ? e4m3_val(e4m3_code(v / ls)) : 0;
    for (int n = 0; n < D; ++n) {
        double z = 0;
        for (int k = 0; k < LR; ++k) z += lo[k] * e4m3_val(w.uc[(size_t) n * LR + k]);
        z *= ls * bf16_val(w.us[n]);
        r.mixed[n % H] += .25 * xn[n] * sigm(z);
    }
    return r;
}

// ---- device ---------------------------------------------------------------------------------------------------------

template <class T>
T* upload(const std::vector<T>& v) {
    T* p = nullptr;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

struct DevWeights {
    uint8_t *dc, *uc;
    uint16_t *ds, *us;
    float* wn;        // the norm gain
    uint16_t* winj;   // the injection rows
};

struct Dev {
    float *R, *Rw, *bo, *parts, *cw, *shared, *inj, *wn, *Rout, *mixed, *injout;
    uint16_t* winj;
    uint8_t* xq;    // mixed's q8_1 rows [TM][H / 32][36]
    uint8_t* xq2;   // the same rows quantized apart from the read
    std::vector<DevWeights> sets;
};

struct Out {
    std::vector<float> Rout, mixed, inject;
    std::vector<uint8_t> xq;
};
constexpr int kXqRow = H / 32 * 36;

HcFusedArgs args(const Dev& d, int T, Mode mode, bool inject, int tok0, int set, bool in_place) {
    HcFusedArgs a;
    a.T = T;
    a.n_embd = H;
    a.R = (in_place ? d.Rw : d.R) + (size_t) tok0 * D;
    a.R_out = in_place ? d.Rw + (size_t) tok0 * D : d.Rout;
    a.apply = mode != Mode::None;
    a.bo_prev = d.bo + (size_t) tok0 * H;
    if (mode == Mode::Parts) {
        a.c_parts = d.parts + (size_t) tok0 * CK_PARTS * H;
        a.c_w = d.cw + tok0 * CK_PARTS;
        a.c_shared = d.shared + (size_t) tok0 * H;
        a.c_k = CK_PARTS;
    }
    a.inj_prev = d.inj + tok0 * S4;
    a.w_norm = d.sets[set].wn;
    a.w_down = reinterpret_cast<const uint16_t*>(d.sets[set].dc);
    a.w_up = reinterpret_cast<const uint16_t*>(d.sets[set].uc);
    a.w_inject = inject ? d.sets[set].winj : nullptr;
    a.eps = 1e-6f;
    a.inject_out = d.injout;
    a.mixed = d.mixed;
    return a;
}

Out run(const Dev& d, int T, Mode mode, bool inject, int tok0, bool in_place = false) {
    CK(cudaMemset(d.Rout, 0xff, (size_t) TM * D * 4));
    CK(cudaMemset(d.mixed, 0xff, (size_t) TM * H * 4));
    CK(cudaMemset(d.injout, 0xff, (size_t) TM * S4 * 4));
    if (in_place) CK(cudaMemcpy(d.Rw, d.R, (size_t) TM * D * 4, cudaMemcpyDeviceToDevice));
    if (!hc_fp8_mix_read(args(d, T, mode, inject, tok0, 0, in_place), nullptr)) {
        std::printf("hc_fp8_mix_read refused the read\n");
        std::exit(1);
    }
    CK(cudaDeviceSynchronize());
    Out o;
    o.Rout.resize((size_t) T * D);
    o.mixed.resize((size_t) T * H);
    o.inject.resize((size_t) T * S4);
    CK(cudaMemcpy(o.Rout.data(), in_place ? d.Rw + (size_t) tok0 * D : d.Rout, o.Rout.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.mixed.data(), d.mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o.inject.data(), d.injout, o.inject.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}

bool same(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// largest |gpu - ref| over the scale; rms of the differences over the rms of ref
void err(const float* g, const double* r, size_t n, double scale, double& mx, double& rms) {
    double se = 0, sr = 0;
    mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double e = std::fabs(g[i] - r[i]);
        mx = std::max(mx, std::isfinite(g[i]) ? e / scale : INFINITY);
        se += e * e;
        sr += r[i] * r[i];
    }
    rms = std::sqrt(se / std::max(sr, 1e-300));
}

constexpr double kMixedMax = 3e-2, kMixedRms = 1e-2, kRoutMax = 2e-6, kInjectMax = 1e-5;

const char* mode_name(Mode m) { return m == Mode::None ? "none" : m == Mode::Block ? "block" : "parts"; }

cudaStream_t test_stream() {
    static cudaStream_t st = [] {
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        return s;
    }();
    return st;
}

// the outputs filled with `poison` (xq2 with its complement), Rw with the inputs
void clear_outputs(const Dev& d, uint8_t poison) {
    CK(cudaMemset(d.Rout, poison, (size_t) TM * D * 4));
    CK(cudaMemset(d.mixed, poison, (size_t) TM * H * 4));
    CK(cudaMemset(d.injout, poison, (size_t) TM * S4 * 4));
    CK(cudaMemset(d.xq, poison, (size_t) TM * kXqRow));
    CK(cudaMemset(d.xq2, (uint8_t) ~poison, (size_t) TM * kXqRow));
    CK(cudaMemcpy(d.Rw, d.R, (size_t) TM * D * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());   // the reads run on a non-blocking stream
}
// The dispatch's read with its q8_1 rows (hc_fp8_mix_read's own quantization) at T tokens: the mixed rows it returns,
// the q8_1 bytes that differ from those rows quantized apart, and the q8_1 bytes written past the window's rows
struct XqCheck {
    std::vector<float> mixed;
    size_t differ = 0, past = 0;
};
XqCheck dispatch_xq(const Dev& d, int T, Mode mode, bool inject) {
    constexpr uint8_t kPoison = 0xff;
    clear_outputs(d, kPoison);
    HcFusedArgs a = args(d, T, mode, inject, 0, 0, false);
    a.xq = d.xq;
    if (!hc_fp8_mix_read(a, test_stream())) std::exit(1);
    native_quantize_q8_1(d.mixed, d.xq2, H, T, test_stream());
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    XqCheck x;
    x.mixed.resize((size_t) T * H);
    std::vector<uint8_t> got((size_t) TM * kXqRow), apart(got.size());
    CK(cudaMemcpy(x.mixed.data(), d.mixed, x.mixed.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(got.data(), d.xq, got.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(apart.data(), d.xq2, apart.size(), cudaMemcpyDeviceToHost));
    const size_t window = (size_t) T * kXqRow;
    for (size_t i = 0; i < window; ++i) x.differ += got[i] != apart[i];
    for (size_t i = window; i < got.size(); ++i) x.past += got[i] != kPoison;
    return x;
}

int main_(int argc, char** argv) {
    std::string dump, compare;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--compare" && i + 1 < argc) compare = argv[++i];
    }
    int n = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 12) {
        std::printf("hc_fp8_mix_ref_parity: no sm_120 device\n");
        return 77;
    }
    e4m3_init();
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto fill = [&](std::vector<float>& v, size_t count, float sd, float mean = 0) {
        v.resize(count);
        for (auto& x : v) x = mean + sd * nd(rng);
    };
    HostInputs in;
    fill(in.R, (size_t) TM * D, 1.f);
    fill(in.bo, (size_t) TM * H, .5f);
    fill(in.parts, (size_t) TM * CK_PARTS * H, .5f);
    fill(in.cw, (size_t) TM * CK_PARTS, .3f, .1f);
    fill(in.shared, (size_t) TM * H, .3f);
    fill(in.inj, (size_t) TM * S4, 1.f);
    fill(in.wn, D, .1f, 1.f);
    in.winj.resize((size_t) S4 * D);
    for (auto& x : in.winj) x = bf16_bits(.02 * nd(rng));
    HostWeights w;
    quantize_rows(rng, .02f, LR, D, w.dc, w.ds);
    quantize_rows(rng, .1f, D, LR, w.uc, w.us);

    Dev d{};
    d.R = upload(in.R);
    CK(cudaMalloc(&d.Rw, (size_t) TM * D * 4));
    d.bo = upload(in.bo);
    d.parts = upload(in.parts);
    d.cw = upload(in.cw);
    d.shared = upload(in.shared);
    d.inj = upload(in.inj);
    d.wn = upload(in.wn);
    d.winj = upload(in.winj);
    CK(cudaMalloc(&d.Rout, (size_t) TM * D * 4));
    CK(cudaMalloc(&d.mixed, (size_t) TM * H * 4));
    CK(cudaMalloc(&d.injout, (size_t) TM * S4 * 4));
    CK(cudaMalloc(&d.xq, (size_t) TM * kXqRow));
    CK(cudaMalloc(&d.xq2, (size_t) TM * kXqRow));
    const int sets = 1;
    for (int i = 0; i < sets; ++i) {
        DevWeights s{upload(w.dc), upload(w.uc), upload(w.ds), upload(w.us), i == 0 ? d.wn : upload(in.wn),
                     i == 0 ? d.winj : upload(in.winj)};
        hc_fp8_mix_register(s.dc, s.dc, s.ds);
        hc_fp8_mix_register(s.uc, s.uc, s.us);
        d.sets.push_back(s);
    }

    int fails = 0;
    std::vector<float> record;   // every read's outputs in order, for --dump / --compare
    const auto fail = [&](const char* what, Mode mode, bool inject, int T, int t, double a = 0, double b = 0) {
        ++fails;
        std::printf("FAIL %s: mode %s inject %d T %d token %d (%.3g %.3g)\n", what, mode_name(mode), inject, T, t, a, b);
    };
    double worst[4] = {0, 0, 0, 0};   // mixed max, mixed rms, R_out max, inject max
    for (Mode mode : {Mode::None, Mode::Block, Mode::Parts})
        for (bool inject : {false, true}) {
            std::vector<Ref> ref;
            for (int t = 0; t < TM; ++t) ref.push_back(reference(in, w, mode, inject, t));
            std::vector<Out> alone(TM);
            for (int t = 0; t < TM; ++t) alone[t] = run(d, 1, mode, inject, t);
            size_t xq_differ = 0, xq_past = 0;
            for (int T = 1; T <= TM; ++T) {
                const Out o = run(d, T, mode, inject, 0);
                for (const auto* v : {&o.Rout, &o.mixed, &o.inject}) record.insert(record.end(), v->begin(), v->end());
                const XqCheck x = dispatch_xq(d, T, mode, inject);
                xq_differ += x.differ;
                xq_past += x.past;
                if (!same(x.mixed.data(), o.mixed.data(), o.mixed.size())) fail("mixed with q8_1 rows", mode, inject, T, -1);
                if (x.differ + x.past != 0) fail("q8_1 rows", mode, inject, T, -1, (double) x.differ, (double) x.past);
                for (int t = 0; t < T; ++t) {
                    const Ref& r = ref[t];
                    double mx, rms, smax = 0;
                    for (double v : r.mixed) smax = std::max(smax, std::fabs(v));
                    err(&o.mixed[(size_t) t * H], r.mixed.data(), H, smax, mx, rms);
                    worst[0] = std::max(worst[0], mx);
                    worst[1] = std::max(worst[1], rms);
                    if (!(mx <= kMixedMax && rms <= kMixedRms)) fail("mixed vs CPU", mode, inject, T, t, mx, rms);
                    smax = 0;
                    for (double v : r.Rout) smax = std::max(smax, std::fabs(v));
                    err(&o.Rout[(size_t) t * D], r.Rout.data(), D, smax, mx, rms);
                    worst[2] = std::max(worst[2], mx);
                    if (!(mx <= kRoutMax)) fail("R_out vs CPU", mode, inject, T, t, mx);
                    if (inject)
                        for (int j = 0; j < S4; ++j) {
                            const double e = std::fabs(o.inject[t * S4 + j] - r.inject[j]) / r.inject_mag[j];
                            worst[3] = std::max(worst[3], e);
                            if (!(e <= kInjectMax)) fail("inject vs CPU", mode, inject, T, t, e);
                        }
                    // width invariance across both routes: the token's bits alone
                    const Out& base = alone[t];
                    if (!same(&o.mixed[(size_t) t * H], base.mixed.data(), H) ||
                        !same(&o.Rout[(size_t) t * D], base.Rout.data(), D) ||
                        (inject && !same(&o.inject[t * S4], base.inject.data(), S4)))
                        fail("width invariance", mode, inject, T, t);
                }
            }
            std::printf("mode %-5s inject %d: the dispatch's q8_1 rows at T 1..%d, bytes that differ from its mixed rows "
                        "quantized apart: %zu, bytes written past the window: %zu\n", mode_name(mode), inject, TM, xq_differ,
                        xq_past);
        }
    for (int T : {1, 4, 5, 8}) {
        const Out a = run(d, T, Mode::Parts, true, 0), b = run(d, T, Mode::Parts, true, 0, true);
        if (!same(a.mixed.data(), b.mixed.data(), a.mixed.size()) || !same(a.Rout.data(), b.Rout.data(), a.Rout.size()) ||
            !same(a.inject.data(), b.inject.data(), a.inject.size()))
            fail("in-place vs out-of-place", Mode::Parts, true, T, -1);
    }
    std::printf("against the CPU reference, worst: mixed max %.3g (limit %.0e) rms %.3g (limit %.0e), R_out %.3g (limit %.0e), "
                "inject %.3g (limit %.0e)\n",
                worst[0], kMixedMax, worst[1], kMixedRms, worst[2], kRoutMax, worst[3], kInjectMax);
    if (!dump.empty()) {
        FILE* fp = std::fopen(dump.c_str(), "wb");
        if (fp == nullptr || std::fwrite(record.data(), 4, record.size(), fp) != record.size()) ++fails;
        if (fp != nullptr) std::fclose(fp);
        std::printf("dump: %zu values to %s\n", record.size(), dump.c_str());
    }
    if (!compare.empty()) {
        std::vector<float> ref(record.size() + 1);
        FILE* fp = std::fopen(compare.c_str(), "rb");
        const size_t got = fp != nullptr ? std::fread(ref.data(), 4, ref.size(), fp) : 0;
        if (fp != nullptr) std::fclose(fp);
        size_t diff = 0;
        for (size_t i = 0; i < std::min(got, record.size()); ++i) diff += std::memcmp(&ref[i], &record[i], 4) != 0;
        const bool ok = got == record.size() && diff == 0;
        fails += !ok;
        std::printf("compare with %s: %s (%zu of %zu values, %zu differ in bits)\n", compare.c_str(),
                    ok ? "IDENTICAL" : "DIFFERS", got, record.size(), diff);
    }
    std::printf("hc_fp8_mix_ref_parity: %s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}

}  // namespace basalt::kernels::hc_test

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    return basalt::kernels::hc_test::main_(argc, argv);
}
