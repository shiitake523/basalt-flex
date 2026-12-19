#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    const bool ok = run.execute();
    if (!ok) {
        // Early return skips Run::finish(); Chunk has already unwound and joined the
        // issuer thread while Run's OnDevice guard is still active. Drain all prefill
        // streams so callers can safely refill borrowed cache slots, preserving the first error.
        auto drain = [&](cudaStream_t stream) {
            const cudaError_t st = cudaStreamSynchronize(stream);
            if (st != cudaSuccess) {
                if (err.empty()) err = std::string("prefill: ") + cudaGetErrorString(st);
                (void) cudaGetLastError();
            }
        };
        drain(run.m.cs);
        if (run.m.copy != nullptr) drain(run.m.copy);
        if (run.m.cpu_s != nullptr) drain(run.m.cpu_s);
        if (run.m.dq_s != nullptr) drain(run.m.dq_s);
    }
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed on a thread beside the first chunk
    // (P7-N2-4R-2A: the warms run one at a time and only with room above the reserve - warm_gate.hpp; the row counts
    // the start warmed are marked done there, so none is skipped here by number)
    if (ple_batch) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        basalt::prefill::Gemm::WarmPlan plan;
        plan.tokens = n;
        plan.sb_max = sb_max;
        plan.region_bytes = (uint64_t) m.region_bytes;
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) plan.chunk_lens.push_back(chunk_len(c0));
        basalt::prefill::Gemm::warm_ple_products(basalt::prefill::warm::sub_batch_rows(plan.chunk_lens, sb_max), &plan);
    }
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        // a warm beside the chunks that met a fatal CUDA error: the context is lost, the engine stops (as the kernels'
        // own checks do)
        basalt::prefill::Gemm::exit_if_ple_warm_fatal("prefill");
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    for (int64_t l = LB; l < LE; ++l) {
        // Cancellation after start_stream must unwind the issuer before run_impl drains its streams.
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        if (!layer(l)) return false;
    }
    return true;
}

}  // namespace basalt::prefill
