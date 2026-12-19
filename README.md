# Basalt-Flex for Windows on 12 GiB GPUs (Source Preview)

This is an unofficial fork of [jesdga95/basalt](https://github.com/jesdga95/basalt), the MIT-licensed inference engine by Jesús Gulfo. It extends Basalt `v0.7.1` (`7f065b40`) for Qwen4 MoE (`qwen4exp`) on Windows 11 with a 12 GiB GPU (RTX 5070) and 32 GiB of RAM, incorporating selected safety and performance backports through upstream `v0.9.0`.

[日本語](README_JA.md) · [Benchmarks and limitations](docs/FORK_BENCHMARKS.md) · [Original README](https://github.com/jesdga95/basalt/blob/7f065b409ba365db6a44ad12d9b7e2fac203439d/README.md)

## Verification scope

- **Verified on this published revision (`qwen4exp`, Windows 11, RTX 5070 12 GiB at 250 W stock power limit, 32 GiB RAM, single active request):**
  - Full 3-seed × 12-condition speed/accuracy comparison against the official prebuilt Windows release of upstream **Basalt `v0.9.0` (`e013a79b`)** on a custom 20-task suite (720 responses).
  - 16k and 32k long-context extraction across 3 consecutive rounds with elastic KV and low-pinned auto-prefill capping enabled.
  - Single-process live VRAM/RAM resizing (`/v1/vram`, `/v1/ram`), background mid-decode RAM growth (`POST /v1/ram/grow`, Mode B under DFlash2 `spec=8` with automatic tier-aware guard), mid-decode RAM shrink (`RAM_MID`), zero-command `RAM_FREE` deferred-free completion notices, busy HTTP 409 guard, and idle expert-count round-trip switching (`8 → 6 → 4 → 8`) with zero model reloads.
  - DFlash2 phase-boundary sampling (`thinking_sampling` / `answer_sampling`) and CPU/CUDA parity regression suites (134 CTest CPU tests, 49 GPU parity/regression targets, 393/394 Python `serve` unit tests; the 1 skipped check is the extensionless `bin/basalt` lookup on Windows, verified separately against `bin/basalt.exe` with 115/115 flags matching).
- **Not verified as part of this published release:**
  - Upstream `basalt-bench` ABBA alternating runs or the upstream BF16-reference quality suite (`KLD`, `top-1` agreement, `PPL ratio`), including KLD impact of reduced active expert counts (`k=6`, `k=4`).
  - Long-duration autonomous memory arbitration, concurrent multi-request serving (`--max-running > 1`), or simultaneous coexistence with external GPU applications / multimodal retrieval pipelines.
  - General model-quality improvement or non-inferiority across standardized public leaderboards.

## Measured highlights (3-seed comparison vs. official upstream `v0.9.0`)

Measured on Windows 11, Core i7-14700, RTX 5070 (12 GiB, 250 W stock power limit, driver 610.88), 32 GiB RAM with Qwen4-35B-A3B-Uncensored-NVFP4, DFlash2 (`spec=8`), `ctx=65536` INT8 KV, `resident-budget-gib=1.0`, `vram-reserve-mib=1536`, `reasoning_effort=high`, and 20 custom high-difficulty tasks repeated over 3 seeds (`42, 101, 202` = 60 tasks/condition). Shared upstream-supported `--exp` flags (`hc_pf_next=1,head_pf=8,commit_early=1`) were aligned on both binaries; the fork enabled its published fork-only flags (`elastic_kv_vram=1,solo_stage=0,df_rule=0,nvfp4_tc_mix=1,ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25`) and default-on tier-aware swapping. Zero task errors, zero CUDA errors, and zero unintended graph recaptures across all 720 Part 1 responses.

### Engine / configuration gain (same active experts `k=8`, same sampling)

| Configuration | Pass (60) | Decode mean | vs. `v0.9.0` | 3-seed range | Token-weighted | Wall / run | s / correct | Notes |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Official `v0.9.0` (`k=8, off`) | 42/60 (70.0%) | 189.7 tok/s | baseline | 181.7–195.1 | 196.8 tok/s | 251.2 s | 17.94 | Prebuilt `v0.9.0` (`e013a79b`), shared `--exp` |
| **Fork `k=8, off`** | **42/60 (70.0%)** | **255.7 tok/s** | **+34.8%** | **248.6–260.8** | **265.3 (+34.8%)** | **173.3 s** | **12.38** | Same `k=8` & sampling; published fork config |

### Optional active-expert reduction / expansion (`k ≠ 8`, approximate speed–quality trade-off)

Changing `k` alters the model computation (fewer or more routed experts per token) and is **not** a pure engine-only speedup.

| Configuration | Pass (60) | Decode mean | vs. `v0.9.0` | 3-seed range | Token-weighted | Wall / run | s / correct | Notes |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Fork `k=6, precise` (`token_alpha`)** | **42/60 (70.0%)** | **310.9 tok/s** | **+63.9%** | **308.4–312.9** | **321.1 (+63.2%)** | **163.0 s** | **11.65** | Best overall efficiency (-35.1% s/correct) |
| Fork `k=4, balanced` (`token_alpha`) | 46/60 (76.7%) | 325.4 tok/s | +71.6% | 320.7–329.7 | 321.4 (+63.3%) | 226.6 s | 14.78 | Highest pass count here (within noise; longer traces) |
| Fork `k=4, precise` (`token_alpha`) | 41/60 (68.3%) | 343.3 tok/s | +81.0% | 333.5–349.6 | 347.4 (+76.5%) | 205.6 s | 15.05 | Fastest decode; longer traces |
| Fork `k=12, precise` (`token_alpha`) | 34/60 (56.7%) | 208.3 tok/s | +9.8% | 204.5–210.6 | 218.3 (+11.0%) | 175.7 s | 15.50 | Experimental (`k=12/16` reduced accuracy) |

- **How to read the tables:** The same-`k` (`k=8, off`) speedup (**+34.8%**) reflects the **published fork configuration as a whole** (including fork-only Windows AVX2/VNNI NVFP4 CPU kernels, elastic KV, and tier-aware swapping), not an isolated ablation of any single change. Excluding `M1` (where `v0.9.0` showed ~10 s cold TTFT across all 3 seeds), the 19-task mean decode remains **+31.5%** at `k=8, off` (`256.4` vs. `195.0 tok/s`) and **+60.2%** at `k=6, precise` (`312.3 tok/s`). Official `v0.9.0` folds short prompts into decode windows (`--short-read`), so short-prompt prefill rates are omitted from Part 1 and compared cleanly on long contexts in Part 2.
- **Statistical uncertainty on pass counts:** On 60 trials (20 custom tasks repeated across 3 seeds, so trials are correlated by task), `42/60` (`70.0%`) has a wide 95% confidence interval (~58%–80%), and differences such as `46/60` vs. `42/60` are **not statistically significant** (`p ≈ 0.4`). Pass counts do **not** prove general capability improvement or non-inferiority; verify on your own prompts before reducing `k`.
- **Initial GPU expert slots:** At `k=8, off`, the fork started Part 1 with 3,726–3,736 slots vs. 3,387–3,397 for `v0.9.0` across the three seeds. Part 2 started with 3,728 vs. 3,389. The difference was **+339 slots** in each paired run.
- **Long context (16k / 32k, 3 consecutive rounds each):** All three tested configurations passed **6/6 (100%)**. Low-pinned bare `--prefill auto` capping (`16384` tokens → `11008 × 3` at 32k) brought Fork 32k prefill to parity/slightly above `v0.9.0` (3-round mean **11,645 / 11,790** vs. **11,351 tok/s**). For total wall time, **`k=6, precise`** beat `v0.9.0` on both lengths (16k mean **3.45 vs. 4.10 s**, median **3.21 vs. 3.84 s**; 32k mean **3.84 vs. 3.96 s**, median **3.80 vs. 3.89 s**). **`k=8, off`** was faster at 16k (mean **3.88 vs. 4.10 s**) and slower at 32k (mean **4.51 vs. 3.96 s**) due to lower long-context decode (`176.2` vs. `215.0 tok/s`), while `v0.9.0` kept higher 16k prefill (3-round mean, including R1, `9,453` vs. `7,387 tok/s`).
- **Single-process elasticity & all-in-one verification (0 reloads):**
  - Freed **+1,536 MiB** NVML VRAM in 119.0 ms and restored **3,654 / 3,658 expert-cache slots (99.89% slot-count recovery)** in 280.8 ms (post-recovery probe `264.0 tok/s`, PASS).
  - Applied **two mid-decode `RAM_MID_GROW` expansions** (Mode B, 64 MiB each, 37 experts per grow, `use_permille=997`, automatic `guard_swaps=96`, start pauses **6.12 / 4.94 ms**, publish pauses **8.64 / 6.20 ms**, both natural `stop` and verified correct).
  - Switched active routed experts **`8 → 6 → 4 → 8`** in **231.4 / 241.3 / 252.8 ms** on the same process (`3,654` slots preserved, 24 planned switch graph rebuilds, 0 unexpected inference recaptures, all probes PASS).
  - Expanded RAM by **+8,008 MiB** (`10,239 MiB` resident, `0.0%` SSD misses), rejected busy `if_idle=true` with HTTP 409, shrank **-2,134 MiB** mid-decode via `RAM_MID` (`1` decode boundary, `41.3 ms` max pause), observed `ram_pending_free_mib` drop **`1,628 → 0 MiB`** via real-pipe `RAM_FREE` notice with **0 subsequent memory commands**, and shrank to the exact fixed floor (**`2,105 MiB`**, `ram_resident == ram_physical == ram_fixed`, `0 MiB` dynamic, process WS `-6,814 MiB`).

See [docs/FORK_BENCHMARKS.md](docs/FORK_BENCHMARKS.md) for all 12 conditions, per-category scores, methodology, earlier ablations, and limitations.

## Build and run

Use an x64 VS 2022 Developer PowerShell with MSVC 19.44+, Ninja, CMake 3.24+, CUDA 13.0, and an active Python 3.12+ environment. Supply a compatible [Qwen4 pack with DFlash2](docs/models/qwen4-35b-a3b.md) as `models/model.basalt`. The repository ships neither weights nor CUDA DLLs.

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build --parallel
python -m pip install -r requirements.txt
.\bin\basalt.exe serve .\models\model.basalt --alias demo --max-running 1 --max-context 65536 --kv int8 --drafter dflash2 --spec 8 --suffix-draft 0 --resident-experts --resident-budget-gib 1.0 --vram-elastic --vram-reserve-mib 1536 --adapt-swaps 160 --expert-count 8 --expert-norm none --exp "elastic_kv_vram=1,solo_stage=0,df_rule=0,hc_pf_next=1,head_pf=8,commit_early=1,nvfp4_tc_mix=1,ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25"
```

Reduce `--max-context` if memory is tight. Run the remaining examples in order in a second PowerShell window. If you started the server with `--api-key <key>`, set `$env:BASALT_API_KEY` in that window to the same key before running the examples. Otherwise leave it unset. Use the loopback URL printed at startup.

## 1. Switch routed experts between requests

Start at the trained count of 8. Try 6 (`token_alpha`) for the best measured speed/efficiency trade-off on 12 GiB GPUs, or 4 for higher decode throughput, then verify quality on your own prompts. Counts 12 and 16 are experimental (`k=12/16` reduced accuracy in 3-seed testing). Query `GET /v1/status` for `expert_switch`, `allowed_expert_counts`, `expert_count` and `expert_norm`.

```powershell
$base = Read-Host 'Server URL without trailing slash'
$headers = @{}
if ($env:BASALT_API_KEY) {
    $headers.Authorization = "Bearer $env:BASALT_API_KEY"
}
Invoke-RestMethod "$base/v1/status" -Headers $headers
function Send-BasaltRequest($route, $body) {
    Invoke-RestMethod "$base$route" -Headers $headers -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 6)
}
Send-BasaltRequest '/v1/expert' @{expert_count=6; expert_norm='token_alpha'}
```

`POST /v1/expert` returns 409 while busy (including during an active `RAM_MID_GROW`). A switch takes ~200–250 ms in recorded runs. It keeps weights loaded, clears KV, GDN and DFlash2 state, and rebuilds count-dependent workspaces and graphs. Resend the conversation after switching. Repeating the current settings is a no-op.

At startup use `--expert-count 6 --expert-norm token_alpha` for the same choice. With normalized routing, `none` divides by the selected top-k probability mass; `token_alpha` uses the trained top-eight mass with a numerical floor, leaves the shared expert unchanged, and takes the original path at `k=8`.

## 2. Sample reasoning and answers separately

Phase sampling is off unless requested. Check `phase_sampling` in status. The example uses the **precise** recipe (`T=0.6` thinking, greedy answers) from the 3-seed benchmark. For **balanced**, set thinking temperature to 1.0 and answer temperature to 0.2 with `top_p=0.9` and `top_k=20`. These names describe recipes, not API fields.

```powershell
$phase = @{
    model='demo'
    thinking_sampling=@{temperature=0.6; top_p=0.95; top_k=20}
    answer_sampling=@{temperature=0.0}
}
$prompt = 'Give a short proof that the square of an odd number is odd.'
Send-BasaltRequest '/v1/chat/completions' ($phase + @{messages=@(@{role='user'; content=$prompt})})
Send-BasaltRequest '/v1/responses' ($phase + @{input=$prompt})
Send-BasaltRequest '/v1/expert' @{expert_count=8; expert_norm='none'}
```

The model must encode `</think>` as one token. DFlash2 truncates the speculative window at that boundary before committing, keeping grammar, KV, GDN and RNG state aligned with accepted tokens. With thinking off, sampling starts in the answer phase. Keep `seed` at request level.

## 3. Limit SSD traffic and cap low-pinned prefill loans

- **Tier-aware swapping (on by default):** Hysteresis favors RAM-resident candidates over expensive SSD promotions, with two-pointer victim pairing and `adapt_ssd_cap=48` per round. Override with `--exp adapt_ssd_cap=32` or restore legacy behavior with `--exp adapt_tier_aware=0`.
- **Low-pinned auto-prefill cap (on by default for bare `--prefill auto`):** On a single GPU where fewer than 50% of off-VRAM expert bytes are page-locked in RAM, bare `--prefill auto` caps the auto chunk ceiling at `16384` tokens to avoid excessive pageable H2D cache refills during 32k+ prompts. Explicit `--prefill auto:N` or `--prefill N` is never overridden; set `--exp prefill_low_pin_cap=0` to disable.

## 4. Share memory, grow RAM mid-decode, and fail closed

```powershell
Send-BasaltRequest '/v1/vram' @{reserve_mib=1536}
Send-BasaltRequest '/v1/ram' @{resident_budget_mib=1024; if_idle=$true}
```

- **Mid-decode RAM shrink (`RAM_MID`):** `POST /v1/ram` with `mid_decode: true` shrinks dynamic RAM regions at decode-window boundaries while keeping the request running; completed deferred frees report automatically via real-pipe `RAM_FREE` notices without needing another command.
- **Mid-decode RAM growth (`POST /v1/ram/grow`):** This endpoint requires `--api-key` authentication, a direct loopback connection and a single engine. During the target inference, read `engine_id`, `request_epoch` and `slot_epoch` from the `ram` section of `GET /v1/status` and submit them before that request finishes. With `--exp ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25` (DFlash2 `spec=8`, 64 MiB chunks; or `spec=0` for 64/128/256 MiB), an authorized client can submit `@{engine_id=...; request_epoch=...; slot_epoch=...; delta_mib=64}` to stage hot SSD experts off the decode thread and publish them at a drained window boundary while respecting 4-axis safety floors (RAM, Commit, DXGI, NVML VRAM). Under `adapt_tier_aware=1`, `ram_grow_bg_guard_swaps` automatically defaults to `ssd_cap * 2` (`96`) with starvation retry; explicit values keep exact legacy behavior. Partial or mismatched `ram_mid_grow*` flags emit a single startup warning.
- **Fail-closed safety:** Failed adaptive DMA triggers rollback, a fatal CUDA error latches and blocks further work, and `--no-autoload` gates `POST /load` with one-use HMAC tokens. See [memory controls and the load gate](docs/running.md).
- **Autonomous scaling companion:** The engine exposes memory-control primitives only (`ram_grow_bg=2` is a background-staging mode, not an auto-scaler); for external, fail-closed automatic RAM/VRAM scaling with Windows Job Object lifecycle coupling, see [basalt-flex-governor](https://github.com/shiitake523/basalt-flex-governor).

## Origins and license

Copyright (c) 2026 Jesús Gulfo. This fork retains the upstream MIT license and notices. Upstream GitHub Actions workflows and composite actions were removed from this fork; `.github/FUNDING.yml` is intentionally kept unchanged so sponsorship links point directly to the upstream Basalt author (`jesdga95`).

Selected fixes and Qwen4 optimizations incorporated from [jesdga95/basalt](https://github.com/jesdga95/basalt):
- Core/P7 backports: [0d788e5a](https://github.com/jesdga95/basalt/commit/0d788e5aad0853c6c64ae34d3b0d1d24f31d2a15), [0d61bea7](https://github.com/jesdga95/basalt/commit/0d61bea73a034589a2e6c376fade515d32302c50), [80b9e531](https://github.com/jesdga95/basalt/commit/80b9e531f6c62ac4a2ca9a44adde1b8c52eae43d).
- Safety backports (`v0.7.2`–`v0.9.0`): [a3df5333](https://github.com/jesdga95/basalt/commit/a3df53336497a3665cd44c4be17549a69596e2ab), [4c428c48](https://github.com/jesdga95/basalt/commit/4c428c48f732f55b487a0b30689f13f8c934cf0f), [6fac32c4](https://github.com/jesdga95/basalt/commit/6fac32c42488e0fb92eb20a551089ff411fb62c8), [e2f13755](https://github.com/jesdga95/basalt/commit/e2f13755095d7883a490163f0adcceb1f6c275fa), [6b27be6b](https://github.com/jesdga95/basalt/commit/6b27be6b2a36c7bd26e6d7637e91ae0309983fd6), [edbfb942](https://github.com/jesdga95/basalt/commit/edbfb9420b0dd645a6450ba6ae40431ca461ec99), [2aa1cd51](https://github.com/jesdga95/basalt/commit/2aa1cd51fb34f6f65b1eeb0e96a6c19e94245c24), [9029e2f4](https://github.com/jesdga95/basalt/commit/9029e2f41a0c9c18cf7d12e7b693e2ec22813bd5).
- Performance backports (`v0.7.2`–`v0.9.0`): [a5b10b48](https://github.com/jesdga95/basalt/commit/a5b10b487695d487f7f9069510b37aed53c88fc0), [1692f0b8](https://github.com/jesdga95/basalt/commit/1692f0b8024ae0b58011380e47706cef48c6cd52), [61a5d094](https://github.com/jesdga95/basalt/commit/61a5d094a0a8ca37a654e5d84d253746058430b8), [402894d2](https://github.com/jesdga95/basalt/commit/402894d2f0c70301fc6bd1adf58d6350bb40f645), [2ec1fc55](https://github.com/jesdga95/basalt/commit/2ec1fc55a052b36745c7366132986fcbcd3c4b9f), [782ad301](https://github.com/jesdga95/basalt/commit/782ad301870ffbb3c435694ff10961037a8f00d9), [cbce76dc](https://github.com/jesdga95/basalt/commit/cbce76dc88906953d61be963c754a94f1d1860b9), [e11e3d5b](https://github.com/jesdga95/basalt/commit/e11e3d5bfe82f79a2e51f8ce56d8fd03e914eff1), [0122dec3](https://github.com/jesdga95/basalt/commit/0122dec33a4992302d44dfd0a0caf9b38f0d70ba), [ead82fcd](https://github.com/jesdga95/basalt/commit/ead82fcd94d6d1c22c3ccdf876e74e3735a4faf7), [007731b7](https://github.com/jesdga95/basalt/commit/007731b70f02ef0e036abf8fd9b6dc5301442f4c), [d77a9777](https://github.com/jesdga95/basalt/commit/d77a97776e45af676945f3bd8df5d1d20811bc46).

The C++/CUDA routing correction follows Ebing & Glavaš, [Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs](https://aclanthology.org/2026.emnlp-main.2389/) (EMNLP 2026). Increasing the count beyond training is a separate experiment. See the [related discussion](https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc). No Gist code or paper PDF is distributed here.

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [Upstream](https://github.com/jesdga95/basalt) · [Configuration](docs/configuration/index.md)
