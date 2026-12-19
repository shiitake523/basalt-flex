# Qwen4 Benchmarks on a 12 GiB GPU

[English guide](../README.md) · [日本語ガイド](../README_JA.md)

This document records two sets of measurements on the same Windows 11 12 GiB VRAM workstation:

1. **Primary 3-seed comparison (Sections 1–3):** Head-to-head measurement of this published fork revision (engine/serve/tests/CMake identical to public commit `8aaba3402`, full `bin/basalt.exe` SHA-256 listed below) against the **official prebuilt Windows release of upstream Basalt `v0.9.0` (`e013a79b`, full archive and binary SHA-256 listed below)** on the same machine and model pack, covering 12 quality/speed conditions × 3 seeds (720 responses), 16k/32k long-context extraction (3 consecutive rounds each), and single-process live VRAM/RAM resizing + mid-decode `RAM_MID_GROW` + idle `EXPERT` round-trip switching + mid-decode `RAM_MID` + zero-command `RAM_FREE` verification.
2. **Earlier feature ablations (Sections 4–6):** Isolated development measurements for idle expert switching normalization, DFlash2 phase-boundary determinism, tier-aware swap caps, Windows AVX2/VNNI NVFP4 microbenchmarks, and rejected experiments.

## Scope and limitations

- **Published-configuration comparison vs. expert-count approximation:** In Sections 1–3, shared upstream-supported `--exp` flags (`hc_pf_next=1,head_pf=8,commit_early=1`) are aligned on both binaries, while the fork additionally enables its published fork-only flags (`elastic_kv_vram=1,solo_stage=0,df_rule=0,nvfp4_tc_mix=1,ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25`) and default-on tier-aware swapping. The same-`k` (`k=8, off`) speedup (**+34.8%**) measures the **published fork configuration as a whole**, not an isolated ablation of any single change. Conditions with `k ≠ 8` (`k=6`, `k=4`, `k=12`, `k=16`) change the number of routed experts computed per token and therefore represent an **approximate speed–quality trade-off**, distinct from an engine-only gain.
- **Custom 20-task quality suite & statistical uncertainty:** Pass counts (`42/60`, `46/60`, etc.) come from 20 custom tasks repeated over 3 seeds and cannot be converted to public leaderboard scores. At `n = 60` (with task-level correlation across seeds), the 95% confidence interval around `42/60` (`70.0%`) is roughly `58%–80%`, and differences such as `46/60` vs. `42/60` are **not statistically significant** (`p ≈ 0.4`). They do **not** prove general model-quality improvement or non-inferiority.
- **Upstream benchmark / quality-suite protocol not run here:** Upstream `basalt-bench` ABBA alternating runs (alternating builds within the same session with pinned expert placement) and the upstream BF16-reference quality suite (`KLD`, `top-1` agreement, `PPL ratio`) were **not** run for this release. In particular, numeric/distributional impact of reduced-`k` (`k=6`, `k=4`) has not been measured via KLD/top-1. The custom 20-task prompts, grader, and per-response raw logs are not bundled in this source-preview repository.
- **Coexistence boundary:** Section 3 verifies single-process VRAM/RAM resizing, mid-decode `RAM_MID_GROW` (Mode B), idle `EXPERT` switching, busy HTTP 409 handling, mid-decode `RAM_MID` shrink, and zero-command `RAM_FREE` notices on this build. Long-duration autonomous arbitration, multi-request concurrency, and simultaneous coexistence with external GPU apps or multimodal retrieval pipelines are **not** verified as part of this published release.

## Environment and primary test conditions

- **Hardware:** Windows 11, Intel Core i7-14700 (20C / 28T), NVIDIA GeForce RTX 5070 (12 GiB VRAM, 48 SMs, 250 W stock default power limit / unmodified TDP, driver 610.88), 32 GiB RAM.
- **Model:** Qwen4-35B-A3B-Uncensored-NVFP4 (same pack and expert profile shared by both engines).
- **Binaries (full SHA-256):**
  - Official upstream `v0.9.0` (tag commit `e013a79b3a598630784c716f058a0db1185e9f2e`): official `basalt-v0.9.0-windows-x64.zip` release archive
    - Archive SHA-256: `7fef245fec8d8a5e75df2b5723fc55007305eed248485e1001aec667b23b5685`
    - `bin/basalt.exe` SHA-256: `d560556aa314c0da5722aeb1d72953ce2f48ab89f53a0a8146ae7921f204de9f`
  - Fork (`pub/p8-1234-release`, engine code at `8aaba3402`): compiled on the same machine with MSVC 19.44, CUDA 13.0.88, Ninja, Release, `sm_120`, `BASALT_MODELS=qwen4exp`
    - `bin/basalt.exe` SHA-256: `44b5e7847d78311c075939e5f3d9e0fb12cc62183d28a70046eb0d8adc40e783`
- **Common server flags:** `max-running=1`, `max-context=65536`, `kv=int8`, `drafter=dflash2`, `spec=8`, `suffix-draft=0`, `prompt-cache=0`, `resident-experts`, `resident-budget-gib=1.0`, `vram-reserve-mib=1536`, `ram-reserve-mib=4096`, `adapt-swaps=160`, `ple-io=direct`, `pool-workers=19`, `pool-affinity=all`, `checkpoint-pool-mib=320`. Fork additionally enables `--vram-elastic` and `--expert-count` / `--expert-norm`.
- **Request parameters:** One discarded warmup prompt ran before the suite to avoid cold OS file-cache skew on Condition 1. Every request set `reasoning_effort="high"`, base `temperature=1.0`, `top_p=0.95`, `top_k=20`, and seeds `42`, `101`, `202` across three full Part 1 passes (separate server process per condition, shared OS file cache). Part 1 used `max_tokens=8192`; Part 2 used `max_tokens=2048`.
- **Phase-sampling recipes:**
  - `off`: no phase override (`T=1.0, top_p=0.95, top_k=20` throughout).
  - `balanced`: thinking `T=1.0, top_p=0.95, top_k=20` → answer `T=0.2, top_p=0.9, top_k=20`.
  - `precise`: thinking `T=0.6, top_p=0.95, top_k=20` → answer `T=0.0` (greedy).

## 1. Quality and speed: 3-seed × 12-condition matrix (60 tasks / condition)

Part 1 uses 20 custom automated-grading tasks per seed (5 math/logic with exact integer verification, 5 Python algorithmic tasks executed against 10 hidden test cases each, 5 strict tool-calling tasks including abstention and conflict handling, and 5 strict Japanese format/constraint tasks).

Across all 36 condition runs (720 responses), task errors were **0**, CUDA/TDR errors were **0**, unintended graph recaptures were **0**, and length truncations at `max_tokens=8192` occurred in only **1 of 720** responses (`seed=202`, `k=4, precise`, task `M3`).

| Condition | Pass (60) | % | Seeds (42/101/202) | Decode (tok/s) | vs. `v0.9.0` | Dec min–max | No-M1 Decode (19 tasks) | Token-weighted Decode | Prefill (tok/s) | TTFT (s) | Wall/run (s) | s/correct | Hit% | Acc% | dl | CPU (ms) | Peak VRAM (MiB) |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Official `v0.9.0` (`k=8, off`) | 42/60 | 70.0% | 14/15/13 | 189.7 | baseline | 181.7–195.1 | 195.0 (+0.0%) | 196.8 (+0.0%) | –* | 1.05 | 251.2 | 17.94 | 87.8 | 68.4 | 3.70 | – | 10,603 |
| Fork `k=8, off` | 42/60 | 70.0% | 13/15/14 | 255.7 | +34.8% | 248.6–260.8 | 256.4 (+31.5%) | 265.3 (+34.8%) | 542.2 | 0.48 | 173.3 | 12.38 | 85.7 | 67.6 | 3.69 | 5.10 | 10,822 |
| Fork `k=8, balanced` | 41/60 | 68.3% | 15/14/12 | 252.5 | +33.1% | 247.6–258.8 | 253.6 (+30.1%) | 266.0 (+35.2%) | 537.7 | 0.48 | 177.8 | 13.01 | 85.3 | 68.8 | 3.72 | 4.96 | 10,822 |
| Fork `k=8, precise` | 38/60 | 63.3% | 13/12/13 | 271.2 | +43.0% | 268.5–274.0 | 272.3 (+39.6%) | 278.0 (+41.3%) | 542.6 | 0.48 | 171.5 | 13.54 | 85.0 | 71.4 | 3.93 | 5.03 | 10,822 |
| Fork `k=6, balanced` | 42/60 | 70.0% | 16/12/14 | 295.3 | +55.7% | 286.4–300.7 | 296.0 (+51.8%) | 295.7 (+50.3%) | 614.7 | 0.42 | 180.8 | 12.92 | 88.8 | 68.6 | 3.64 | 2.87 | 10,822 |
| Fork `k=6, precise` | 42/60 | 70.0% | 16/13/13 | 310.9 | +63.9% | 308.4–312.9 | 312.3 (+60.2%) | 321.1 (+63.2%) | 617.2 | 0.42 | 163.0 | 11.65 | 88.3 | 70.8 | 3.91 | 3.23 | 10,822 |
| Fork `k=4, precise` | 41/60 | 68.3% | 13/14/14 | 343.3 | +81.0% | 333.5–349.6 | 341.4 (+75.1%) | 347.4 (+76.5%) | 732.5 | 0.36 | 205.6 | 15.05 | 91.5 | 73.0 | 3.67 | 1.40 | 10,822 |
| Fork `k=12, balanced` | 36/60 | 60.0% | 11/14/11 | 204.5 | +7.8% | 203.2–205.6 | 205.9 (+5.6%) | 211.5 (+7.5%) | 475.3 | 0.55 | 213.0 | 17.75 | 80.8 | 70.3 | 3.83 | 8.91 | 10,822 |
| Fork `k=16, balanced` | 33/60 | 55.0% | 10/11/12 | 162.5 | -14.3% | 157.6–167.1 | 163.4 (-16.2%) | 173.7 (-11.7%) | 439.7 | 0.61 | 200.4 | 18.21 | 76.9 | 69.3 | 3.88 | 15.16 | 10,824 |
| Fork `k=4, balanced` | 46/60 | 76.7% | 17/15/14 | 325.4 | +71.6% | 320.7–329.7 | 322.9 (+65.6%) | 321.4 (+63.3%) | 742.8 | 0.35 | 226.6 | 14.78 | 91.8 | 70.8 | 3.31 | 1.20 | 10,822 |
| Fork `k=12, precise` | 34/60 | 56.7% | 11/11/12 | 208.3 | +9.8% | 204.5–210.6 | 209.7 (+7.5%) | 218.3 (+11.0%) | 473.9 | 0.55 | 175.7 | 15.50 | 80.7 | 71.1 | 4.02 | 10.26 | 10,822 |
| Fork `k=16, precise` | 31/60 | 51.7% | 11/11/9 | 163.1 | -14.0% | 158.1–166.1 | 164.1 (-15.9%) | 175.4 (-10.8%) | 437.0 | 0.61 | 192.0 | 18.58 | 76.5 | 70.8 | 4.03 | 15.41 | 10,824 |

\* **Note on `v0.9.0` short-prompt prefill and `M1`:** Official `v0.9.0` folds short prompts (<128 tokens, 10 of 20 Part 1 tasks) into decode windows (`--short-read`), yielding reported prompt times of `0.1–0.7 ms` across 30 observations. Apparent prefill rates ranged from about 161k to 1,130k tok/s and exceeded 200k tok/s in 27 of 30 observations. Its Part 1 prefill column is therefore shown as `–*`; true prefill throughput is compared in Part 2 (16k / 32k). Official `v0.9.0` also exhibited ~10 s cold TTFT and 81–101 tok/s on task `M1` across all three seeds; the **No-M1 Decode (19 tasks)** and **Token-weighted Decode** columns confirm that the fork's advantage (`+31.5%` / `+34.8%` at `k=8, off` and `+60.2%` / `+63.2%` at `k=6, precise`) holds independently of `M1`.

### Domain breakdown (15 tasks per domain across 3 seeds)

| Condition | Math (/15) | Code (/15) | Tools (/15) | Japanese (/15) | Total (/60) |
|---|---:|---:|---:|---:|---:|
| Official `v0.9.0` (`k=8, off`) | 13/15 | 8/15 | 12/15 | 9/15 | 42/60 |
| Fork `k=8, off` | 12/15 | 9/15 | 12/15 | 9/15 | 42/60 |
| Fork `k=8, balanced` | 12/15 | 9/15 | 13/15 | 7/15 | 41/60 |
| Fork `k=8, precise` | 12/15 | 5/15 | 13/15 | 8/15 | 38/60 |
| Fork `k=6, balanced` | 10/15 | 11/15 | 13/15 | 8/15 | 42/60 |
| Fork `k=6, precise` | 12/15 | 8/15 | 15/15 | 7/15 | 42/60 |
| Fork `k=4, precise` | 12/15 | 8/15 | 14/15 | 7/15 | 41/60 |
| Fork `k=12, balanced` | 13/15 | 3/15 | 12/15 | 8/15 | 36/60 |
| Fork `k=16, balanced` | 9/15 | 7/15 | 9/15 | 8/15 | 33/60 |
| Fork `k=4, balanced` | 11/15 | 13/15 | 15/15 | 7/15 | 46/60 |
| Fork `k=12, precise` | 9/15 | 6/15 | 12/15 | 7/15 | 34/60 |
| Fork `k=16, precise` | 10/15 | 6/15 | 8/15 | 7/15 | 31/60 |

### Possible contributors to the observed decode difference

Three mechanisms are plausible contributors to the observed `+34.8%` decode difference at `k=8, off`. The published head-to-head comparison did not isolate their individual contributions.
1. **Windows AVX2/VNNI NVFP4 CPU kernel optimization (`0fac3852e`):** On Core i7-14700 (AVX-VNNI, 15-run median, bit-exact across all 16 shapes), this fork's 4-row `NT=1` / zero-spill / `slli`-sign kernel outperforms upstream `v0.9.0`'s `nvfp4_avx2_rows` (`20f1e8ea`) by **+32.5% on Down `NT=1`** (`30.47` vs. `45.16 µs`), **+31.3% on Gate/Up `NT=1`** (`65.73` vs. `95.73 µs`), and **+15.7% to +18.0% at `NT=2`**.
2. **Elastic KV (`elastic_kv_vram=1`):** The fork initially backs 4,096 of 65,536 KV cells. At `k=8, off`, initial GPU expert slots ranged from 3,726–3,736 on the fork and 3,387–3,397 on `v0.9.0` in Part 1. Part 2 started with 3,728 vs. 3,389. Each paired comparison measured **+339 slots**. The separate Part 3 run started with 3,658 slots at V1.
3. **Default-on tier-aware swapping (`adapt_tier_aware=1`, `adapt_ssd_cap=48`):** Cuts SSD promotion churn by ~50% while prioritizing low-cost RAM-resident swaps.

## 2. Long context (16k and 32k extraction, 3 consecutive rounds, `seed=42`)

Each configuration ran 3 consecutive `L16` (`16,383` tokens) and `L32` (`32,772` tokens) extraction rounds in a single server process (`max_tokens=2048`). All three configurations passed **6/6 (100%)** with zero CUDA errors and zero unintended graph recaptures.

| Configuration | Task | Prompt | Pass | R1 Prefill | Mean / Med Prefill (tok/s) | R1 TTFT (s) | Mean / Med TTFT (s) | R1 Decode | Mean / Med Decode (tok/s) | R1 Wall (s) | Mean / Med Wall (s) | Min Free VRAM (MiB) |
|---|---|---:|---:|---:|---|---:|---|---:|---|---:|---|---:|
| Official `v0.9.0` (`k=8, off`) | L16 | 16,383 | 3/3 | 4915.4 | 9453.4 / 11688.0 | 3.4 | 2.07 / 1.4 | 54.2 | 144.4 / 158.0 | 6.29 | 4.10 / 3.84 | 1,636 |
| Official `v0.9.0` (`k=8, off`) | L32 | 32,772 | 3/3 | 10512.9 | 11350.9 / 11741.2 | 3.1 | 2.90 / 2.8 | 185.6 | 215.0 / 203.2 | 3.89 | 3.96 / 3.89 | 1,636 |
| Fork `k=8, off` | L16 | 16,383 | 3/3 | 6316.2 | 7386.9 / 7795.5 | 2.7 | 2.33 / 2.2 | 101.6 | 164.7 / 176.6 | 4.69 | 3.88 / 3.72 | 1,416 |
| Fork `k=8, off` | L32 | 32,772 | 3/3 | 11432.4 | 11644.6 / 11692.6 | 2.9 | 2.87 / 2.9 | 157.2 | 176.2 / 178.5 | 4.94 | 4.51 / 4.56 | 1,416 |
| Fork `k=6, precise` | L16 | 16,383 | 3/3 | 6447.5 | 7469.9 / 7859.8 | 2.6 | 2.27 / 2.1 | 152.3 | 204.4 / 230.1 | 4.05 | 3.45 / 3.21 | 1,416 |
| Fork `k=6, precise` | L32 | 32,772 | 3/3 | 11610.6 | 11790.2 / 11717.3 | 2.9 | 2.87 / 2.9 | 202.4 | 226.9 / 214.3 | 4.14 | 3.84 / 3.80 | 1,416 |

- **L32 (32k):** With the fork's low-pinned bare `--prefill auto` cap (`16384` tokens → `11008 × 3` chunks, requiring 1.88 GiB of buffers versus 4.62 GiB for a single `33024` chunk), Fork 32k prefill reached parity/slightly above `v0.9.0` (mean **11,645 / 11,790** vs. **11,351 tok/s**, R1 **11,432 / 11,611** vs. **10,513 tok/s**). For total 32k completion time (Wall), **`k=6, precise`** beat `v0.9.0` (mean **3.84 vs. 3.96 s**, median **3.80 vs. 3.89 s**), whereas **`k=8, off`** trailed `v0.9.0` (mean **4.51 vs. 3.96 s**) because its long-context decode averaged `176.2` vs. `215.0 tok/s`.
- **L16 (16k):** `v0.9.0` achieved higher 16k prefill (3-round mean, including R1, `9,453` / median `11,688` vs. Fork `7,387` / `7,796 tok/s`), while Fork finished faster in total wall time on both **`k=8, off`** (mean **3.88 vs. 4.10 s**, median **3.72 vs. 3.84 s**) and **`k=6, precise`** (mean **3.45 s**, median **3.21 s**).

## 3. Extended elastic memory & all-in-one verification (`k=8, off`, single process, 0 reloads)

All transitions ran on a single loaded fork process (`reloads = 0`, `cuda_errors = 0`, unexpected inference graph recaptures = `0`). Note that `--resident-budget-gib 1.0` produces a measured fixed RAM floor of `2,105 MiB` for this model; shrink completion is verified against `ram_resident_mib == ram_physical_mib == ram_fixed_mib`, `ram_dynamic_mib == 0`, and `ram_pending_free_mib == 0`.

### 3.1 Live VRAM / RAM resize & shrink timeline

| Step | Action | Time (ms) | VRAM slots | Reserve (MiB) | Free VRAM (MiB) | RAM resident (MiB) | RAM dynamic (MiB) | RAM physical (MiB) | PendingFree (MiB) | Process WS (MiB) | Probe Decode (tok/s) | SSD miss% | Probe Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | Initial (`reserve=1536`) | 61.0 | 3,658 | 1,536 | 1,535 | 2,105 | 0 | 2,105 | 0 | 5,295 | 139.3 | 0.1% | 1/1 |
| V2 | VRAM shrink (`reserve=3072`) | 119.0 | 2,745 | 3,072 | 3,071 | 2,105 | 0 | 2,105 | 0 | 10,415 | 124.3 | 0.6% | 1/1 |
| V3 | VRAM regrow (`reserve=1536`) | 280.8 | 3,654 | 1,536 | 1,537 | 2,105 | 0 | 2,105 | 0 | 11,200 | 264.0 | 0.2% | 1/1 |
| R1 | RAM floor baseline | – | 3,654 | 1,536 | 1,537 | 2,105 | 0 | 2,105 | 0 | 11,301 | 239.6 | 0.2% | 2/2 |
| R2 | Idle RAM expand (`budget=10240`) | 5,639.0 | 3,654 | 1,536 | 1,549 | 10,239 | 8,133 | 10,261 | 0 | 12,340 | 263.5 | 0.0% | 2/2 |
| RAM_MID | Mid-decode shrink (`-2,134 MiB`) | 77.4 | 3,654 | 1,536 | 1,537 | 8,105 | 5,999 | 8,121 | 0* | 11,542 | – | – | – |
| R3 | Idle shrink to floor (`budget=1024`) | 153.5 | 3,654 | 1,536 | 1,537 | 2,105 | 0 | 2,105 | 0* | 5,526 | 170.1 | 0.2% | 2/2 |

\* **Zero-command `RAM_FREE` verification:** Immediately after `RAM_MID` (`decode_boundaries=1`, `pause_max_ms=41.3 ms`, `1,251` experts evicted), `ram_pending_free_mib` transitioned from **`1,628 → 0 MiB`** (`ram_free_done=9/9`) via real-pipe `RAM_FREE` notice with **0 subsequent memory commands** (`commands_sent: 7 → 7`). Immediately after `R3` (`2,971` experts evicted), `ram_pending_free_mib` transitioned **`3,072 → 0 MiB`** (`ram_free_done=34/34`, `commands_sent: 8 → 8`) back to exact fixed floor (`ram_resident == ram_physical == ram_fixed == 2,105 MiB`, process WS `-6,814 MiB` from R2). Busy `if_idle=true` during an active request returned **HTTP 409** without interrupting generation (`495` tokens, `211.3 tok/s`, PASS).

### 3.2 Mid-decode `RAM_MID_GROW` (Mode B, 64 MiB × 2, automatic tier-aware guard)

| Step | Status | Mode | Auto-guard (`RAM_GROW_GUARD`) | Loaded experts | Use (permille) | Start pause (ms) | Publish pause (ms) | Finish | Answer OK | Unexpected Graph |
|---|---|---|---|---:|---:|---:|---:|---|---:|---:|
| `RAM_MID_GROW_1` | `applied` | B | `want=96, ranked=566, guarded=96, auto=1, retries=0` | 37 | 997 | 6.12 | 8.64 | `stop` | True | 0 |
| `RAM_MID_GROW_2` | `applied` | B | `want=96, ranked=126, guarded=96, auto=1, skipped_ram=19, retries=0` | 37 | 997 | 4.94 | 6.20 | `stop` | True | 0 |

### 3.3 Idle `EXPERT` round-trip switching (`8 → 6 → 4 → 8`, same process)

| Step | Target | Switch (ms) | Slots | VerifyBuf (MiB) | VRAM Free (MiB) | Planned Graph Rebuilds | Probe Decode (tok/s) | Probe Pass |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `EXPERT_SW_1_K6` | `k=6 (token_alpha)` | 231.4 | 3,654 | 114.7 | 1,536 | 8 | 218.5 | True |
| `EXPERT_SW_2_K4` | `k=4 (token_alpha)` | 241.3 | 3,654 | 114.3 | 1,536 | 8 | 523.6 | True |
| `EXPERT_SW_3_K8` | `k=8 (none)` | 252.8 | 3,654 | 115.0 | 1,534 | 8 | 392.4 | True |

Across the entire Part 1 + Part 2 + Part 3 suite, safety counters recorded **0 CUDA/TDR errors**, minimum free VRAM **1,402 MiB** (peak used **10,824 MiB**), minimum free RAM **5,101 MiB**, and **0 unexpected inference graph recaptures** (24 planned rebuilds during the 3 idle `EXPERT` switches).

---

## Earlier component ablations (development builds)

The smaller isolated experiments below document per-feature mechanisms on earlier development builds. Treat each block within its own workload rather than mixing rates directly with Sections 1–3.

### 4. Routed count normalization (`none` vs. `token_alpha`) and idle switch latency

Fixed-count runs, four prompts per condition. Rates in tok/s, checks passed in parentheses.

| Active k | No drafting, none | No drafting, token_alpha | DFlash2, corrected or native at 8 | Verify MiB with drafting |
|---:|---:|---:|---:|---:|
| 4 | 115.44 (2/4) | 113.18 (3/4) | 169.19 (3/4) | 114.3 |
| 6 | 99.78 (3/4) | 101.70 (3/4) | 144.35 (3/4) | 114.7 |
| 8 | 90.22 (3/4) | same path | 124.98 (3/4) | 115.0 |
| 12 | 75.63 (3/4) | 74.52 (3/4) | 102.06 (3/4) | 115.7 |
| 16 | 65.29 (3/4) | 63.87 (3/4) | 80.81 (3/4) | 116.4 |

At `k=8` with drafting, both the baseline build and the switchable build allocated 3,621 slots, 6,113 MiB of expert cache, and 115.0 MiB of verify buffers. In one loaded process, switching `8 → 4 → 16 → 6 → 12 → 8` took **205.3, 193.4, 218.9, 242.0, and 220.9 ms** per switch and restored the original cache and verify allocations. A separate `8 → 4 → 16 → 8` control with `adapt-swaps=0` reproduced the exact same 92-token output.

### 5. Phase boundary determinism under DFlash2

With seeds 101 and 202, thinking temperature `0.0` and answer temperature `0.7`, thinking matched identically while answers differed under both `spec=0` and `spec=8`. Across the DFlash2 boundary suite there were 6 phase switches and 12 discarded speculative drafts. The reverse probe (`0.8` then `0.0`) reproduced both segments at the same seed with DFlash2, but did not guarantee bit-identical repeatability without drafting; do not assume universal determinism.

Four-task DFlash2 ablation (`top_k=20`, thinking `top_p=0.95`; earlier `precise` variant used thinking `T=0.8`):

| Recipe | Thinking / answer T | Checks | Tokens | Mean tok/s | Wall (s) | Drafts discarded |
|---|---|---:|---:|---:|---:|---:|
| Single | 1.0 / 1.0 | 3/4 | 722 | 137.82 | 6.62 | 0 |
| Balanced | 1.0 / 0.2 | 4/4 | 764 | 141.35 | 6.94 | 4 |
| Precise (`0.8 → 0`) | 0.8 / 0.0 | 4/4 | 841 | 180.33 | 6.19 | 5 |

### 6. Tier-aware swap cap ablation

Five tasks at `k=8`, four checks passed in every row. CPU run is sampled time per window; SSD swaps count promotions in recorded window samples.

| Policy | Mean tok/s | Wall (s) | SSD swaps | CPU run (ms) |
|---|---:|---:|---:|---:|
| Legacy (`adapt_tier_aware=0`) | 136.98 | 17.73 | 5,139 | 12.54 |
| Cap 24 | 145.58 | 16.59 | 1,968 | 11.07 |
| Cap 32 | 141.14 | 16.52 | 2,208 | 11.53 |
| **Cap 48 (default)** | **147.98** | **15.69** | **2,576** | **11.21** |
| Cap 48 + prompt seed | 148.58 | 16.06 | 2,592 | 11.03 |

Cap 48 gave the shortest wall time (+8.0% decode, -49.9% SSD swaps, -10.6% CPU run vs. legacy). An earlier independent trial measured 137.08 tok/s against two controls averaging 122.26 (+12.1%), with SSD swaps down 53.3% and CPU run down 14.1%.

## What stayed out

- **Looped-Qwen4:** Deferred. Extra per-pass GDN and KV state would compete with expert cache on a 12 GiB GPU, and available evidence did not justify the quality/latency trade-off.
- **Extra CPU pool/warm-mode experiments:** `--profile` breakdowns indicated an effective DDR5 bandwidth ceiling near 40 GB/s on this machine. With `k=8`, `cpu_pool_opt=1` (131.30 tok/s) and `cpu_warm_mode=0` or `2` (139.96 / 141.94 tok/s) did not beat controls (143.24 / 143.32 tok/s) and were left out of this release.
- **Upstream `nvfp4_avx2_rows` replacement (`20f1e8ea` / `c273f5b4`):** Direct interleaved microbenchmarks on Core i7-14700 showed the fork's existing kernel in [nvfp4_avx2_rows.inc](../src/kernels/cpu/nvfp4_avx2_rows.inc) was 16%–32% faster at `NT=1..2` (bit-exact across all 16 shapes), so the fork kernel was kept.
