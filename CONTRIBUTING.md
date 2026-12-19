# Contributing to Basalt-Flex

Basalt-Flex is an unofficial Windows fork of Basalt (`jesdga95/basalt`) focused on running Qwen4 MoE (`qwen4exp`) on 12 GiB Blackwell GPUs (RTX 5070) with 32 GiB RAM. It branches from upstream `v0.7.1` (`7f065b40`) and incorporates selected safety and performance backports through upstream `v0.9.0`.

## Fork vs. upstream contributions

- **Upstream-ready changes:** Standalone, platform-neutral engine improvements, bug fixes, or general CUDA/CPU kernels should be submitted directly to upstream `jesdga95/basalt` following upstream's own contribution rules (including `basalt-bench` ABBA runs, GPU power-limit reporting, the BF16 quality suite for numeric changes, and `tools/check_platform_boundary.sh` / `tools/check_stderr_logging.sh`).
- **Fork-specific changes:** Issues and pull requests in this repository should focus on Windows 12 GiB `qwen4exp` behavior, elastic VRAM/RAM controls (`/v1/vram`, `/v1/ram`, `/v1/ram/grow`, `RAM_MID`, `RAM_FREE`), idle expert-count switching, DFlash2 phase-aware sampling, tier-aware swapping, and documentation.

## CI status and local verification

Upstream GitHub Actions workflows and composite actions were intentionally removed from this fork, so **no automated CI runs on pull requests**. Contributors must run local checks before opening a PR and report what was tested:

1. **Build (Windows x64 VS 2022 Developer PowerShell, Ninja, CUDA 13.0):**
   ```powershell
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
   cmake --build build --parallel
   ```
2. **CPU unit tests:**
   ```powershell
   ctest --test-dir build -L cpu -j 8 --output-on-failure
   ```
3. **Python `serve` unit tests:**
   ```powershell
   python -m unittest discover -s serve/tests -p "test_*.py"
   ```
4. **GPU parity & regression tests** (when touching CUDA kernels, prefill, cache, or dynamic RAM/VRAM paths): run the matching `*_parity` / `*_test` binaries under `build/` and report exact pass/fail counts and hardware/power-limit details.

## Guidelines for changes

- Keep commits small, focused, and UTF-8 (no BOM) with LF line endings.
- Do not commit model weights, CUDA DLLs, build artifacts, personal paths, or credentials.
- For performance claims, clearly separate same-`k` engine/configuration comparisons from reduced-`k` (`k < 8`) speed–quality trade-offs, state hardware and GPU power limit, and disclose what was not tested.
- Keep third-party and upstream notices intact (`LICENSE`, `THIRD_PARTY_LICENSES`, `.github/FUNDING.yml`).

## License

This fork retains the upstream MIT license (Copyright (c) 2026 Jesús Gulfo, based on Strata, Copyright (c) 2026 Niko1221 and the Strata contributors). By contributing, you agree your contributions are licensed under the MIT license. See `LICENSE` and `THIRD_PARTY_LICENSES`.
