# Basalt-Flex 日本語ガイド（ソースプレビュー）

[jesdga95/basalt](https://github.com/jesdga95/basalt) を基に、Windows 11 で VRAM 12 GiB の GPU（RTX 5070）・RAM 32 GiB 環境向けに Qwen4 MoE (`qwen4exp`) を拡張した非公式フォークです。基点は上流 `v0.7.1` (`7f065b40`) で、上流 `v0.9.0` までの主要な安全修正・高速化を厳選バックポートしています。上流の Basalt は MIT ライセンスです。Copyright (c) 2026 Jesús Gulfo.

[English](README.md) · [実測値と制約](docs/FORK_BENCHMARKS.md) · [上流の使い方](https://github.com/jesdga95/basalt/blob/7f065b409ba365db6a44ad12d9b7e2fac203439d/README.md)

## 検証範囲と未確認事項

- **この公開版で実測確認済みの範囲**（Windows 11・Core i7-14700・RTX 5070 12 GiB 既定 250 W TDP・RAM 32 GiB・`qwen4exp`・同時 1 リクエスト）：
  - 上流最新公式リリース **Basalt `v0.9.0` (`e013a79b`)** との 3-seed × 12 条件（独自 20 問・計 720 応答）の速度・正答比較。
  - 弾性 KV および低 pinned 自動 Prefill 上限有効時の 16k / 32k 長文抽出（各 3 ラウンド連続）。
  - 単一プロセスでの VRAM / RAM 動的伸縮（`/v1/vram`・`/v1/ram`）、**推論中 RAM 拡張（`POST /v1/ram/grow`、DFlash2 `spec=8` Mode B・自動ガード付き）**、推論中 RAM 縮小（`RAM_MID`）、後続コマンド 0 での `RAM_FREE` 完了通知、推論中 HTTP 409 保護、アイドル Expert 数往復切替（`8 → 6 → 4 → 8`、再ロード 0 回）。
  - DFlash2 思考境界での phase-aware sampling および C++/CUDA パリティ・単体テスト群（CTest CPU 134/134、GPU パリティ・回帰 49/49、Python `serve` 393/394 合格・スキップ 1 件は Windows の拡張子なし `bin/basalt` 参照で `bin/basalt.exe` 115/115 フラグ照合を別途通過）。
- **この公開版では確認済みと主張しない範囲**：
  - 上流 `basalt-bench` による ABBA 交互計測、および上流の BF16 参照品質スイート（`KLD`・`top-1` 一致率・`PPL` 比；`k=6`・`k=4` の品質影響の KLD 定量化を含む）。
  - 長時間の自動メモリ調停、複数同時リクエスト（`--max-running > 1`）、または他 GPU アプリ・画像検索パイプラインとの同時併用。
  - 公開標準ベンチマークにおける汎用性能の向上や非劣性の証明。

## 実測ハイライト（公式上流 `v0.9.0` との 3-seed 横並び比較）

同一 PC（RTX 5070 既定 250 W 電力制限・ドライバ 610.88）・同一モデル（Qwen4-35B-A3B-Uncensored-NVFP4、DFlash2 `spec=8`、`ctx=65536` INT8 KV、`resident-budget-gib=1.0`、`vram-reserve-mib=1536`、`reasoning_effort=high`）で、独自の高難度 20 問を 3 シード（`42, 101, 202`＝各条件 60 問・計 720 応答）計測した結果の抜粋です。両バイナリ共通の `--exp`（`hc_pf_next=1,head_pf=8,commit_early=1`）を揃えたうえで、Fork 側は公開構成として Fork 専用フラグ（`elastic_kv_vram=1,solo_stage=0,df_rule=0,nvfp4_tc_mix=1,ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25`）と既定 ON の tier-aware スワップを有効化しています。全 720 応答でエラー 0・CUDA 異常 0・意図外 Graph 再 capture 0 を確認しています。

### エンジン／構成の改善（同一 Expert 数 `k=8`・同一サンプリング）

| 条件 | 正答（/60） | Decode 平均 | 対 `v0.9.0` | 3-seed 範囲 | トークン加重 | 1 周 Wall | 正答あたり時間 | 特徴 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| 公式 `v0.9.0` (`k=8, off`) | 42/60 (70.0%) | 189.7 tok/s | 基準 | 181.7–195.1 | 196.8 tok/s | 251.2 s | 17.94 s | 公式バイナリ `e013a79b`・共通 `--exp` |
| **Fork `k=8, off`** | **42/60 (70.0%)** | **255.7 tok/s** | **+34.8%** | **248.6–260.8** | **265.3 (+34.8%)** | **173.3 s** | **12.38 s** | 同一 `k=8`・同一サンプリング・公開 Fork 構成 |

### 任意の Expert 数変更（`k ≠ 8`：近似による速度・品質トレードオフ）

`k` を変えると 1 トークンあたりの計算対象 Expert 自体が変わるため、`k=6` の `+63.9%` 等は純粋なエンジン改善ではなく**速度と品質のトレードオフ**として区別しています。

| 条件 | 正答（/60） | Decode 平均 | 対 `v0.9.0` | 3-seed 範囲 | トークン加重 | 1 周 Wall | 正答あたり時間 | 特徴 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **Fork `k=6, precise` (`token_alpha`)** | **42/60 (70.0%)** | **310.9 tok/s** | **+63.9%** | **308.4–312.9** | **321.1 (+63.2%)** | **163.0 s** | **11.65 s** | 総合効率最良（s/correct -35.1%） |
| Fork `k=4, balanced` (`token_alpha`) | 46/60 (76.7%) | 325.4 tok/s | +71.6% | 320.7–329.7 | 321.4 (+63.3%) | 226.6 s | 14.78 s | 本スイート最多正答（誤差範囲・思考長増） |
| Fork `k=4, precise` (`token_alpha`) | 41/60 (68.3%) | 343.3 tok/s | +81.0% | 333.5–349.6 | 347.4 (+76.5%) | 205.6 s | 15.05 s | 最速 Decode（思考長は増加） |
| Fork `k=12, precise` (`token_alpha`) | 34/60 (56.7%) | 208.3 tok/s | +9.8% | 204.5–210.6 | 218.3 (+11.0%) | 175.7 s | 15.50 s | 実験設定（`k=12/16` は正答率低下） |

- **表の読み方**：同一 `k=8` の **+34.8%** は Windows 向け NVFP4 AVX2/VNNI CPU 最適化・弾性 KV・tier-aware スワップを含む **公開構成全体としての比較** であり、単独機能の寄与分離ではありません。`v0.9.0` で初回 TTFT が約 10 秒かかった `M1` を除外した 19 問平均でも、Fork は `k=8, off` で **+31.5%**（`256.4` vs `195.0 tok/s`）・`k=6, precise` で **+60.2%**（`312.3 tok/s`）を維持します。また `v0.9.0` は短プロンプトをデコード窓へ折り畳む（`--short-read`）ため、Part 1 の短文 Prefill は比較から除外し Part 2 長文で比較しています。
- **正答数の統計的誤差について**：60 試行（同じ独自 20 問を 3 シード反復しており設問相関あり）では `42/60`（`70.0%`）の 95% 信頼区間は約 58%〜80% と広く、`46/60` vs `42/60` といった差は **統計的に有意ではありません（`p ≈ 0.4`）**。汎用性能の向上や非劣性を証明するものではないため、`k` を下げる際はご自身の用途・プロンプトで必ず再確認してください。
- **開始時の GPU Expert スロット数**（`k=8, off`）は Part 1 の 3 シードで Fork が 3,726–3,736、公式 `v0.9.0` が 3,387–3,397、Part 2 ではそれぞれ 3,728 と 3,389 でした。いずれも同じ条件で比べると **+339 スロット** です。
- **長文（16k / 32k・各 3 ラウンド連続）**：全 3 構成とも **6/6（100%）正答**。低 pinned 自動 Prefill 上限（`16384` tokens → 32k で `11008 × 3` 自動分割）により、32k Prefill は `v0.9.0` と同等〜微増（3 回平均 **11,645 / 11,790** vs **11,351 tok/s**）へ回復しました。総完了時間（Wall）は **`k=6, precise`** が両長文で `v0.9.0` を上回り（16k 平均 **3.45 vs 4.10 s**・中央値 **3.21 vs 3.84 s**、32k 平均 **3.84 vs 3.96 s**・中央値 **3.80 vs 3.89 s**）、**`k=8, off`** は 16k で優位（平均 **3.88 vs 4.10 s**）・32k では長文 Decode 差（`176.2` vs `215.0 tok/s`）により `v0.9.0` に譲りました（平均 **4.51 vs 3.96 s**）。なお 16k Prefill は `v0.9.0` が優位（R1 を含む 3 ラウンド平均で `9,453` vs `7,387 tok/s`）です。
- **単一プロセスでの動的 VRAM / RAM 伸縮・全部入り実証（再ロード 0 回）**：
  - VRAM **+1,536 MiB** を 119.0 ms で解放し、280.8 ms で **Expert キャッシュスロット数 `3,654 / 3,658`（スロット数復帰率 99.89%）** まで復帰（復帰後プローブ `264.0 tok/s` PASS）。
  - **推論中 `RAM_MID_GROW` を 2 回適用**（Mode B・各 64 MiB・37 Expert ずつ、自動ガード `want=96, guarded=96, auto=1`、開始停止 **6.12 / 4.94 ms**・publish 停止 **8.64 / 6.20 ms**、両回とも自然 `stop`・正答確認済み）。
  - 同一プロセスで **`8 → 6 → 4 → 8`** の Expert 往復切替を **231.4 / 241.3 / 252.8 ms** で完了（スロット `3,654` 維持、計画的 Graph 再構築 24 回、推論中の意図外再 capture 0 回、全プローブ PASS）。
  - アイドル RAM 拡張 **+8,008 MiB**（`10,239 MiB` 常駐・SSD ミス `0.0%`）、推論中 `if_idle=true` の HTTP 409 保護、推論中 `RAM_MID`（`-2,134 MiB`・境界 1 回・最大停止 `41.3 ms`）後の **後続コマンド 0 での `RAM_FREE` ゼロ遷移（`1,628 → 0 MiB`）**、および `R3` による固定床完全復帰（**`2,105 MiB`**, `resident == physical == fixed`, 動的 `0`, WS `-6,814 MiB`）まで確認済み。

全 12 条件・分野別スコア・再現条件・初期アブレーション・制約事項は [docs/FORK_BENCHMARKS.md](docs/FORK_BENCHMARKS.md) を参照してください。

## Windows で起動する

VS 2022 の x64 開発者 PowerShell で MSVC 19.44 以上、Ninja、CMake 3.24 以上、CUDA 13.0、Python 3.12 以上の仮想環境を使います。モデル重みと CUDA DLL は同梱しません。DFlash2 対応パックを `models/model.basalt` として用意してください。

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=qwen4exp
cmake --build build --parallel
python -m pip install -r requirements.txt
.\bin\basalt.exe serve .\models\model.basalt --alias demo --max-running 1 --max-context 65536 --kv int8 --drafter dflash2 --spec 8 --suffix-draft 0 --resident-experts --resident-budget-gib 1.0 --vram-elastic --vram-reserve-mib 1536 --adapt-swaps 160 --expert-count 8 --expert-norm none --exp "elastic_kv_vram=1,solo_stage=0,df_rule=0,hc_pf_next=1,head_pf=8,commit_early=1,nvfp4_tc_mix=1,ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25"
```

メモリが足りない場合は `--max-context` を下げてください。以降の例は別の PowerShell で順に実行します。起動時に `--api-key <key>` を付けた場合は、例を実行する前にそのウィンドウの `$env:BASALT_API_KEY` に同じキーを設定してください。認証なしの場合は未設定のままにします。起動時に表示されるループバック URL を入力します。

## 1. アイドル時に Expert 数を変える

まず学習時の `k=8` で品質を確認し、12 GiB GPU での常用バランスを狙うなら `k=6`（`token_alpha`）、速度重視なら `k=4` を試します。数値やコードの正しさは用途別に再確認してください。`12` と `16` は計算量が増える実験設定です（3-seed 実測では `k=12/16` で正答率が低下しました）。

`GET /v1/status` の `expert_switch` と `allowed_expert_counts` を確認します。`POST /v1/expert` は推論中および `RAM_MID_GROW` 実行中なら `409` を返します。変更時は重みを再ロードせず、KV・GDN・DFlash2 の状態を破棄して専用領域とグラフを作り直します。測定した切替時間は約 200〜250 ms です。次のターンには必要な会話履歴を送ってください。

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

起動時にも `--expert-count 6 --expert-norm token_alpha` を使えます。`none` は選択した上位 k 個の確率和で正規化します。`token_alpha` は学習時の上位 8 個の和を分母に使い、共有 Expert を変えません。`k=8` では従来経路を使います。

## 2. 思考と回答を別々にサンプリングする

既定は無効です。`phase_sampling` を確認してから次の例を試してください。3-seed 実測で用いた `precise` は思考の温度を 0.6、回答を貪欲選択（`temperature=0.0`）にしてコードや構造化出力を安定させます。`balanced` は思考を 1.0、回答を 0.2 とし、回答の `top_p` を 0.9、`top_k` を 20 にします。どちらも設定例の呼び名です。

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

`</think>` が単一トークンのモデルが対象です。DFlash2 は境界より後の未確定ドラフトをコミット前に切り捨て、文法・KV・GDN・乱数状態を採用した区間に合わせます。`seed` はリクエスト直下に置きます。思考を無効にすると回答設定から始まります。

## 3. SSD との入れ替えと低 pinned 時の Prefill 貸出を抑える

- **Tier-aware スワップ（既定 ON）**：RAM 常駐候補と SSD 候補の採用条件を分け、2 本ポインタで退避先を対応付けて SSD からの昇格を 1 ラウンド最大 48 件に抑えます。`--exp adapt_ssd_cap=32` で調整、`--exp adapt_tier_aware=0` で旧方式に戻せます。
- **低 pinned 時の bare `--prefill auto` 上限（既定 ON）**：単一 GPU で VRAM 外 Expert の page-locked RAM 比率が 50% 未満の環境では、無指定の `--prefill auto` 上限を `16384` tokens に抑え、32k 以上の長文での過剰な pageable H2D リフィルを防ぎます。明示指定の `--prefill auto:N` / `--prefill N` は上書きしません（`--exp prefill_low_pin_cap=0` で無効化可）。

## 4. メモリを融通し、推論中に RAM を増減し、異常時に停止する

```powershell
Send-BasaltRequest '/v1/vram' @{reserve_mib=1536}
Send-BasaltRequest '/v1/ram' @{resident_budget_mib=1024; if_idle=$true}
```

- **推論中 RAM 縮小（`RAM_MID`）**：`mid_decode: true` を付けるとデコード窓の末尾で動的 RAM を縮小し、完了した遅延解放は実パイプの `RAM_FREE` 通知により追加コマンドなしで自動反映されます。
- **推論中 RAM 拡張（`POST /v1/ram/grow`）**：`--api-key` 認証、ループバックでの直接接続、単一エンジンが必要です。対象の推論実行中に `GET /v1/status` の `ram` から `engine_id`・`request_epoch`・`slot_epoch` を取得し、その推論が終わる前に `delta_mib=64` とともに送信します。`--exp ram_mid_grow=1,ram_mid_grow_spec=1,ram_grow_bg=2,ram_grow_bg_min_use_pct=25`（DFlash2 `spec=8` は 64 MiB 刻み、`spec=0` は 64/128/256 MiB）で起動すると、4 軸の安全床（物理 RAM・Commit・DXGI・NVML VRAM）を守りながら推論の裏で SSD Expert を段階ロードできます。`adapt_tier_aware=1` 下では `ram_grow_bg_guard_swaps` が自動で `ssd_cap × 2`（`96`）＋候補枯渇時の段階縮小フォールバックとなり、明示指定時は旧互換を維持します。部分指定・不整合なフラグには起動時に 1 回警告を出します。
- **異常時の安全停止**：DMA 失敗時は変更を巻き戻し、致命的な CUDA エラーを記録して後続処理を拒否します。`--no-autoload` では `POST /load` に監督プロセス発行の使い切り HMAC トークンが必要です。[運用と負荷制御](docs/running.md) を参照してください。
- **自動伸縮コンパニオンツール**：エンジン本体は外部制御向けの安全 API のみを提供します（`ram_grow_bg=2` は自動拡張スイッチではなく裏スレッド準備モードです）。Windows Job Object 連動付きの外部自動 RAM/VRAM 拡縮監督は [basalt-flex-governor](https://github.com/shiitake523/basalt-flex-governor) を参照してください。

## 出典とライセンス

上流の MIT ライセンスと著作権表示（Copyright (c) 2026 Jesús Gulfo）を維持しています。上流由来の GitHub Actions ワークフローおよび composite action は本フォークから削除しましたが、`.github/FUNDING.yml` は本家作者（`jesdga95`）へのスポンサー導線として意図的にそのまま残しています。

[jesdga95/basalt](https://github.com/jesdga95/basalt) から取り込んだ主な修正・最適化：
- Core / P7 バックポート：[0d788e5a](https://github.com/jesdga95/basalt/commit/0d788e5aad0853c6c64ae34d3b0d1d24f31d2a15), [0d61bea7](https://github.com/jesdga95/basalt/commit/0d61bea73a034589a2e6c376fade515d32302c50), [80b9e531](https://github.com/jesdga95/basalt/commit/80b9e531f6c62ac4a2ca9a44adde1b8c52eae43d)
- 安全修正バックポート（`v0.7.2`〜`v0.9.0`）：[a3df5333](https://github.com/jesdga95/basalt/commit/a3df53336497a3665cd44c4be17549a69596e2ab), [4c428c48](https://github.com/jesdga95/basalt/commit/4c428c48f732f55b487a0b30689f13f8c934cf0f), [6fac32c4](https://github.com/jesdga95/basalt/commit/6fac32c42488e0fb92eb20a551089ff411fb62c8), [e2f13755](https://github.com/jesdga95/basalt/commit/e2f13755095d7883a490163f0adcceb1f6c275fa), [6b27be6b](https://github.com/jesdga95/basalt/commit/6b27be6b2a36c7bd26e6d7637e91ae0309983fd6), [edbfb942](https://github.com/jesdga95/basalt/commit/edbfb9420b0dd645a6450ba6ae40431ca461ec99), [2aa1cd51](https://github.com/jesdga95/basalt/commit/2aa1cd51fb34f6f65b1eeb0e96a6c19e94245c24), [9029e2f4](https://github.com/jesdga95/basalt/commit/9029e2f41a0c9c18cf7d12e7b693e2ec22813bd5)
- 高速化バックポート（`v0.7.2`〜`v0.9.0`）：[a5b10b48](https://github.com/jesdga95/basalt/commit/a5b10b487695d487f7f9069510b37aed53c88fc0), [1692f0b8](https://github.com/jesdga95/basalt/commit/1692f0b8024ae0b58011380e47706cef48c6cd52), [61a5d094](https://github.com/jesdga95/basalt/commit/61a5d094a0a8ca37a654e5d84d253746058430b8), [402894d2](https://github.com/jesdga95/basalt/commit/402894d2f0c70301fc6bd1adf58d6350bb40f645), [2ec1fc55](https://github.com/jesdga95/basalt/commit/2ec1fc55a052b36745c7366132986fcbcd3c4b9f), [782ad301](https://github.com/jesdga95/basalt/commit/782ad301870ffbb3c435694ff10961037a8f00d9), [cbce76dc](https://github.com/jesdga95/basalt/commit/cbce76dc88906953d61be963c754a94f1d1860b9), [e11e3d5b](https://github.com/jesdga95/basalt/commit/e11e3d5bfe82f79a2e51f8ce56d8fd03e914eff1), [0122dec3](https://github.com/jesdga95/basalt/commit/0122dec33a4992302d44dfd0a0caf9b38f0d70ba), [ead82fcd](https://github.com/jesdga95/basalt/commit/ead82fcd94d6d1c22c3ccdf876e74e3735a4faf7), [007731b7](https://github.com/jesdga95/basalt/commit/007731b70f02ef0e036abf8fd9b6dc5301442f4c), [d77a9777](https://github.com/jesdga95/basalt/commit/d77a97776e45af676945f3bd8df5d1d20811bc46)

Ebing & Glavaš, [Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs](https://aclanthology.org/2026.emnlp-main.2389/) (EMNLP 2026) の Expert 削減時の補正を Basalt の C++/CUDA に実装しました。学習時より増やす設定はこのフォークでの実験です。[参考記事](https://gist.github.com/namastex888/89d6b67857b793d7cd961258d286dedc) のコードと論文 PDF は同梱していません。

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_LICENSES) · [Upstream](https://github.com/jesdga95/basalt) · [Configuration](docs/configuration/index.md)
