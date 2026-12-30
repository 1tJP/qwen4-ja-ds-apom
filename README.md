# qwen4-ja-ds-apom

**Google AI Pro 付属の Google Colab（追加課金ゼロ・消費 18.81 / 200 CCU）だけ**で、`Gemma 4 31B` を日本語校閲の教師モデルとして `Qwen4-35B-A3B` の日本語出力（簡体字混入・英語混ざり・翻訳調）を改善する実験リポジトリです。

単なる SFT / 標準 DPO にとどまらず、2025〜2026 年の最新論文 3 本を融合したカスタム最適化手法 **`DS-APOM`（Diff-Selective Anchored Preference Optimization with LoRA-Muon）** を PyTorch で自前実装し、同一データ・同一 LoRA 条件で **Base vs Standard-DPO vs DS-APOM** の三つ巴比較を行いました。

---

## 実験のハイライト

- **コスト**: Google AI Pro 付属の Colab T4 High-RAM（VRAM 15GB / RAM 50GB, 2.17 CCU/hr）のみで全工程を完走。消費 CCU は **合計 18.81 CCU**（残高 199.79 → 180.98 CCU）。外部 API 課金ゼロ。
- **教師データ品質**: Qwen4 のパイロット 100 問回答では **45 / 100 問（計 144 文字）に簡体字が混入**。Gemma 4 31B の校閲により **1 / 100 問**（簡体字の成り立ちを解説する設問のみ）まで除去し、自動品質検査（コード・数式・数値保護）を通過した **79 ペア** を学習に使用。
- **配布サイズ**: `Qwen4-35B-A3B` は N-gram 埋め込み込みで実パラメータ約 57B の巨大 MoE ですが、Attention 層のみ `rsLoRA`（全パラメータの 0.0301%、MoE ルーター完全固定）＋ `llama.cpp` 向け GGUF 化により、**6.89 MB の軽量 LoRA アダプター** として出力・実機動作を確認。
- **未知のホールドアウト 20 問の結果**: たった 79 ペアの学習で、Base で **8 / 20 問（14 文字）** 発生していた簡体字混入が、Standard-DPO / DS-APOM ともに **4 / 20 問（6 文字、57% 削減）** へ半減。特に一般ドメインで簡体字が出ていた 6 問は **6 / 6 問（100%）でゼロ** に改善。

---

## 提案手法: `DS-APOM` の設計

元の回答と校閲後の回答は **約 85〜95% が同じ文章** であり、修正したいのは簡体字混入や不自然な語順の数トークンだけです。このような高類似度ペア（Contrastive Revisions）に対し、以下の 3 論文の知見を役割が重複しない 3 レイヤーへ融合しました。

### 1. どこを学ぶか — Diff-Selective Token Weighting（ICLR 2026 Oral *TI-DPO* 着想）
- 学習ペアの `chosen` と `rejected` のトークン列を `SequenceMatcher` で厳密にアラインメントします（[`scripts/diff_apo.py`](scripts/diff_apo.py)）。
- 実際に修正された差分スパンと前後 2 トークンに高い重み $w_t = 1.0$、無変更の数式・コード・正しい文には弱いアンカー重み $w_t = 0.15$ を付与します。
- 本実験の 79 ペアでは、平均 **34.0%** のトークンへ勾配を重点配分しました。

### 2. どう評価するか — Length-Normalized APO-zero（Contextual AI *APO-zero* × ICLR 2025 対策 × *SimPO* 長さ正規化）
- ICLR 2025 (*Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization*) で指摘された「類似ペアで標準 DPO を行うと良い回答の確率まで低下する問題」を防ぐため、差分重みで長さ正規化した対数確率比に対して **APO-zero** を適用します。

$$
\Delta_w = \frac{\sum_t w_t^{(+)} \left(\log \pi_\theta(y_t^+) - \log \pi_{\text{ref}}(y_t^+)\right)}{\sum_t w_t^{(+)}}, \quad
\Delta_l = \frac{\sum_t w_t^{(-)} \left(\log \pi_\theta(y_t^-) - \log \pi_{\text{ref}}(y_t^-)\right)}{\sum_t w_t^{(-)}}
$$

$$
\mathcal{L}_{\text{DS-APO}} = 1 - \sigma(\beta \Delta_w) + \sigma(\beta \Delta_l) - \alpha \bar{\ell}_w
$$

- **T4 15GB で OOM しない分離 Backward トリック**: APO-zero は $\Delta_w$ 項と $\Delta_l$ 項が加法分離できるため、`chosen` と `rejected` を 1 本ずつ forward / backward して計算グラフを即解放することで、数学的に完全同一な勾配を保ったままピーク VRAM を半減しています（[`scripts/train_ds_apom.py`](scripts/train_ds_apom.py)）。

### 3. どう重みを動かすか — `LoRA-Muon`（arXiv:2606.12921, 2026年6月）＋ MoE ルーター完全固定
- 2D の LoRA 低ランク行列 $(A, B)$ のモーメンタム勾配を **Newton-Schulz 5 ステップ反復** で極因子 $\text{msign}(G) \approx UV^\top$ へ直交化し、アスペクト比スケーリングと Split Weight Decay を組み合わせた `LoRA-Muon` を実装しました（[`scripts/lora_muon.py`](scripts/lora_muon.py)）。
- 2 次モーメントを保持しないため省メモリであり、さらに MoE 忘却研究に倣って **MoE ルーター層には一切 LoRA を貼らず完全固定**（Attention `q_proj, k_proj, v_proj, o_proj` のみ `rsLoRA`）としています。

---

## 三つ巴評価結果（ホールドアウト 20 問）

学習データに一切含まれない 20 問（[`data/eval_20_prompts.jsonl`](data/eval_20_prompts.jsonl)）を、同一ベース量子化（`Qwen4-35B-A3B-UD-Q4_K_M`）・同一推論エンジン（`llama-server`）・同一生成条件（`temperature=0.7, top_p=0.9, enable_thinking=false`）で評価しました。全 20 問の回答全文は [`results/three_way_comparison.md`](results/three_way_comparison.md) に掲載しています。

### 定量比較

| 指標 | Base (`Qwen4-35B-A3B`) | Standard-DPO (`AdamW`, 一様重み) | DS-APOM (`LoRA-Muon`, 差分 APO-zero) |
| --- | ---: | ---: | ---: |
| 学習時間 (T4 High-RAM, 79ペア×2ep) | - | 約 42 分 | **38.0 分** |
| GGUF LoRA ファイルサイズ | - | 6.89 MB | **6.89 MB** |
| 学習終盤 5 step 平均 `chosen_delta`（※1） | - | +0.0544 | +0.0069 |
| 学習終盤 5 step 平均 `rejected_delta`（※1） | - | -0.1015 | -1.0352 |
| 学習終盤 5 step 平均 `margin`（※1） | - | +0.1560 | +1.0421 |
| **簡体字混入件数 (/20 問)**（※2） | 8 | **4 (-50%)** | **4 (-50%)** |
| **簡体字総文字数**（※2） | 14 | **6 (-57%)** | **6 (-57%)** |
| 一般ドメイン簡体字除去率 (対象 6 問) | 0 / 6 | **6 / 6 (100%)** | **6 / 6 (100%)** |
| 平均文字数 | 1275.9 | 1387.5 | 1491.3 |
| 出力上限 (`1,200 tok`) 到達件数 (/20 問) | 6 | 6 | 6 |

- **※1（マージン値の解釈に関する注意）**: `Standard-DPO` は全トークン一様重み・`beta=0.1`・`lr=5e-5`、`DS-APOM` は差分重み（`edit=1.0, common=0.15`）・`beta=0.5`・`lr=2e-3` でそれぞれ計測した値です。評価に用いたトークン重みとハイパーパラメータが異なるため、`margin` の数値比（`+1.0421` vs `+0.1560`）をもって性能差を直接比較することはできません。また、DS-APOM のマージン拡大は主に `rejected_delta` の低下によるものです。
- **※2（v0.1 の評価上の限界）**: 3 モデルとも 20 問中 6 問（`eval_004, 005, 009, 018, 019, 020`、計 18 / 60 回答 = 30%）で生成上限の 1,200 トークンに達しており、文末が途中打ち切りになっている回答を含みます。さらに乱数シード未固定・単回生成（`temperature=0.7`）のため、**現時点の v0.1 の結果だけでは「DS-APOM が標準 DPO より優れている」と結論づける十分な証拠にはなりません。**

### 定性比較と正直な考察（良かった点・見つかった課題）

1. **日本語の自然さと多言語混入の改善**
   - `eval_002`（連続割引計算）では、Base が末尾で「24%引き相当」と誤計算し、Standard-DPO は「第一次引き・第二次引き」という中国語直訳表現を残したのに対し、**DS-APOM は「最初の 20%引き」「さらに 10%引き」「840円（28%引き）」と日本語・計算ともに最も自然かつ正確**でした。
   - `eval_016`（夏の夕立の情景描写）では、Base の誤字・造語（「朱みに染まり」「回する音」）や Standard-DPO の不自然な語（「竹とんぼの葉」）が消え、DS-APOM の語彙品質は改善しました（ただし文同士のつながりにはなお推敲の余地があります）。
   - `eval_003` で Base に混入していたドイツ語 `aber` や中国語 `逻辑` は、両手法とも完全に消失しました。

2. **見つかった課題と次フェーズへの知見**
   - **論理推論の揺らぎ**: `DS-APOM` の `LoRA-Muon` 学習率 `lr=2e-3` は 79 件の小規模データには強すぎた兆候があり、`eval_003`（論理学・後件肯定の誤謬）では Standard-DPO が正解したのに対し、DS-APOM は結論を取り違えました。
   - **助詞・文脈の自然さ**: `eval_017` の DS-APOM 出力には「地元の人の话しかける勇気を持つ」のように、簡体字だけでなく助詞の誤りも残存しています。簡体字カウントだけでなく、日本語の自然さ・助詞・文のつながり自体を測る評価軸が必要です。
   - **生成上限による途中打ち切り**: 学習データ生成・評価ともに `max_tokens=1200` では長文解説（コード・専門知識）が途中で切れやすく、次回は上限引き上げと `finish_reason` の記録が必須です。

---

## 今後の改善案（v0.2 以降でいつか試してみたいこと）

本リポジトリは 79 ペアによる初回パイロット検証（v0.1）です。Colab の CCU もまだ 180 以上残っているため、v0.2 では以下の優先順位で検証をやり直す予定です。

### 1. 評価基盤の厳密化（最優先）
- **生成上限の引き上げと `finish_reason` 記録**: `max_tokens` を 2,048〜3,072 へ拡大し、途中打ち切り率と終了理由をすべて JSONL に記録する。
- **乱数シード固定・複数回評価**: 同一シードでの決定論的比較に加え、複数シード（例: 3〜5 回）の平均・分散で評価し、サンプリング揺らぎを排除する。
- **共通評価関数での選好マージン計測**: 全手法のチェックポイントを共通の一様重み／差分重み評価関数で揃え、フェアに比較する。
- **日本語の自然さ評価セット整備**: 簡体字・英語混入率に加え、助詞・語順・文のつながり・迎合耐性を測るブラインド評価（人手 + LLM-as-a-Judge）と、数学・論理・コード実行の自動正答チェックを導入する。

### 2. 4 条件アブレーション実験（手法の有効性検証）

「どの構成要素がどれだけ効いているか」を切り分けるため、同一ハイパーパラメータ探索・同一データ・同一評価セットで以下の 4 条件を比較します。

| 実験 | 差分トークン重み (Diff-Selective) | 損失関数 | 最適化手法 |
| --- | --- | --- | --- |
| **A** | なし（一様） | 標準 DPO | AdamW |
| **B** | あり | 標準 DPO | AdamW |
| **C** | あり | APO-zero | AdamW |
| **D** | あり | APO-zero | LoRA-Muon |

### 3. 学習レシピとデータの拡張（高〜中優先）
- **学習率の適正化**: `LoRA-Muon` の学習率を `2e-3` から `5e-4` 付近へ下げ、論理推論 (`eval_003` 等) を崩さずに日本語品質だけを引き上げられるか検証する。
- **データ件数の拡張（79 ペア → 300〜500 ペア）**: 漢字圏の歴史・専門技術・長文コーディング・論理パズル・日常対話を拡充する。
- **簡体字トークンへの追加ペナルティ & 対象層拡張**: 「簡体字 → 日本語漢字」の修正トークンへの重み増強、および Attention 以外の層（共有 MLP や `lm_head` など）への軽量適用を検証する。

---

## GGUF LoRA アダプターの使い方 (`llama.cpp`)

[`artifacts/qwen4-35b-ja-ds-apom-lora.gguf`](artifacts/qwen4-35b-ja-ds-apom-lora.gguf)（6.89 MB）または [`artifacts/qwen4-35b-ja-standard-dpo-lora.gguf`](artifacts/qwen4-35b-ja-standard-dpo-lora.gguf)（6.89 MB）は、ベースモデルの GGUF に `--lora` で重ねてそのまま実行できます。

```bash
llama-cli \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --lora artifacts/qwen4-35b-ja-ds-apom-lora.gguf \
  --chat-template-kwargs '{"enable_thinking": false}'
```

効き目を弱めたい場合は `--lora-scaled artifacts/qwen4-35b-ja-ds-apom-lora.gguf:0.5` のようにスケール調整もできます。

---

## ディレクトリ構成

```text
qwen4-ja-ds-apom/
├── README.md
├── LICENSE
├── artifacts/
│   ├── qwen4-35b-ja-ds-apom-lora.gguf         # DS-APOM 学習済み GGUF LoRA (6.89 MB)
│   └── qwen4-35b-ja-standard-dpo-lora.gguf    # 比較用 Standard-DPO GGUF LoRA (6.89 MB)
├── data/
│   ├── pilot_100_prompts.jsonl                # パイロット用 100 問（7 カテゴリ）
│   ├── eval_20_prompts.jsonl                  # ホールドアウト評価用 20 問
│   └── pilot_79_dpo_pairs.jsonl               # 自動品質検査を通過した 79 校閲ペア
├── prompts/
│   └── proofread_system.txt                   # Gemma 4 31B 用 日本語校閲システムプロンプト
├── results/
│   ├── quality_report.md                      # 100 問校閲の自動品質検査レポート
│   ├── three_way_comparison.md                # ホールドアウト 20 問の三つ巴全文比較
│   ├── eval_base.jsonl                        # Base 評価出力
│   ├── eval_standard_dpo.jsonl                # Standard-DPO 評価出力
│   ├── eval_ds_apom.jsonl                     # DS-APOM 評価出力
│   ├── train_log_ds_apom.jsonl                # DS-APOM 学習ログ
│   └── train_log_standard_dpo.jsonl           # Standard-DPO 学習ログ
├── scripts/
│   ├── lora_muon.py                           # LoRA-Muon (Newton-Schulz 直交化) 実装
│   ├── diff_apo.py                            # 差分トークン重み付け + 正規化 APO-zero 実装
│   ├── train_ds_apom.py                       # Unsloth GGUF 直接 LoRA + 分離 Backward 学習
│   ├── eval_gguf_lora.py                      # llama-server --lora 評価スクリプト
│   ├── quality_filter.py                      # 自動品質検査・DPO/SFT データセット生成
│   ├── run_qwen4_llamacpp.py                  # Qwen4 並列回答生成
│   └── run_gemma4_llamacpp.py                 # Gemma 4 日本語校閲
└── tests/
    ├── test_ds_apom.py                        # LoRA-Muon / Diff-APO 単体テスト
    └── test_quality_filter.py                 # 品質フィルタ単体テスト
```

## テストの実行

```bash
python -m unittest discover -s tests -v
```

## 参考文献

- **TI-DPO (ICLR 2026 Oral)**: Token-Importance Guided Direct Preference Optimization
- **APO (Contextual AI, 2024)**: *Anchored Preference Optimization and Contrastive Revisions: Addressing Underspecification in Alignment*
- **Likelihood Displacement (ICLR 2025)**: *Unintentional Unalignment: Likelihood Displacement in Direct Preference Optimization*
- **LoRA-Muon (June 2026)**: *LoRA-Muon: Spectral Steepest Descent on the Low-Rank Manifold* (arXiv:2606.12921)
- **SimPO (NeurIPS 2024)**: *SimPO: Simple Preference Optimization with a Reference-Free Reward*

## ライセンス

- 本リポジトリのコード・データセット・LoRA アダプター: **Apache License 2.0**
- 教師モデル (`google/gemma-4-31B-it` / `unsloth/gemma-4-31B-it-GGUF`): **Apache License 2.0**
- ベースモデル (`Qwen/Qwen4-35B-A3B` / `unsloth/Qwen4-35B-A3B-GGUF`): Qwen ベースモデルのライセンスに従います。
