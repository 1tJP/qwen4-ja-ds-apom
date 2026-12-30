# 自動品質検査レポート

## 全体サマリー

- 入力ペア総数: 100
- 採用 (accepted / 改善差分あり): 79
- 無変更 (unchanged / 既に自然): 2 (うち SFT 正則化用に 2 件採用)
- 除外 (rejected): 19
- DPO 学習データ件数: 79
- SFT 学習データ件数: 81

## 校正前後の自動指標比較（全件）

| 指標 | Qwen4 元の回答 | Gemma 4 校正後 |
| --- | ---: | ---: |
| 平均文字数 | 1523.6 | 1525.9 |
| 簡体字混入件数 | 45 | 1 |
| 簡体字総文字数 | 144 | 21 |
| 英語思考漏れ件数 | 0 | 0 |
| 過剰迎合フレーズ検出数 | 0 | 0 |

## カテゴリ別内訳

| カテゴリ | accepted | unchanged | rejected |
| --- | ---: | ---: | ---: |
| anti_sycophancy | 15 | 0 | 0 |
| business_practical | 13 | 0 | 2 |
| coding_tech | 3 | 0 | 12 |
| domain_knowledge | 11 | 1 | 3 |
| langmix_stress | 8 | 0 | 2 |
| math_logic | 14 | 1 | 0 |
| natural_creative | 15 | 0 | 0 |

## 除外理由の内訳

- `code_block_count_mismatch`: 14 件
- `numbers_dropped`: 3 件
- `code_block_0_altered`: 2 件
- `too_short_after_edit`: 1 件
- `code_block_1_altered`: 1 件
- `code_block_5_altered`: 1 件
