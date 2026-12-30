"""quality_filter.py の単体テスト。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import quality_filter as qf  # noqa: E402


class TestQualityFilter(unittest.TestCase):
    def test_japanese_kanji_not_flagged_as_simplified_cn(self) -> None:
        ja_text = "日本の著作権法における引用の要件と、統計的な不偏分散の計算手順を整理します。"
        count, chars = qf.count_simplified_cn(ja_text)
        self.assertEqual(count, 0, f"日本語漢字が誤検出された: {chars}")

    def test_simplified_cn_detected(self) -> None:
        mixed = "この処理は系统の性能を向上させるため、我们が设置を確認します。"
        count, chars = qf.count_simplified_cn(mixed)
        self.assertGreaterEqual(count, 2)
        self.assertIn("们", chars)

    def test_accepts_good_polish_pair(self) -> None:
        rec = {
            "id": "t1",
            "category": "coding_tech",
            "prompt": "Pythonで辞書のソート方法を教えて",
            "original_response": (
                "素晴らしい質問ですね！Pythonにおいて、辞書のリストをソートすることを行うことができます。\n"
                "```python\n"
                "items.sort(key=lambda x: (x['cat'], -x['price']))\n"
                "```\n"
                "この方法を使用することは非常に効率的であり、注目に値します。"
            ),
            "revised_response": (
                "Pythonでは `sort` の `key` にタプルを指定して複数条件でソートできます。\n"
                "```python\n"
                "items.sort(key=lambda x: (x['cat'], -x['price']))\n"
                "```\n"
                "この書き方なら1回のソートで簡潔に処理できます。"
            ),
        }
        ev = qf.evaluate_pair(rec)
        self.assertEqual(ev.status, "accepted", f"想定外の結果: {ev.reasons}")
        self.assertGreater(ev.metrics["orig_sycophancy"], ev.metrics["rev_sycophancy"])

    def test_rejects_meta_prefix_and_code_corruption(self) -> None:
        rec = {
            "id": "t2",
            "category": "coding_tech",
            "prompt": "SQLの例を出して",
            "original_response": "以下が例です。\n```sql\nSELECT id, name FROM users WHERE active = 1;\n```\n以上です。",
            "revised_response": "修正しました：\n以下が例です。\n```sql\nDROP TABLE users;\n```\n以上です。",
        }
        ev = qf.evaluate_pair(rec)
        self.assertEqual(ev.status, "rejected")
        self.assertIn("meta_prefix_in_revised", ev.reasons)
        self.assertTrue(any(r.startswith("code_block_0_altered") for r in ev.reasons))

    def test_allows_large_cleanup_when_english_leak_removed(self) -> None:
        rec = {
            "id": "t3",
            "category": "domain_knowledge",
            "prompt": "沸点とは何ですか？",
            "original_response": (
                "The user is asking about boiling point in Japanese. Let me explain clearly.\n"
                "沸点とは、液体の飽和蒸気圧が外圧と等しくなり、液体内部からも気化が起こる温度のことです。"
            ),
            "revised_response": (
                "沸点とは、液体の飽和蒸気圧が周囲の圧力と等しくなり、液体の内部からも気化が始まる温度のことです。"
            ),
        }
        ev = qf.evaluate_pair(rec)
        self.assertEqual(ev.status, "accepted", f"英語漏れ除去が誤って除外された: {ev.reasons}")
        self.assertTrue(ev.metrics["orig_english_leak"])
        self.assertFalse(ev.metrics["rev_english_leak"])

    def test_unchanged_pair_excluded_from_dpo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pairs_file = tmp_path / "pairs.jsonl"
            records = [
                {
                    "id": "p1",
                    "category": "natural_creative",
                    "prompt": "自己紹介して",
                    "original_response": "これはすでに自然な日本語で書かれた回答であり、変更は必要ありません。",
                    "revised_response": "これはすでに自然な日本語で書かれた回答であり、変更は必要ありません。",
                },
                {
                    "id": "p2",
                    "category": "math_logic",
                    "prompt": "確率を教えて",
                    "original_response": "素晴らしい質問ですね！確率は $1/2$ を行うことができます。値は50%です。",
                    "revised_response": "確率は $1/2$ です。割合にすると50%になります。",
                },
            ]
            pairs_file.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            out_dir = tmp_path / "out"
            summary = qf.build_datasets(pairs_file, out_dir)
            self.assertEqual(summary["accepted"], 1)
            self.assertEqual(summary["unchanged"], 1)
            self.assertEqual(summary["dpo_count"], 1)
            self.assertTrue((out_dir / "quality_report.md").exists())
            self.assertTrue((out_dir / "human_review.md").exists())


if __name__ == "__main__":
    unittest.main()
