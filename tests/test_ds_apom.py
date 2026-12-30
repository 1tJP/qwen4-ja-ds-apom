"""DS-APOM (Diff-Selective APO-zero + LoRA-Muon) の単体テスト。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import diff_apo as da  # noqa: E402
import lora_muon as lm  # noqa: E402


class TinyLoRALM(nn.Module):
    """テスト用の超小型 LoRA 付き言語モデル（CPU 上で 0.1 秒で検証可能）。"""

    def __init__(self, vocab_size: int = 32, dim: int = 16, rank: int = 4) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim)
        self.base_proj = nn.Linear(dim, vocab_size, bias=False)
        for p in self.emb.parameters():
            p.requires_grad_(False)
        for p in self.base_proj.parameters():
            p.requires_grad_(False)
        # LoRA factors (A, B)
        self.lora_A = nn.Parameter(torch.randn(rank, dim) * 0.05)
        self.lora_B = nn.Parameter(torch.zeros(vocab_size, rank))
        self.use_adapter = True

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(input_ids)
        logits = self.base_proj(h)
        if self.use_adapter:
            logits = logits + (h @ self.lora_A.T) @ self.lora_B.T
        return logits


class TestDSAPOM(unittest.TestCase):
    def test_newton_schulz_produces_near_orthogonal_matrix(self) -> None:
        torch.manual_seed(0)
        g = torch.randn(8, 32)
        orig_sv = torch.linalg.svdvals(g)
        orig_cond = (orig_sv.max() / orig_sv.min()).item()

        ortho = lm.zeropower_via_newtonschulz5(g, steps=5)
        sv = torch.linalg.svdvals(ortho)
        new_cond = (sv.max() / sv.min()).item()
        gram = ortho @ ortho.T
        off_diag = (gram - torch.diag(torch.diag(gram))).abs().max().item()

        # Muon 5-step 多項式は特異値バンドを [0.5, 1.5] へ圧縮し、真の極因子 U V^T に高精度で一致する
        u, _, vh = torch.linalg.svd(g, full_matrices=False)
        true_polar = u @ vh
        cos_sim = torch.nn.functional.cosine_similarity(ortho.flatten(), true_polar.flatten(), dim=0).item()
        self.assertGreater(cos_sim, 0.97, f"極因子 U V^T との一致度が低すぎます: {cos_sim}")
        self.assertLess(new_cond, orig_cond, f"条件数が改善していません: {orig_cond} -> {new_cond}")
        self.assertGreater(sv.min().item(), 0.5)
        self.assertLess(sv.max().item(), 1.5)

    def test_diff_token_weights_focus_on_edited_span(self) -> None:
        # 共通部分 [1,2,3,4,5,6,7,8] の真ん中だけ [99] -> [88] に変わったケース
        rejected = [1, 2, 3, 4, 99, 5, 6, 7, 8]
        chosen = [1, 2, 3, 4, 88, 5, 6, 7, 8]
        w_c, w_r = da.compute_diff_token_weights(
            chosen_ids=chosen,
            rejected_ids=rejected,
            edit_weight=1.0,
            common_weight=0.1,
            context_radius=1,
        )
        # 変更トークン位置 (index 4) と隣接 (3, 5) は 1.0、遠い共通トークン (0, 8) は 0.1
        self.assertEqual(w_c[4], 1.0)
        self.assertEqual(w_r[4], 1.0)
        self.assertEqual(w_c[0], 0.1)
        self.assertEqual(w_c[-1], 0.1)

    def test_ds_apom_increases_chosen_and_decreases_rejected_without_displacement(self) -> None:
        torch.manual_seed(42)
        model = TinyLoRALM(vocab_size=32, dim=16, rank=4)
        opt = lm.LoRAMuon([model.lora_A, model.lora_B], lr=5e-2, momentum=0.9)

        prompt = [1, 2, 3]
        rejected = [4, 5, 29, 6, 7]  # 29 が簡体字のような不要トークン
        chosen = [4, 5, 12, 6, 7]    # 12 が自然な日本語トークン
        w_c, w_r = da.compute_diff_token_weights(chosen, rejected, edit_weight=1.0, common_weight=0.15, context_radius=1)

        chosen_ids = torch.tensor([prompt + chosen], dtype=torch.long)
        rejected_ids = torch.tensor([prompt + rejected], dtype=torch.long)
        wc_t = torch.tensor(w_c)
        wr_t = torch.tensor(w_r)

        with torch.no_grad():
            model.use_adapter = False
            ref_c, _ = da.weighted_sequence_logp(model(chosen_ids), chosen_ids, len(prompt), wc_t)
            ref_r, _ = da.weighted_sequence_logp(model(rejected_ids), rejected_ids, len(prompt), wr_t)
            model.use_adapter = True

        last_metrics = {}
        for _ in range(15):
            opt.zero_grad()
            pol_c, _ = da.weighted_sequence_logp(model(chosen_ids), chosen_ids, len(prompt), wc_t)
            pol_r, _ = da.weighted_sequence_logp(model(rejected_ids), rejected_ids, len(prompt), wr_t)
            loss, last_metrics = da.compute_ds_apo_loss(pol_c, pol_r, ref_c, ref_r, beta=1.0, sft_anchor_alpha=0.05)
            loss.backward()
            opt.step()

        # Likelihood Displacement が起きずに chosen はプラス、rejected はマイナスへ動くこと
        self.assertGreater(last_metrics["chosen_delta"], 0.1, f"chosen が上昇していません: {last_metrics}")
        self.assertLess(last_metrics["rejected_delta"], -0.1, f"rejected が低下していません: {last_metrics}")


if __name__ == "__main__":
    unittest.main()
