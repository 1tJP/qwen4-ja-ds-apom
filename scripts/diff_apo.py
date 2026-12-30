"""DS-APOM: Diff-Selective Anchored Preference Optimization with LoRA-Muon.

以下の最新研究を単一のクリーンな学習パイプラインとして融合したカスタム選好最適化モジュール:
1. Diff-Selective Token Weighting (ICLR 2026 Oral TI-DPO の着想 + 校閲ペアの厳密トークン差分):
   元の回答 (rejected) と校閲後 (chosen) のトークン列を SequenceMatcher でアラインメントし、
   実際に修正された差分スパンとその前後文脈に高い重み (edit_weight=1.0)、
   無変更の共通トークン（数式・コード・正しい論理）に低いアンカー重み (common_weight=0.15)
   を付与する。
2. Length-Normalized APO-zero Loss (Contextual AI APO-zero + SimPO 長さ正規化 + ICLR 2025 対策):
   高類似度ペアで通常の DPO が引き起こす Likelihood Displacement（良い回答の確率低下）を防ぐため、
   トークン重み正規化した対数確率比に対して APO-zero 損失を適用する。
   PEFT アダプター無効化 (disable_adapter) で参照モデルをメモリ増ゼロで算出する。
3. LoRA-Muon (arXiv:2606.12921, June 2026):
   低ランク LoRA 行列に対し Newton-Schulz 直交化によるスペクトル最急降下で更新を行う。
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class DiffAPOMConfig:
    beta: float = 0.5
    edit_weight: float = 1.0
    common_weight: float = 0.15
    context_radius: int = 2
    sft_anchor_alpha: float = 0.05  # わずかな chosen 重み付き NLL 正則化で出力崩れを防止
    max_length: int = 2048
    max_prompt_length: int = 512


def compute_diff_token_weights(
    chosen_ids: list[int],
    rejected_ids: list[int],
    edit_weight: float = 1.0,
    common_weight: float = 0.15,
    context_radius: int = 2,
) -> tuple[list[float], list[float]]:
    """chosen / rejected のトークン列を差分比較し、各トークンの重要度重みを返す。"""
    w_chosen = [common_weight] * len(chosen_ids)
    w_rejected = [common_weight] * len(rejected_ids)

    matcher = difflib.SequenceMatcher(None, rejected_ids, chosen_ids, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        # 差分スパンと前後 context_radius トークンに高い重みを設定
        r_start = max(0, i1 - context_radius)
        r_end = min(len(rejected_ids), i2 + context_radius)
        for idx in range(r_start, r_end):
            w_rejected[idx] = edit_weight

        c_start = max(0, j1 - context_radius)
        c_end = min(len(chosen_ids), j2 + context_radius)
        for idx in range(c_start, c_end):
            w_chosen[idx] = edit_weight

    return w_chosen, w_rejected


def weighted_sequence_logp(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    response_start: int,
    token_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """回答部分のトークン単位 log p と、重み付き平均 log p を計算する。

    Args:
        logits: shape (1, seq_len, vocab_size)
        input_ids: shape (1, seq_len)
        response_start: 回答トークンが始まるインデックス (>= 1)
        token_weights: shape (resp_len,) 回答各トークンの重み

    Returns:
        (weighted_mean_logp, raw_per_token_logp)
    """
    seq_len = input_ids.size(1)
    if response_start < 1 or response_start >= seq_len:
        raise ValueError(f"Invalid response_start={response_start} for seq_len={seq_len}")

    # 次トークン予測のため 1 トークンずらす
    shift_logits = logits[0, response_start - 1 : seq_len - 1, :]
    shift_labels = input_ids[0, response_start:seq_len]

    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    per_token_logp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

    weights = token_weights[: per_token_logp.size(0)].to(device=per_token_logp.device, dtype=torch.float32)
    weight_sum = weights.sum().clamp_min(1e-6)
    weighted_mean = (per_token_logp * weights).sum() / weight_sum
    return weighted_mean, per_token_logp


def compute_ds_apo_loss(
    policy_chosen_wlogp: torch.Tensor,
    policy_rejected_wlogp: torch.Tensor,
    ref_chosen_wlogp: torch.Tensor,
    ref_rejected_wlogp: torch.Tensor,
    beta: float = 0.5,
    sft_anchor_alpha: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Length-Normalized Diff-Selective APO-zero 損失を計算する。

    L_APO_zero = -sigmoid(beta * (log pi(y_w) - log ref(y_w)))
                 + sigmoid(beta * (log pi(y_l) - log ref(y_l)))
                 + 1.0  (非負化のための定数シフト)
                 - sft_anchor_alpha * policy_chosen_wlogp
    """
    chosen_delta = policy_chosen_wlogp - ref_chosen_wlogp.detach()
    rejected_delta = policy_rejected_wlogp - ref_rejected_wlogp.detach()

    # APO-zero の本質: chosen を絶対的に押し上げ、rejected を絶対的に押し下げる
    apo_loss = 1.0 - torch.sigmoid(beta * chosen_delta) + torch.sigmoid(beta * rejected_delta)
    nll_anchor = -policy_chosen_wlogp
    total_loss = apo_loss + sft_anchor_alpha * nll_anchor

    metrics = {
        "loss": float(total_loss.detach().item()),
        "apo_loss": float(apo_loss.detach().item()),
        "chosen_delta": float(chosen_delta.detach().item()),
        "rejected_delta": float(rejected_delta.detach().item()),
        "margin": float((chosen_delta - rejected_delta).detach().item()),
    }
    return total_loss, metrics


def prepare_pair_tensors(
    tokenizer: Any,
    prompt_text: str,
    chosen_text: str,
    rejected_text: str,
    cfg: DiffAPOMConfig,
) -> dict[str, Any] | None:
    """1 ペアをプロンプト + 回答トークン ID と差分重みテンソルへ変換する。"""
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if len(prompt_ids) > cfg.max_prompt_length:
        prompt_ids = prompt_ids[-cfg.max_prompt_length :]
    if len(prompt_ids) == 0:
        return None

    eos_id = tokenizer.eos_token_id
    max_resp = max(32, cfg.max_length - len(prompt_ids) - 1)

    chosen_ids = tokenizer.encode(chosen_text, add_special_tokens=False)[:max_resp]
    rejected_ids = tokenizer.encode(rejected_text, add_special_tokens=False)[:max_resp]
    if eos_id is not None:
        chosen_ids = chosen_ids + [eos_id]
        rejected_ids = rejected_ids + [eos_id]

    if not chosen_ids or not rejected_ids:
        return None

    w_chosen, w_rejected = compute_diff_token_weights(
        chosen_ids=chosen_ids,
        rejected_ids=rejected_ids,
        edit_weight=cfg.edit_weight,
        common_weight=cfg.common_weight,
        context_radius=cfg.context_radius,
    )

    return {
        "chosen_input_ids": torch.tensor([prompt_ids + chosen_ids], dtype=torch.long),
        "rejected_input_ids": torch.tensor([prompt_ids + rejected_ids], dtype=torch.long),
        "response_start": len(prompt_ids),
        "w_chosen": torch.tensor(w_chosen, dtype=torch.float32),
        "w_rejected": torch.tensor(w_rejected, dtype=torch.float32),
        "edit_fraction_chosen": sum(1 for w in w_chosen if w >= cfg.edit_weight) / len(w_chosen),
        "edit_fraction_rejected": sum(1 for w in w_rejected if w >= cfg.edit_weight) / len(w_rejected),
    }
