"""LoRA-Muon オプティマイザ実装。

2026年6月論文 "LoRA-Muon: Spectral Steepest Descent on the Low-Rank Manifold"
(arXiv:2606.12921) および Muon (Newton-Schulz 直交化によるスペクトル最急降下)
のアイデアを、LoRA の低ランク行列 (A, B) 向けに PyTorch で実装したモジュール。

特徴:
- 2D 行列パラメータに対し、モーメンタム勾配を Newton-Schulz 反復（5 ステップ）で
  直交化 (msign(G) ≈ U V^T) し、スペクトルノルム最急降下で更新する。
- AdamW のような 2 次モーメント (v_t) を保持しないためメモリ消費が小さい。
- ランク・幅に依存しにくいスケーリング sqrt(max(1, rows / cols)) と
  分離 weight decay（Split Weight Decay）を適用する。
- 1D パラメータ（bias 等）が混ざった場合は自動的に軽量な AdamW 風更新へフォールバックする。
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Newton-Schulz 5 ステップ反復で 2D 行列の極因子 msign(G) ≈ U V^T を近似する。"""
    if g.ndim != 2:
        raise ValueError(f"2D tensor expected, got shape {tuple(g.shape)}")

    # Muon 標準の 5 次多項式係数（収束速度と数値安定性のバランスがよい組）
    a, b, c = 3.4445, -4.7750, 2.0315

    # T4 (SM75) は bfloat16 の演算速度が遅いため、計算精度と速度の両立で float32 を使用
    # （LoRA 行列は r x d で小さいため float32 でも計算・メモリコストは極小）
    x = g.float()
    transposed = False
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True

    norm = x.norm()
    if norm < eps:
        return torch.zeros_like(g)
    x = x / (norm + eps)

    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    if transposed:
        x = x.T
    return x.to(dtype=g.dtype)


class LoRAMuon(Optimizer):
    """LoRA 低ランク行列向けスペクトル最急降下オプティマイザ (LoRA-Muon)。"""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
        aux_lr_scale: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
            aux_lr_scale=aux_lr_scale,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            beta: float = group["momentum"]
            nesterov: bool = group["nesterov"]
            ns_steps: int = group["ns_steps"]
            wd: float = group["weight_decay"]
            aux_lr_scale: float = group["aux_lr_scale"]
            eps: float = group["eps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("LoRAMuon does not support sparse gradients")

                state = self.state[p]

                if p.ndim == 2:
                    # 2D LoRA 行列 (A, B) に対するスペクトル最急降下
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(grad, dtype=torch.float32)
                    buf: torch.Tensor = state["momentum_buffer"]
                    buf.mul_(beta).add_(grad.float(), alpha=1.0 - beta)
                    update_in = grad.float().mul(1.0 - beta).add(buf, alpha=beta) if nesterov else buf

                    ortho = zeropower_via_newtonschulz5(update_in, steps=ns_steps)

                    # アスペクト比スケーリング（低ランク行列 r x d で異なる層間の更新幅を揃える）
                    rows, cols = p.shape
                    scale = math.sqrt(max(1.0, rows / max(cols, 1)))

                    # Split Weight Decay (decoupled)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    p.add_(ortho.to(dtype=p.dtype), alpha=-lr * scale)
                else:
                    # 1D パラメータ用フォールバック（軽量 decoupled SGD + momentum）
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(grad, dtype=torch.float32)
                    buf = state["momentum_buffer"]
                    buf.mul_(beta).add_(grad.float(), alpha=1.0 - beta)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * aux_lr_scale * wd)
                    denom = buf.norm() + eps
                    p.add_((buf / denom).to(dtype=p.dtype), alpha=-lr * aux_lr_scale)

        return loss
