"""Qwen4-35B-A3B 向け DS-APOM / Standard-DPO LoRA 学習スクリプト。

Colab T4 High-RAM (15GB VRAM / 50GB RAM) でも安定動作するよう、
Unsloth の GGUF 直接 LoRA (gguf_packed=True, offload_layers="auto") と
参照モデル対数確率の事前キャッシュ、rsLoRA + MoE ルーター完全固定を組み合わせる。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import diff_apo as da  # noqa: E402
import lora_muon as lm  # noqa: E402


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt(tokenizer: Any, user_prompt: str) -> str:
    messages = [{"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def compute_standard_dpo_loss(
    policy_chosen_logp: torch.Tensor,
    policy_rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor,
    ref_rejected_logp: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    chosen_delta = policy_chosen_logp - ref_chosen_logp.detach()
    rejected_delta = policy_rejected_logp - ref_rejected_logp.detach()
    margin = chosen_delta - rejected_delta
    loss = -torch.nn.functional.logsigmoid(beta * margin)
    return loss, {
        "loss": float(loss.detach().item()),
        "chosen_delta": float(chosen_delta.detach().item()),
        "rejected_delta": float(rejected_delta.detach().item()),
        "margin": float(margin.detach().item()),
    }


def forward_weighted_logp(
    model: Any,
    input_ids: torch.Tensor,
    response_start: int,
    token_weights: torch.Tensor,
    use_grad: bool,
) -> torch.Tensor:
    device = next(p.device for p in model.parameters() if p.device.type == "cuda")
    ids = input_ids.to(device)
    if use_grad:
        out = model(input_ids=ids, use_cache=False)
        wlogp, _ = da.weighted_sequence_logp(out.logits, ids, response_start, token_weights)
        del out
        return wlogp
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
        wlogp, _ = da.weighted_sequence_logp(out.logits, ids, response_start, token_weights)
        del out
        return wlogp.detach()


def backward_decoupled_step(
    model: Any,
    sample: dict[str, Any],
    method: str,
    cfg: da.DiffAPOMConfig,
    grad_accum: int,
) -> dict[str, float]:
    """chosen と rejected を 1 本ずつ backward して計算グラフを即解放し、ピーク VRAM を半減する。"""
    ref_c_val = float(sample["ref_chosen_wlogp"].item())
    ref_r_val = float(sample["ref_rejected_wlogp"].item())

    if method == "ds_apom":
        # APO-zero は chosen 項と rejected 項が加法分離できるため、厳密同一勾配のまま 1 本ずつ解放可能
        pol_c = forward_weighted_logp(
            model, sample["chosen_input_ids"], sample["response_start"], sample["w_chosen"], use_grad=True
        )
        chosen_delta = pol_c - ref_c_val
        loss_c = (1.0 - torch.sigmoid(cfg.beta * chosen_delta)) - cfg.sft_anchor_alpha * pol_c
        (loss_c / grad_accum).backward()
        c_delta_f = float(chosen_delta.detach().item())
        loss_c_f = float(loss_c.detach().item())
        del pol_c, chosen_delta, loss_c
        torch.cuda.empty_cache()

        pol_r = forward_weighted_logp(
            model, sample["rejected_input_ids"], sample["response_start"], sample["w_rejected"], use_grad=True
        )
        rejected_delta = pol_r - ref_r_val
        loss_r = torch.sigmoid(cfg.beta * rejected_delta)
        (loss_r / grad_accum).backward()
        r_delta_f = float(rejected_delta.detach().item())
        loss_r_f = float(loss_r.detach().item())
        del pol_r, rejected_delta, loss_r
        torch.cuda.empty_cache()

        return {
            "loss": loss_c_f + loss_r_f,
            "chosen_delta": c_delta_f,
            "rejected_delta": r_delta_f,
            "margin": c_delta_f - r_delta_f,
        }

    # Standard-DPO: 連鎖律でスカラー勾配係数を先に求め、1 本ずつ backward して VRAM を半減する
    pol_c_ng = forward_weighted_logp(
        model, sample["chosen_input_ids"], sample["response_start"], sample["w_chosen"], use_grad=False
    )
    pol_r_ng = forward_weighted_logp(
        model, sample["rejected_input_ids"], sample["response_start"], sample["w_rejected"], use_grad=False
    )
    c_delta_f = float(pol_c_ng.item()) - ref_c_val
    r_delta_f = float(pol_r_ng.item()) - ref_r_val
    margin_f = c_delta_f - r_delta_f
    loss_f = float(-torch.nn.functional.logsigmoid(torch.tensor(cfg.beta * margin_f)).item())
    # d/d(margin) [-log sigmoid(beta * margin)] = -beta * sigmoid(-beta * margin)
    coeff = float(-cfg.beta * torch.sigmoid(torch.tensor(-cfg.beta * margin_f)).item())
    del pol_c_ng, pol_r_ng

    pol_c = forward_weighted_logp(
        model, sample["chosen_input_ids"], sample["response_start"], sample["w_chosen"], use_grad=True
    )
    ((coeff * pol_c) / grad_accum).backward()
    del pol_c
    torch.cuda.empty_cache()

    pol_r = forward_weighted_logp(
        model, sample["rejected_input_ids"], sample["response_start"], sample["w_rejected"], use_grad=True
    )
    ((-coeff * pol_r) / grad_accum).backward()
    del pol_r
    torch.cuda.empty_cache()

    return {
        "loss": loss_f,
        "chosen_delta": c_delta_f,
        "rejected_delta": r_delta_f,
        "margin": margin_f,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DS-APOM / Standard-DPO LoRA 学習")
    parser.add_argument("--dataset", type=Path, required=True, help="dpo_train.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="出力ディレクトリ")
    parser.add_argument("--method", choices=["ds_apom", "standard_dpo"], default="ds_apom")
    parser.add_argument("--model-name", default="unsloth/Qwen4-35B-A3B-GGUF")
    parser.add_argument("--gguf-file", default="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0, help="0 の場合は手法既定値を使用")
    parser.add_argument("--beta", type=float, default=0.0, help="0 の場合は手法既定値を使用")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    lr = args.lr if args.lr > 0 else (2e-3 if args.method == "ds_apom" else 5e-5)
    beta = args.beta if args.beta > 0 else (0.5 if args.method == "ds_apom" else 0.1)

    print(f"=== 学習開始: method={args.method}, lr={lr}, beta={beta}, epochs={args.epochs} ===", flush=True)

    from unsloth import FastLanguageModel

    t_load = time.time()
    load_kwargs: dict[str, Any] = dict(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        offload_embedding="auto",
        text_only=True,
        token=False,
    )
    if args.gguf_file:
        load_kwargs["gguf_file"] = args.gguf_file
        load_kwargs["gguf_packed"] = True
        load_kwargs["offload_layers"] = "auto"

    model, tokenizer = FastLanguageModel.from_pretrained(**load_kwargs)

    # Attention 層のみに rsLoRA を適用し、MoE ルーターおよびエキスパート経路の忘却を防止する
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        use_rslora=True,
        random_state=args.seed,
    )
    model.print_trainable_parameters()
    print(f"[load] モデル準備完了 ({time.time()-t_load:.1f}s)", flush=True)

    # データセットのトークン化 & 差分重み付け
    raw_pairs = load_jsonl(args.dataset)
    cfg = da.DiffAPOMConfig(
        beta=beta,
        edit_weight=1.0,
        common_weight=0.15 if args.method == "ds_apom" else 1.0,
        context_radius=2,
        sft_anchor_alpha=0.05 if args.method == "ds_apom" else 0.0,
        max_length=args.max_seq_length,
        max_prompt_length=min(512, args.max_seq_length // 3),
    )

    samples: list[dict[str, Any]] = []
    for rec in raw_pairs:
        ptxt = format_prompt(tokenizer, rec["prompt"])
        item = da.prepare_pair_tensors(tokenizer, ptxt, rec["chosen"], rec["rejected"], cfg)
        if item is not None:
            item["id"] = rec["id"]
            samples.append(item)

    assert samples, "有効な学習サンプルが 0 件です。"
    avg_edit = sum(s["edit_fraction_chosen"] for s in samples) / len(samples)
    print(f"[data] 準備完了: {len(samples)} ペア (平均差分フォーカス率: {avg_edit*100:.1f}%)", flush=True)

    # Step 1: 参照モデル (ベース重み) の対数確率を事前キャッシュ（メモリ増ゼロ・学習速度 2 倍）
    print("[ref] ベースモデルの参照対数確率をキャッシュ中...", flush=True)
    t_ref = time.time()
    model.eval()
    with model.disable_adapter():
        for idx, s in enumerate(samples, 1):
            s["ref_chosen_wlogp"] = forward_weighted_logp(
                model, s["chosen_input_ids"], s["response_start"], s["w_chosen"], use_grad=False
            ).cpu()
            s["ref_rejected_wlogp"] = forward_weighted_logp(
                model, s["rejected_input_ids"], s["response_start"], s["w_rejected"], use_grad=False
            ).cpu()
            if idx % 10 == 0 or idx == len(samples):
                print(f"  [ref] {idx}/{len(samples)} ({time.time()-t_ref:.1f}s)", flush=True)
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: オプティマイザ構築 (ds_apom -> LoRA-Muon / standard_dpo -> AdamW)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if args.method == "ds_apom":
        optimizer = lm.LoRAMuon(trainable_params, lr=lr, momentum=0.95, nesterov=True, ns_steps=5, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    total_opt_steps = max(1, math.ceil((len(samples) * args.epochs) / args.grad_accum))

    def get_lr_mult(step_idx: int) -> float:
        warmup = max(1, int(total_opt_steps * 0.1))
        if step_idx < warmup:
            return (step_idx + 1) / warmup
        progress = (step_idx - warmup) / max(1, total_opt_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    # Step 3: 学習ループ
    model.train()
    log_path = args.out_dir / "train_log.jsonl"
    opt_step = 0
    t_train = time.time()
    optimizer.zero_grad()

    with log_path.open("w", encoding="utf-8") as log_f:
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(samples)))
            random.shuffle(order)
            acc_metrics: list[dict[str, float]] = []

            for step_in_ep, s_idx in enumerate(order, 1):
                s = samples[s_idx]
                t_pair = time.time()
                m = backward_decoupled_step(model, s, args.method, cfg, args.grad_accum)
                acc_metrics.append(m)
                print(
                    f"    pair {step_in_ep}/{len(order)} ({s['id']}) "
                    f"loss={m['loss']:.4f} margin={m['margin']:+.4f} ({time.time()-t_pair:.1f}s)",
                    flush=True,
                )

                if step_in_ep % args.grad_accum == 0 or step_in_ep == len(order):
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                    cur_lr = lr * get_lr_mult(opt_step)
                    for g in optimizer.param_groups:
                        g["lr"] = cur_lr
                    optimizer.step()
                    optimizer.zero_grad()
                    opt_step += 1

                    avg_m = {
                        k: round(sum(x[k] for x in acc_metrics) / len(acc_metrics), 5)
                        for k in acc_metrics[0]
                    }
                    entry = {
                        "epoch": epoch,
                        "opt_step": opt_step,
                        "lr": round(cur_lr, 7),
                        "elapsed_sec": round(time.time() - t_train, 1),
                        **avg_m,
                    }
                    log_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    log_f.flush()
                    print(
                        f"  [ep {epoch}/{args.epochs} step {opt_step}/{total_opt_steps}] "
                        f"loss={avg_m['loss']:.4f} chosen_d={avg_m['chosen_delta']:+.4f} "
                        f"rej_d={avg_m['rejected_delta']:+.4f} margin={avg_m['margin']:+.4f} "
                        f"lr={cur_lr:.2e}",
                        flush=True,
                    )
                    acc_metrics.clear()

    print(f"=== 学習完了: {(time.time()-t_train)/60:.2f} 分 ===", flush=True)

    # Step 4: PEFT アダプター保存 & GGUF LoRA 変換
    peft_dir = args.out_dir / "peft_adapter"
    model.save_pretrained(str(peft_dir))
    tokenizer.save_pretrained(str(peft_dir))
    print("[save] PEFT アダプター保存完了:", peft_dir, flush=True)

    gguf_out = args.out_dir / f"qwen4-35b-ja-polish-{args.method}-lora.gguf"
    conv_script = Path("/content/llama.cpp/convert_lora_to_gguf.py")
    if conv_script.exists():
        res = subprocess.run(
            [
                sys.executable,
                str(conv_script),
                "--base",
                "Qwen/Qwen4-35B-A3B",
                "--outfile",
                str(gguf_out),
                "--outtype",
                "f16",
                str(peft_dir),
            ],
            check=False,
        )
        if res.returncode == 0 and gguf_out.exists():
            print(f"[gguf] 変換成功: {gguf_out} ({gguf_out.stat().st_size/1e6:.1f} MB)", flush=True)
        else:
            print(f"[gguf] 変換失敗 (returncode={res.returncode})。PEFT アダプターは保存済みです。", flush=True)

    summary = {
        "method": args.method,
        "samples": len(samples),
        "epochs": args.epochs,
        "opt_steps": opt_step,
        "lr": lr,
        "beta": beta,
        "lora_r": args.lora_r,
        "avg_edit_fraction": round(avg_edit, 4),
        "train_minutes": round((time.time() - t_train) / 60, 2),
        "gguf_lora": str(gguf_out) if gguf_out.exists() else None,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
