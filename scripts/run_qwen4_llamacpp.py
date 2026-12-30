"""Colab VM 上で llama-server を使って Qwen4-35B-A3B の回答を並列生成するスクリプト。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wait_for_server(base_url: str, proc: subprocess.Popen[str], timeout_sec: int = 300) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def start_llama_server(server_bin: str, model_path: str, port: int, parallel: int, ctx_size: int) -> subprocess.Popen[str]:
    candidates = [
        # 1) MoE エキスパート層と巨大な n-gram 埋め込みを CPU RAM に逃がし、Attention/Router/共有層を T4 15GB へ配置
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "-ot", r"(\.ffn_.*_exps\.|token_embd|ngram|engram)=CPU",
            "-c", str(ctx_size),
            "--parallel", str(parallel),
            "-fa", "on",
            "-t", "8",
        ],
        # 2) フォールバック: 自動フィット (--fit on)
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "--fit", "on",
            "-c", str(ctx_size),
            "--parallel", str(parallel),
            "-t", "8",
        ],
    ]

    last_log = ""
    for idx, cmd in enumerate(candidates, 1):
        print(f"[server] 起動試行 {idx}: {' '.join(cmd)}", flush=True)
        log_path = Path(f"/content/llama_server_qwen4_{idx}.log")
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        if wait_for_server(f"http://127.0.0.1:{port}", proc, timeout_sec=240):
            print(f"[server] 起動成功 (試行 {idx})", flush=True)
            return proc
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        last_log = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        print(f"[server] 試行 {idx} 失敗:\n{last_log}", flush=True)

    raise RuntimeError(f"llama-server の起動に失敗しました。\n{last_log}")


def generate_dataset(
    client: OpenAI,
    input_path: Path,
    output_path: Path,
    label: str,
    model_name: str,
    max_tokens: int,
    workers: int,
) -> None:
    prompts = load_jsonl(input_path)
    existing = load_jsonl(output_path)
    done_ids = {r["id"] for r in existing}
    pending = [r for r in prompts if r["id"] not in done_ids]

    print(f"[{label}] 全体: {len(prompts)} / 完了済: {len(done_ids)} / 残り: {len(pending)}", flush=True)
    if not pending:
        return

    lock = threading.Lock()
    t0 = time.time()
    completed = 0
    total_tokens = 0

    def call_one(item: dict[str, Any]) -> dict[str, Any]:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=max_tokens,
            temperature=0.7,
            top_p=0.9,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        text = (resp.choices[0].message.content or "").strip()
        toks = resp.usage.completion_tokens if resp.usage else 0
        return {
            "id": item["id"],
            "category": item.get("category", "uncategorized"),
            "prompt": item["prompt"],
            "original_response": text,
            "model_id": model_name,
            "enable_thinking": False,
            "gen_tokens": toks,
        }

    with output_path.open("a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(call_one, item): item["id"] for item in pending}
            for fut in as_completed(futures):
                rec = fut.result()
                with lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed += 1
                    total_tokens += rec["gen_tokens"]
                    if completed % 5 == 0 or completed == len(pending):
                        elapsed = time.time() - t0
                        tps = total_tokens / max(elapsed, 1e-6)
                        print(
                            f"  [{label}] {completed}/{len(pending)} 件完了 "
                            f"({elapsed:.1f}s / {tps:.1f} tok/s)",
                            flush=True,
                        )

    elapsed = time.time() - t0
    print(
        f"=== [{label}] 完了: {completed} 件 / {elapsed/60:.2f} 分 / "
        f"平均 {total_tokens/max(elapsed, 1e-6):.1f} tok/s ===",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", default="/content/llama.cpp/build/bin/llama-server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--pilot-input", type=Path, default=Path("/content/pilot_100_prompts.jsonl"))
    parser.add_argument("--pilot-output", type=Path, default=Path("/content/qwen4_responses.jsonl"))
    parser.add_argument("--eval-input", type=Path, default=Path("/content/eval_20_prompts.jsonl"))
    parser.add_argument("--eval-output", type=Path, default=Path("/content/eval_base.jsonl"))
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=1200)
    args = parser.parse_args()

    proc = start_llama_server(args.server_bin, args.model, args.port, args.parallel, args.ctx_size)
    try:
        client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", timeout=300)
        generate_dataset(
            client,
            args.pilot_input,
            args.pilot_output,
            label="pilot_100",
            model_name="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
            max_tokens=args.max_tokens,
            workers=args.parallel,
        )
        if args.eval_input.exists():
            generate_dataset(
                client,
                args.eval_input,
                args.eval_output,
                label="eval_base_20",
                model_name="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M",
                max_tokens=args.max_tokens,
                workers=args.parallel,
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
