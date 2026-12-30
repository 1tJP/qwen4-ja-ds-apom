"""Colab VM 上で llama-server を使って Gemma 4 31B による日本語校閲を実行するスクリプト。"""

from __future__ import annotations

import argparse
import json
import subprocess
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
        # 自動フィットで VRAM に収まる最大レイヤーを GPU へ配置し、はみ出た数層のみ CPU RAM へ逃がす
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "99",
            "--fit", "on",
            "-c", str(ctx_size),
            "--parallel", str(parallel),
            "-fa", "on",
            "-t", "8",
        ],
        # フォールバック: 手動レイヤー数指定（T4 15GB 向けに安全マージン込み）
        [
            server_bin,
            "-m", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", "46",
            "-c", str(ctx_size),
            "--parallel", str(parallel),
            "-fa", "on",
            "-t", "8",
        ],
    ]

    last_log = ""
    for idx, cmd in enumerate(candidates, 1):
        print(f"[gemma-server] 起動試行 {idx}: {' '.join(cmd)}", flush=True)
        log_path = Path(f"/content/llama_server_gemma4_{idx}.log")
        log_f = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)
        if wait_for_server(f"http://127.0.0.1:{port}", proc, timeout_sec=240):
            print(f"[gemma-server] 起動成功 (試行 {idx})", flush=True)
            return proc
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()
        last_log = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
        print(f"[gemma-server] 試行 {idx} 失敗:\n{last_log}", flush=True)

    raise RuntimeError(f"Gemma 4 llama-server の起動に失敗しました。\n{last_log}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", default="/content/llama.cpp/build/bin/llama-server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--system-prompt", type=Path, default=Path("/content/proofread_system.txt"))
    parser.add_argument("--input", type=Path, default=Path("/content/qwen4_responses.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("/content/proofread_pairs.jsonl"))
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--ctx-size", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=1600)
    parser.add_argument("--limit", type=int, default=0, help="0 の場合は全件処理")
    args = parser.parse_args()

    system_prompt = args.system_prompt.read_text(encoding="utf-8").strip()
    sources = load_jsonl(args.input)
    done_ids = {r["id"] for r in load_jsonl(args.output)}
    pending = [r for r in sources if r["id"] not in done_ids]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(f"[gemma4] 全体: {len(sources)} / 完了済: {len(done_ids)} / 今回処理: {len(pending)}", flush=True)
    if not pending:
        return

    proc = start_llama_server(args.server_bin, args.model, args.port, args.parallel, args.ctx_size)
    try:
        client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", timeout=600)
        lock = threading.Lock()
        t0 = time.time()
        completed = 0
        total_tokens = 0

        def call_one(item: dict[str, Any]) -> dict[str, Any]:
            user_content = (
                f"【質問】\n{item['prompt']}\n\n"
                f"【元の回答】\n{item['original_response']}\n\n"
                "上記の「元の回答」を日本語として自然に校閲し、修正後の回答本文のみを出力してください。"
            )
            resp = client.chat.completions.create(
                model="unsloth/gemma-4-31B-it-GGUF",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=args.max_tokens,
                temperature=0.2,
                top_p=0.9,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            revised = (resp.choices[0].message.content or "").strip()
            toks = resp.usage.completion_tokens if resp.usage else 0
            return {
                "id": item["id"],
                "category": item.get("category", "uncategorized"),
                "prompt": item["prompt"],
                "original_response": item["original_response"],
                "revised_response": revised,
                "teacher_model": Path(args.model).name,
                "teacher_tokens": toks,
            }

        with args.output.open("a", encoding="utf-8") as out_f:
            with ThreadPoolExecutor(max_workers=args.parallel) as ex:
                futures = {ex.submit(call_one, item): item["id"] for item in pending}
                for fut in as_completed(futures):
                    rec = fut.result()
                    with lock:
                        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out_f.flush()
                        completed += 1
                        total_tokens += rec["teacher_tokens"]
                        if completed % 5 == 0 or completed == len(pending):
                            elapsed = time.time() - t0
                            tps = total_tokens / max(elapsed, 1e-6)
                            print(
                                f"  [gemma4] {completed}/{len(pending)} 件完了 "
                                f"({elapsed:.1f}s / {tps:.1f} tok/s)",
                                flush=True,
                            )

        elapsed = time.time() - t0
        print(
            f"=== [gemma4] 完了: {completed} 件 / {elapsed/60:.2f} 分 / "
            f"平均 {total_tokens/max(elapsed, 1e-6):.1f} tok/s ===",
            flush=True,
        )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
