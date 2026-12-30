"""変換済み GGUF LoRA アダプターを llama-server に適用してホールドアウト評価 20 問を推論するスクリプト。"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wait_for_server(port: int, proc: subprocess.Popen[str], timeout_sec: int = 240) -> bool:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-bin", default="/content/llama.cpp/build/bin/llama-server")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--lora-gguf", required=True)
    parser.add_argument("--eval-input", type=Path, default=Path("/content/eval_20_prompts.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", default="ds_apom")
    parser.add_argument("--port", type=int, default=18083)
    parser.add_argument("--parallel", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=1200)
    args = parser.parse_args()

    log_path = Path(f"/content/llama_server_eval_{args.label}.log")
    log_f = log_path.open("w", encoding="utf-8")
    cmd = [
        args.server_bin,
        "-m", args.base_model,
        "--lora", args.lora_gguf,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-ngl", "99",
        "-ot", r"(\.ffn_.*_exps\.|token_embd|ngram|engram)=CPU",
        "-c", "8192",
        "--parallel", str(args.parallel),
        "-fa", "on",
        "-t", "8",
    ]
    print(f"[eval-{args.label}] 起動: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True)

    try:
        if not wait_for_server(args.port, proc):
            log_f.close()
            raise RuntimeError(f"eval server 起動失敗:\n{log_path.read_text(encoding='utf-8', errors='replace')[-1500:]}")
        print(f"[eval-{args.label}] 起動成功!", flush=True)

        client = OpenAI(base_url=f"http://127.0.0.1:{args.port}/v1", api_key="EMPTY", timeout=300)
        items = load_jsonl(args.eval_input)
        t0 = time.time()
        results: list[dict[str, Any]] = []

        def call_one(item: dict[str, Any]) -> dict[str, Any]:
            resp = client.chat.completions.create(
                model=args.label,
                messages=[{"role": "user", "content": item["prompt"]}],
                max_tokens=args.max_tokens,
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
                "tuned_response": text,
                "method": args.label,
                "gen_tokens": toks,
            }

        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futs = [ex.submit(call_one, it) for it in items]
            for idx, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                results.append(rec)
                if idx % 5 == 0 or idx == len(items):
                    print(f"  [eval-{args.label}] {idx}/{len(items)} 完了 ({time.time()-t0:.1f}s)", flush=True)

        results.sort(key=lambda r: r["id"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"=== [eval-{args.label}] 完了: {len(results)} 件 / {(time.time()-t0)/60:.2f} 分 ===", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log_f.close()


if __name__ == "__main__":
    main()
