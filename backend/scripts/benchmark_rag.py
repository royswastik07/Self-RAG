"""Reusable Self-RAG evaluation benchmark script.

Runs a set of questions against a running Self-RAG backend (/api/chat),
using a fresh session per question (or shared session when --shared-session is set),
and prints a Markdown summary table suitable for README/interview comparisons.

Example:
    python scripts/benchmark_rag.py --dataset-id 5 --label "ollama-qwen3:4b-think-on"
    python scripts/benchmark_rag.py --dataset-id 5 --label "ollama-qwen3:4b-think-off" --json-out results_off.json
    python scripts/benchmark_rag.py --dataset-id 5 --label "groq-gpt-oss-120b" --json-out results_groq.json

(Switch LLM_BASE_URL / LLM_MODEL / LLM_DISABLE_THINKING in backend/.env between runs —
no separate groq SDK dependency is required because Groq uses the OpenAI-compatible URL.)
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_QUESTIONS = [
    "explain the methodology please",
    "Proposed YOLO-CapsNet Hybrid Model tell me about this picture",
    "can you explain the results ?",
    "what datasets were used in the study?",
    "what are the limitations or real-world considerations noted by the authors?",
]


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def run_benchmark(
    base_url: str,
    dataset_id: int,
    questions: list[str],
    label: str,
    timeout: float,
    shared_session: bool,
) -> dict[str, Any]:
    api_base = base_url.rstrip("/")
    records: list[dict[str, Any]] = []
    session_id: str | None = None

    with httpx.Client(timeout=timeout) as client:
        health = {}
        try:
            health_resp = client.get(f"{api_base}/health/llm")
            if health_resp.is_success:
                health = health_resp.json()
        except Exception:
            pass

        for idx, question in enumerate(questions, start=1):
            t0 = time.perf_counter()
            error = None
            data: dict[str, Any] = {}
            try:
                if not shared_session or session_id is None:
                    sess_resp = client.post(f"{api_base}/datasets/{dataset_id}/sessions")
                    sess_resp.raise_for_status()
                    session_id = sess_resp.json()["id"]

                resp = client.post(
                    f"{api_base}/chat",
                    json={"query": question, "dataset_id": dataset_id, "session_id": session_id},
                )
                resp.raise_for_status()
                data = resp.json()
                session_id = data.get("session_id", session_id)
            except Exception as exc:
                error = str(exc)
            elapsed_s = time.perf_counter() - t0

            reflections = data.get("reflections") or []
            last_ref = reflections[-1] if reflections else {}
            is_supported = bool(last_ref.get("is_supported", False))
            conf = float(last_ref.get("confidence", 0.0) or 0.0)
            iterations = len(reflections)
            did_loop = iterations > 1

            records.append(
                {
                    "index": idx,
                    "question": question,
                    "latency_s": round(elapsed_s, 2),
                    "iterations": iterations,
                    "did_loop": did_loop,
                    "is_supported": is_supported,
                    "confidence": round(conf, 3),
                    "answer_chars": len(data.get("answer") or ""),
                    "error": error,
                }
            )
            print(
                f"[{idx}/{len(questions)}] {elapsed_s:5.1f}s | iter={iterations} | "
                f"supported={is_supported} | conf={conf:.2f} | {'ERR: ' + error if error else question[:55]}"
            )

    ok_records = [r for r in records if not r["error"]]
    latencies = [r["latency_s"] for r in ok_records]
    confs = [r["confidence"] for r in ok_records]
    count = len(ok_records)

    summary = {
        "label": label,
        "dataset_id": dataset_id,
        "llm_health": health,
        "total_questions": len(records),
        "succeeded": count,
        "errors": len(records) - count,
        "grounded_rate_pct": round(100.0 * sum(1 for r in ok_records if r["is_supported"]) / count, 1) if count else 0.0,
        "first_pass_rate_pct": round(100.0 * sum(1 for r in ok_records if not r["did_loop"]) / count, 1) if count else 0.0,
        "mean_confidence_pct": round(100.0 * statistics.mean(confs), 1) if confs else 0.0,
        "avg_latency_s": round(statistics.mean(latencies), 2) if latencies else 0.0,
        "p95_latency_s": round(_percentile(latencies, 95), 2) if latencies else 0.0,
        "records": records,
    }
    return summary


def print_markdown_table(summary: dict[str, Any]) -> None:
    print("\n| Config | Grounded % | First-Pass % | Mean Conf % | Avg Latency (s) | P95 Latency (s) | Errors |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    print(
        f"| {summary['label']} | {summary['grounded_rate_pct']:.1f}% | "
        f"{summary['first_pass_rate_pct']:.1f}% | {summary['mean_confidence_pct']:.1f}% | "
        f"{summary['avg_latency_s']:.2f} | {summary['p95_latency_s']:.2f} | {summary['errors']} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Self-RAG /api/chat latency and grounding metrics.")
    parser.add_argument("--base-url", default="http://localhost:8000/api", help="Self-RAG API base URL")
    parser.add_argument("--dataset-id", type=int, required=True, help="Target dataset ID")
    parser.add_argument("--label", default="local-ollama", help="Row label for summary table")
    parser.add_argument("--questions-file", type=Path, default=None, help="Optional JSON list or newline-delimited questions file")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-question HTTP timeout in seconds")
    parser.add_argument("--shared-session", action="store_true", help="Reuse one chat session across all questions")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save detailed JSON report")
    args = parser.parse_args()

    if args.questions_file:
        raw = args.questions_file.read_text(encoding="utf-8").strip()
        if raw.startswith("["):
            questions = [str(q).strip() for q in json.loads(raw) if str(q).strip()]
        else:
            questions = [line.strip() for line in raw.splitlines() if line.strip()]
    else:
        questions = DEFAULT_QUESTIONS

    summary = run_benchmark(
        base_url=args.base_url,
        dataset_id=args.dataset_id,
        questions=questions,
        label=args.label,
        timeout=args.timeout,
        shared_session=args.shared_session,
    )
    print_markdown_table(summary)

    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nSaved detailed report to {args.json_out}")


if __name__ == "__main__":
    main()
