"""Offline evaluation: ingest the sample corpus, run every golden question, and score the answers.

Metrics:
  keyword_recall - share of expected keywords that appear in the answer (a cheap factuality proxy)
  judge_score    - the evaluate agent's faithfulness score (LLM-as-judge)

Run from the project root:  python -m eval.run_eval
Exits with status 1 if average keyword recall is below --min-recall.
"""

import argparse
import json
import sys
import uuid
from pathlib import Path

from app.config import get_settings
from app.runtime import create_runtime

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-recall", type=float, default=0.6)
    args = parser.parse_args()

    runtime = create_runtime(get_settings())

    for path in sorted((ROOT / "corpus").glob("*.txt")):
        chunks = runtime.ingest(path.name, path.read_text(encoding="utf-8"))
        print(f"ingested {path.name}: {chunks} chunks")

    cases = json.loads((ROOT / "golden.json").read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        out = runtime.graph.invoke(
            {"query": case["question"], "require_review": False, "use_web": False},
            config,
        )
        answer = out.get("answer", "")
        keywords = case["expected_keywords"]
        hits = [k for k in keywords if k.lower() in answer.lower()]
        rows.append(
            {
                "question": case["question"],
                "answer": answer,
                "keyword_recall": len(hits) / len(keywords) if keywords else 0.0,
                "judge_score": out.get("eval_score", 0.0),
                "iterations": out.get("iterations", 0),
                "status": out.get("status"),
            }
        )

    avg_recall = sum(r["keyword_recall"] for r in rows) / len(rows)
    avg_judge = sum(r["judge_score"] for r in rows) / len(rows)

    for r in rows:
        print(
            f"recall={r['keyword_recall']:.2f} judge={r['judge_score']:.2f} "
            f"drafts={r['iterations']} | {r['question']}"
        )
    print(f"\naverage keyword recall: {avg_recall:.2f}")
    print(f"average judge score:    {avg_judge:.2f}")

    results_path = ROOT / "results.json"
    results_path.write_text(
        json.dumps({"avg_keyword_recall": avg_recall, "avg_judge_score": avg_judge, "cases": rows}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {results_path}")

    return 0 if avg_recall >= args.min_recall else 1


if __name__ == "__main__":
    sys.exit(main())
