#!/usr/bin/env python3
"""Dev eval: run the interviewer's grader over dev_questions.json and report answerable accuracy,
wrong answers vs wrong refusals, fabrication on unanswerable questions, latency and prompt-cache hits."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
DATA_FILE = str(SRC.parent / "data" / "enwiki" / "enwiki-1gb.xml")
IDK = "I don't know"


def percentile(values: list[float], pct: float) -> float:
    values = sorted(values)
    return values[round(pct / 100 * (len(values) - 1))]


def is_refusal(text: str | None) -> bool:
    return (text or "").strip().lower() == IDK.lower()


def rate(num: int, den: int) -> str:
    return f"{num}/{den} ({100 * num / den:.0f}%)" if den else "n/a"


def llm_call_stats(log_path: Path, offset: int) -> dict:
    """Parse the qa.log lines appended since `offset` (one JSON object per LLM call)."""
    entries = []
    if log_path.exists():
        with log_path.open() as f:
            f.seek(offset)
            entries = [json.loads(line[line.index("{"):]) for line in f if "{" in line]
    calls = [e for e in entries if "prompt_tokens" in e]
    prompt = sum(c["prompt_tokens"] for c in calls)
    cached = sum(c.get("cached_tokens", 0) for c in calls)
    return {
        "llm_calls": len(calls),
        "haystack_calls": sum(c.get("stage") == "haystack" for c in calls),
        "tool_calls": sum(len(e["tools"]) for e in entries if "tools" in e),
        "llm_errors": sum("error" in e for e in entries),
        "ungrounded": sum("ungrounded" in e for e in entries) + sum(e.get("grounded") is False and e.get("found") is True for e in entries),
        "prompt_tokens": prompt,
        "cached_share": cached / prompt if prompt else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="override MODEL for this run (sets QA_MODEL before import)")
    parser.add_argument("--mode", help="agent (tools over the whole dump, default) or needles (planted-article prompt)")
    parser.add_argument("--type", help="only run questions of this type: single, multi, idk, real-page")
    args = parser.parse_args()
    if args.model:
        os.environ["QA_MODEL"] = args.model
    if args.mode:
        os.environ["QA_MODE"] = args.mode

    import candidate_solution
    import corpus
    from evaluator import Evaluator

    questions = json.loads((SRC / "dev_questions.json").read_text())
    if args.type:
        questions = [q for q in questions if q["type"] == args.type]
    if not questions:
        sys.exit(f"no questions of type {args.type!r}")
    type_of = {q["question"]: q["type"] for q in questions}

    log_path = corpus.CACHE_DIR / "qa.log"
    offset = log_path.stat().st_size if log_path.exists() else 0
    summary = Evaluator(questions, verbose=False).run_evaluation(
        candidate_solution.answer, DATA_FILE, max_workers=candidate_solution.EVAL_WORKERS
    )
    results = summary["detailed_results"]
    stats = llm_call_stats(log_path, offset)

    for r in sorted(results, key=lambda r: (type_of[r["question"]], r["difficulty"])):
        mark = "ok " if r["is_correct"] else "BAD"
        print(f"{mark} {type_of[r['question']]:9} {r['difficulty']:6} {r['time']:5.2f}s  {r['question'][:75]}")
        if not r["is_correct"]:
            print(f"      expected {r['expected']!r}  got {r['actual']!r}  ({r['grading_reason']})")

    def breakdown(key) -> str:
        groups: dict[str, list[dict]] = {}
        for r in results:
            groups.setdefault(key(r), []).append(r)
        return "  ".join(f"{k} {sum(r['is_correct'] for r in g)}/{len(g)}" for k, g in sorted(groups.items()))

    answerable = [r for r in results if r["expected"] != IDK]
    unanswerable = [r for r in results if r["expected"] == IDK]
    wrong_answer = [r for r in answerable if not r["is_correct"] and not is_refusal(r["actual"])]
    wrong_refusal = [r for r in answerable if not r["is_correct"] and is_refusal(r["actual"])]
    fabricated = [r for r in unanswerable if not r["is_correct"]]
    times = [r["time"] for r in results]

    print(f"\nmodel {candidate_solution.MODEL}   overall {rate(summary['correct_answers'], summary['total_questions'])}")
    print(f"by type        {breakdown(lambda r: type_of[r['question']])}")
    print(f"by difficulty  {breakdown(lambda r: r['difficulty'])}")
    print(f"answerable     {rate(len(answerable) - len(wrong_answer) - len(wrong_refusal), len(answerable))}"
          f"   wrong-answer {len(wrong_answer)}   wrong-refusal {len(wrong_refusal)}")
    print(f"unanswerable   correct-refusal {rate(len(unanswerable) - len(fabricated), len(unanswerable))}"
          f"   fabricated {len(fabricated)}")
    print(f"latency        p50 {percentile(times, 50):.2f}s   p95 {percentile(times, 95):.2f}s   max {max(times):.2f}s"
          f"   wall {summary['execution_time']:.1f}s incl. grading")
    n = len(results)
    print(f"llm calls      {stats['llm_calls']} ({stats['llm_calls'] / n:.1f}/question, {stats['haystack_calls']} haystack)"
          f"   tool calls {stats['tool_calls']} ({stats['tool_calls'] / n:.1f}/question)   errors {stats['llm_errors']}"
          f"   ungrounded {stats['ungrounded']}   cached tokens {100 * stats['cached_share']:.0f}%")

    out = corpus.CACHE_DIR / f"dev_results_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.write_text(json.dumps({"model": candidate_solution.MODEL, **stats, **summary}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
