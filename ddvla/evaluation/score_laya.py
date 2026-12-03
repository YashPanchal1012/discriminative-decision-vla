"""
Scores a Laya model on labelled rows: accuracy overall and per label, the most common confusions, and latency.

  python -m ddvla.evaluation.score_laya results/eval/moves.jsonl                                  # zero-shot
  python -m ddvla.evaluation.score_laya results/eval/moves.jsonl --checkpoint checkpoints/laya-moves

Works for direction-mode rows (label_moves.py) and step-mode rows (label_decisions.py). Each row carries its
own question, so the same file scores any checkpoint.
"""
import argparse
import json
import statistics
from collections import Counter, defaultdict

from ..decision.laya import LayaClient
from .summarize import wilson


def main():
    ap = argparse.ArgumentParser(description="Score a Laya model on labelled rows.")
    ap.add_argument("rows", help="Labelled JSONL")
    ap.add_argument("--checkpoint", default=None, help="Fine-tuned checkpoint: a local directory or a Hugging Face repo id (default: zero-shot)")
    ap.add_argument("--limit", type=int, default=None, help="Score only the first N rows")
    ap.add_argument("--skip-tag", default=None, help="Leave out rows with this tag, e.g. perception-limited")
    ap.add_argument("--out", default=None, help="Also write each row's prediction to this JSONL")
    args = ap.parse_args()

    with open(args.rows, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if args.skip_tag:
        rows = [r for r in rows if args.skip_tag not in r.get("tags", [])]
    rows = rows[: args.limit]
    client = LayaClient(checkpoint=args.checkpoint)

    correct, latencies, per_label, confusions, preds = 0, [], defaultdict(lambda: [0, 0]), Counter(), []
    for i, row in enumerate(rows, 1):
        (qid, _), = row["questions"].items()
        expected = row["expected"][qid]
        res = client.choose(row["state"], row["questions"])
        choice = res.get("choice") if res.get("success") else None
        ok = choice == expected
        correct += ok
        per_label[expected][0] += ok
        per_label[expected][1] += 1
        if not ok:
            confusions[(expected, choice)] += 1
        if res.get("success"):
            latencies.append(res["latency_ms"])
        preds.append({"id": row.get("id"), "expected": expected, "choice": choice,
                      "confidence": res.get("confidence"), "latency_ms": res.get("latency_ms")})
        if i % 50 == 0:
            print(f"  {i}/{len(rows)}  accuracy so far {correct / i:.0%}")

    n = len(rows)
    lo, hi = wilson(correct, n)
    print(f"\n## {args.checkpoint or 'zero-shot Laya'} on {args.rows}")
    print(f"Accuracy: {correct}/{n} = {correct / max(1, n):.1%}, 95% CI {lo:.0%} to {hi:.0%}")
    if latencies:
        print(f"Latency: median {statistics.median(latencies):.0f} ms, "
              f"p95 {sorted(latencies)[int(0.95 * (len(latencies) - 1))]:.0f} ms")
    print("\n| label | rows | accuracy |\n|---|---|---|")
    for label, (k, m) in sorted(per_label.items(), key=lambda kv: -kv[1][1]):
        print(f"| {label} | {m} | {k / m:.0%} |")
    if confusions:
        print("\nMost common confusions (label -> chosen):")
        for (exp, got), k in confusions.most_common(8):
            print(f"  {exp} -> {got}: {k}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
