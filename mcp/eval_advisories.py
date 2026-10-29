"""Measures how well search_advisories finds the right advisory, for the report.

    python eval_advisories.py            # every method that can run here
    python eval_advisories.py keyword    # just one

Reads data/advisory_eval.csv (query, expected_scam_type). Besides scam types, two special labels:
"none" (an unrelated question, nothing should match) and "genuine" (a real, harmless message that
should NOT get a strong match even if it is about banks or parcels). Prints, per method:
  hit@1  share of queries whose top result has the expected scam type
  hit@3  share whose expected type is anywhere in the top 3
  MRR    mean of 1/rank of the first right result (1.0 = always first)
  scam strong   share of scam queries whose search came back match="strong" (higher is better)
  false strong  share of genuine messages that still got match="strong" (lower is better)
  and the top scores of right answers vs. unrelated queries, to set the strong/weak thresholds.
Keep these queries out of advisories.csv's examples, or the numbers will be too good.
"""
import csv
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scamlens_tools.advisories import search_advisories  # noqa: E402

EVAL = Path(__file__).resolve().parent / "data" / "advisory_eval.csv"


def run(method: str) -> dict | None:
    os.environ["SCAMLENS_ADVISORY_SEARCH"] = method
    rows = list(csv.DictReader(open(EVAL, encoding="utf-8")))
    hit1 = hit3 = rr = 0.0
    right, unrelated, misses = [], [], []
    genuine = false_strong = scam_strong = 0
    scored = [r for r in rows if r["expected_scam_type"] not in ("none", "genuine")]
    for r in rows:
        res = search_advisories(r["query"], k=5)
        if res.get("method") != method:
            return None  # this method can't run here (e.g. no embedding model)
        types = [h["scam_type"] for h in res["results"]]
        top = res["results"][0]["score"]
        if r["expected_scam_type"] == "none":
            unrelated.append(top)
            continue
        if r["expected_scam_type"] == "genuine":
            genuine += 1
            if res["match"] == "strong":
                false_strong += 1
                misses.append(f'  genuine "{r["query"]}" -> strong match to {types[0]}')
            continue
        scam_strong += res["match"] == "strong"
        if r["expected_scam_type"] in types:
            rank = types.index(r["expected_scam_type"]) + 1
            hit1 += rank == 1
            hit3 += rank <= 3
            rr += 1 / rank
            if rank == 1:
                right.append(top)
        if not types or types[0] != r["expected_scam_type"]:
            misses.append(f'  "{r["query"]}" -> {types[0]} (expected {r["expected_scam_type"]})')
    n = len(scored)
    return {"hit@1": hit1 / n, "hit@3": hit3 / n, "MRR": rr / n,
            "scam_strong": scam_strong / n,
            "false_strong": false_strong / genuine if genuine else 0.0,
            "right_scores": right, "unrelated_scores": unrelated, "misses": misses}


def main():
    methods = sys.argv[1:] or ["keyword", "embedding", "hybrid"]
    print(f"{'method':<10} {'hit@1':>6} {'hit@3':>6} {'MRR':>6} {'scam strong':>12} {'false strong':>13}"
          "   top score: right answers (min/median) | unrelated (max)")
    details = []
    for m in methods:
        r = run(m)
        if r is None:
            print(f"{m:<10}   (skipped: needs sentence-transformers and its model)")
            continue
        rs, us = r["right_scores"], r["unrelated_scores"]
        print(f"{m:<10} {r['hit@1']:>6.0%} {r['hit@3']:>6.0%} {r['MRR']:>6.2f} {r['scam_strong']:>12.0%} {r['false_strong']:>13.0%}   "
              f"{min(rs, default=0):.2f}/{statistics.median(rs) if rs else 0:.2f} | {max(us, default=0):.2f}")
        if r["misses"]:
            details.append(f"{m} misses:\n" + "\n".join(r["misses"]))
    print("\n" + "\n\n".join(details))
    print("\nSet THRESHOLDS in scamlens_tools/advisories.py so 'weak' sits above the unrelated max "
          "and 'strong' near the right-answer median.")


if __name__ == "__main__":
    main()
