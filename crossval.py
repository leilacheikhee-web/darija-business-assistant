"""crossval.py: an honest estimate for the 72-question eval, plus latency per question.

evaluate.py --sweep picks the threshold on the same 72 questions it reports, so its numbers
are optimistic. Here the threshold is chosen by grouped cross-validation instead: the 15
in-scope topics are split into 5 folds of 3 topics (all 4 languages of a topic stay together)
and the 12 out-of-scope questions are spread over the same 5 folds. For each fold the threshold
is picked on the other 4 folds only, then applied to the held-out fold. The pooled held-out
results are the estimate to report. A 95% bootstrap interval shows how much 60 + 12 questions
can tell you.

    python crossval.py                                  # TF-IDF only, CPU
    python crossval.py --model intfloat/multilingual-e5-small --alpha 0.8
"""
import argparse
import json
import statistics
import time

import numpy as np

from evaluate import get_assistant

THRESHOLDS = [round(0.20 + 0.05 * i, 2) for i in range(15)]


def objective(rows, t):
    """Right answers count +1, wrong answers -2, a correct hand-off of an out-of-scope
    question +1. A wrong price or policy costs a guest house more than a hand-off does."""
    s = 0
    for r in rows:
        answered = r["score"] >= t
        if r["gold"]:
            s += (1 if r["top"] == r["gold"] else -2) if answered else 0
        else:
            s += 0 if answered else 1
    return s


def outcomes(rows, t):
    out = []
    for r in rows:
        answered = r["score"] >= t
        if r["gold"]:
            out.append(("right" if r["top"] == r["gold"] else "wrong") if answered else "handoff_in")
        else:
            out.append("answered_oos" if answered else "handoff_oos")
    return out


def summarize(golds, outs):
    ins = [o for g, o in zip(golds, outs) if g]
    oos = [o for g, o in zip(golds, outs) if not g]
    return {
        "right": ins.count("right") / len(ins),
        "wrong": ins.count("wrong") / len(ins),
        "handoff_in": ins.count("handoff_in") / len(ins),
        "handoff_oos": oos.count("handoff_oos") / len(oos),
    }


def bootstrap(golds, outs, boot=2000, seed=2027):
    rng = np.random.default_rng(seed)
    gi = np.array([o for g, o in zip(golds, outs) if g])
    go = np.array([o for g, o in zip(golds, outs) if not g])
    res = {k: [] for k in ("right", "wrong", "handoff_in", "handoff_oos")}
    for _ in range(boot):
        a = gi[rng.integers(0, len(gi), len(gi))]
        b = go[rng.integers(0, len(go), len(go))]
        res["right"].append((a == "right").mean())
        res["wrong"].append((a == "wrong").mean())
        res["handoff_in"].append((a == "handoff_in").mean())
        res["handoff_oos"].append((b == "handoff_oos").mean())
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/dar_demo_dakhla.json")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--model", default=None)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--latency-repeats", type=int, default=5)
    ap.add_argument("--out", default=None, help="optional JSON file for the results")
    args = ap.parse_args()

    a = get_assistant(args.kb, 0.0, args.model, args.alpha)
    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]

    # Score every question once; the threshold only decides answer or hand-off afterwards.
    rows, lat_ms = [], []
    for q in qs:
        times = []
        for _ in range(args.latency_repeats):
            t0 = time.perf_counter()
            a.threshold = 0.0
            a.answer(q["q"])
            times.append((time.perf_counter() - t0) * 1000)
        lat_ms.append(statistics.median(times))
        top, score = a.rank(q["q"])[0]
        rows.append({"q": q["q"], "lang": q["lang"], "gold": q["gold"], "top": top, "score": score})

    topics = sorted({r["gold"] for r in rows if r["gold"]})
    fold_of_topic = {t: i % args.folds for i, t in enumerate(topics)}
    oos_i = 0
    for r in rows:
        if r["gold"]:
            r["fold"] = fold_of_topic[r["gold"]]
        else:
            r["fold"] = oos_i % args.folds
            oos_i += 1

    chosen, outs = [], [None] * len(rows)
    for f in range(args.folds):
        train = [r for r in rows if r["fold"] != f]
        best = max(THRESHOLDS, key=lambda t: (objective(train, t), -t))
        chosen.append(best)
        for i, r in enumerate(rows):
            if r["fold"] == f:
                outs[i] = outcomes([r], best)[0]
    golds = [r["gold"] for r in rows]
    cv = summarize(golds, outs)
    ci = bootstrap(golds, outs)

    # For comparison: the same objective with the threshold picked on all 72 (optimistic).
    t_all = max(THRESHOLDS, key=lambda t: (objective(rows, t), -t))
    optimistic = summarize(golds, outcomes(rows, t_all))

    lat_sorted = sorted(lat_ms)
    p95 = lat_sorted[int(round(0.95 * (len(lat_sorted) - 1)))]
    report = {
        "model": args.model or "lexical", "alpha": args.alpha, "questions": len(rows),
        "thresholds_chosen_per_fold": chosen, "cross_validated": cv, "cross_validated_ci95": ci,
        "threshold_tuned_on_all_72": t_all, "tuned_on_all_72": optimistic,
        "latency_ms_p50": statistics.median(lat_ms), "latency_ms_p95": p95,
    }
    print(f"model {report['model']}  alpha {args.alpha}  folds {args.folds}  thresholds chosen {chosen}")
    for k in ("right", "wrong", "handoff_in", "handoff_oos"):
        lo, hi = ci[k]
        print(f"  {k:12s} cross-validated {100 * cv[k]:5.1f}%  95% CI [{100 * lo:4.1f}, {100 * hi:4.1f}]   "
              f"tuned on all 72 (t={t_all}) {100 * optimistic[k]:5.1f}%")
    print(f"  latency per question on this CPU: p50 {report['latency_ms_p50']:.2f} ms, p95 {p95:.2f} ms")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
