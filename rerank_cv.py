"""rerank_cv.py: a second-stage reranker over the top 3 topics, measured with the same grouped
cross-validation as crossval.py.

FAILURE_REPORT.md found that in 17 of the 21 top-1 errors the right topic is ranked 2nd or 3rd,
and that function words ("wach", "kayn", "f") drive many wrong matches. This script re-scores the
top 3 candidates with a small logistic regression on features that ignore function words, and
uses the reranker's probability, not the raw similarity, to decide between answering and handing
off. The reranker and the threshold are both fit on 4 folds and applied to the held-out fold, so
the reported numbers never see their own test questions.

CPU only, no downloads:  python rerank_cv.py --out results/rerank_cv_lexical.json

The 72 questions were written by a Claude session, not by native speakers, so these numbers
describe this question set only.
"""
import argparse
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from assistant import LANGS, STOP, Assistant, load_kb, norm, translit
from crossval import bootstrap, summarize

TOP_K = 3
AR_STOP = set("واش فين كيفاش فوقاش شحال بشحال شنو عندكم كاين كاينة نقدر تقدر ديال ديالي ديالنا مع لينا ليا غادي بغيت من على ف ل و الى إلا حتى بلا هاد هنا واش".split())
FUNCTION_WORDS = set().union(*STOP.values()) | {norm(w) for w in AR_STOP}
PROB_THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 19)]


def content(text):
    return " ".join(w for w in norm(text).split() if w not in FUNCTION_WORDS)


class Features:
    def __init__(self, kb):
        self.entries = kb["entries"]
        self.docs = []
        for e in self.entries:
            texts = [q for lang in LANGS for q in e["questions"].get(lang, [])]
            texts += [e["answer"][lang] for lang in LANGS]
            self.docs.append([content(t) for t in texts])
        flat = [d for ds in self.docs for d in ds]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(flat)
        self.mats = [self.vec.transform(ds) for ds in self.docs]
        self.words = [set(" ".join(ds).split()) for ds in self.docs]
        self.index = {e["id"]: i for i, e in enumerate(self.entries)}

    def of(self, question, ranked):
        q = content(question)
        q_alt = content(translit(question)) if not any("\u0600" <= c <= "\u06ff" for c in question) else q
        qv, qa = self.vec.transform([q]), self.vec.transform([q_alt])
        qw = set(q.split()) | set(q_alt.split())
        top_score = ranked[0][1]
        rows = []
        for rank, (eid, score) in enumerate(ranked[:TOP_K]):
            i = self.index[eid]
            cont = max((qv @ self.mats[i].T).max(), (qa @ self.mats[i].T).max())
            overlap = len(qw & self.words[i]) / max(1, len(qw))
            rows.append([score, top_score - score, float(rank == 0), float(rank == 1), cont, overlap])
        return np.array(rows)


def objective(rows, t):
    s = 0
    for r in rows:
        answered = r["conf"] >= t
        if r["gold"]:
            s += (1 if r["pick"] == r["gold"] else -2) if answered else 0
        else:
            s += 0 if answered else 1
    return s


def outcome(r, t):
    answered = r["conf"] >= t
    if r["gold"]:
        return ("right" if r["pick"] == r["gold"] else "wrong") if answered else "handoff_in"
    return "answered_oos" if answered else "handoff_oos"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/dar_demo_dakhla.json")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    kb = load_kb(args.kb)
    a = Assistant(kb, threshold=0.0)
    feats = Features(kb)
    qs = [json.loads(l) for l in open(args.questions, encoding="utf-8")]

    rows = []
    for q in qs:
        ranked = a.rank(q["q"])
        rows.append({"q": q["q"], "gold": q["gold"], "cands": [e for e, _ in ranked[:TOP_K]],
                     "X": feats.of(q["q"], ranked), "base_top": ranked[0][0]})

    # Same grouped folds as crossval.py: topics stay together, out-of-scope spread round-robin.
    topics = sorted({r["gold"] for r in rows if r["gold"]})
    fold_of_topic = {t: i % args.folds for i, t in enumerate(topics)}
    oos_i = 0
    for r in rows:
        if r["gold"]:
            r["fold"] = fold_of_topic[r["gold"]]
        else:
            r["fold"] = oos_i % args.folds
            oos_i += 1

    outs, chosen = [None] * len(rows), []
    for f in range(args.folds):
        train = [r for r in rows if r["fold"] != f]
        X = np.vstack([r["X"] for r in train])
        y = np.concatenate([[float(c == r["gold"]) for c in r["cands"]] for r in train])
        clf = LogisticRegression(max_iter=1000).fit(X, y)
        for r in rows:  # score train and test with this fold's model
            p = clf.predict_proba(r["X"])[:, 1]
            r["_p"] = p
        for r in train:
            r["pick"], r["conf"] = r["cands"][int(np.argmax(r["_p"]))], float(np.max(r["_p"]))
        # The threshold is picked on the 4 training folds, scored by a model fit on those folds.
        t = max(PROB_THRESHOLDS, key=lambda t: (objective(train, t), -t))
        chosen.append(t)
        for i, r in enumerate(rows):
            if r["fold"] == f:
                r["pick"], r["conf"] = r["cands"][int(np.argmax(r["_p"]))], float(np.max(r["_p"]))
                r["held_out_pick"] = r["pick"]
                outs[i] = outcome(r, t)

    golds = [r["gold"] for r in rows]
    cv, ci = summarize(golds, outs), bootstrap(golds, outs)
    # Top-1 accuracy after reranking, held-out, ignoring the threshold.
    top1 = np.mean([r["held_out_pick"] == r["gold"] for r in rows if r["gold"]])
    base_top1 = np.mean([r["base_top"] == r["gold"] for r in rows if r["gold"]])
    in_top3 = np.mean([r["gold"] in r["cands"] for r in rows if r["gold"]])
    report = {"reranker": "logistic regression on 6 features over the top 3", "folds": args.folds,
              "prob_thresholds_chosen_per_fold": chosen, "cross_validated": cv,
              "cross_validated_ci95": ci, "top1_before": float(base_top1),
              "top1_after_rerank_held_out": float(top1), "gold_in_top3": float(in_top3)}
    print(f"top-1 before {100 * base_top1:.1f}%  after rerank (held out) {100 * top1:.1f}%  "
          f"gold in top 3 {100 * in_top3:.1f}%  thresholds {chosen}")
    for k in ("right", "wrong", "handoff_in", "handoff_oos"):
        lo, hi = ci[k]
        print(f"  {k:12s} cross-validated {100 * cv[k]:5.1f}%  95% CI [{100 * lo:4.1f}, {100 * hi:4.1f}]")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
