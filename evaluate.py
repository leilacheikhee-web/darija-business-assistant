"""Score the assistant on held-out questions that are not in the knowledge base.

Every question in eval/questions.jsonl is phrased differently from the sample questions in
the knowledge base. Questions with gold = null are out of scope: the right behaviour is to
hand off to a person.
"""
import argparse
import collections
import json

from assistant import Assistant, detect_lang, load_kb


_CACHE = {}


def get_assistant(kb_path, threshold, model, alpha):
    key = (kb_path, model, alpha)
    if key not in _CACHE:
        emb = None
        if model:
            from sentence_transformers import SentenceTransformer
            emb = SentenceTransformer(model)
        _CACHE[key] = Assistant(load_kb(kb_path), embedder=emb, alpha=alpha)
    a = _CACHE[key]
    a.threshold = threshold
    return a


def run(kb_path, q_path, threshold, model=None, alpha=0.5):
    a = get_assistant(kb_path, threshold, model, alpha)
    rows = [json.loads(l) for l in open(q_path, encoding="utf-8")]
    per = collections.defaultdict(lambda: collections.Counter())
    lang_ok = 0
    for r in rows:
        rep = a.answer(r["q"])
        lang_ok += detect_lang(r["q"]) == r["lang"]
        top1 = a.rank(r["q"])[0][0]
        c = per[r["lang"]]
        if r["gold"]:
            c["in_scope"] += 1
            c["top1"] += top1 == r["gold"]
            c["answered_right"] += (not rep.handed_off) and rep.entry == r["gold"]
            c["answered_wrong"] += (not rep.handed_off) and rep.entry != r["gold"]
            c["handed_off_in"] += rep.handed_off
        else:
            c["oos"] += 1
            c["handed_off_oos"] += rep.handed_off
    tot = sum(per.values(), collections.Counter())
    return per, tot, lang_ok / len(rows), len(rows)


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "n/a"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="kb/dar_demo_dakhla.json")
    ap.add_argument("--questions", default="eval/questions.jsonl")
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--model", default=None, help="optional sentence-transformers model, e.g. intfloat/multilingual-e5-small")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--track", default="", help="comma-separated tracking backends: mlflow, wandb")
    ap.add_argument("--gate", default=None, help="JSON file with minimum and maximum metrics; exit 1 if any is missed")
    args = ap.parse_args()
    backends = [b.strip() for b in args.track.split(",") if b.strip()]
    if args.sweep:
        print(f"# model={args.model or 'lexical'} alpha={args.alpha}")
        print("threshold,top1,right_answers,wrong_answers,in_scope_handed_off,out_of_scope_handed_off")
        for t in [round(0.2 + 0.05 * i, 2) for i in range(15)]:
            _, tot, _, _ = run(args.kb, args.questions, t, args.model, args.alpha)
            print(f"{t},{pct(tot['top1'], tot['in_scope'])},{pct(tot['answered_right'], tot['in_scope'])},{pct(tot['answered_wrong'], tot['in_scope'])},"
                  f"{pct(tot['handed_off_in'], tot['in_scope'])},{pct(tot['handed_off_oos'], tot['oos'])}")
            if backends:
                from tracking import flatten, log_run
                log_run(backends, {"model": args.model or "lexical", "alpha": args.alpha, "threshold": t},
                        flatten(*run(args.kb, args.questions, t, args.model, args.alpha)),
                        run_name=f"{args.model or 'lexical'}-a{args.alpha}-t{t}")
    else:
        per, tot, lang_acc, n = run(args.kb, args.questions, args.threshold, args.model, args.alpha)
        print(f"model: {args.model or 'lexical only'}  alpha: {args.alpha}  questions: {n}  language detection accuracy: {100 * lang_acc:.1f}%  threshold: {args.threshold}")
        print("lang | top-1 entry | answered right | answered wrong | in-scope handed off | out-of-scope handed off")
        for lang in ("en", "fr", "ar", "dz"):
            c = per[lang]
            print(f"{lang} | {pct(c['top1'], c['in_scope'])} | {pct(c['answered_right'], c['in_scope'])} | "
                  f"{pct(c['answered_wrong'], c['in_scope'])} | {pct(c['handed_off_in'], c['in_scope'])} | "
                  f"{pct(c['handed_off_oos'], c['oos'])}")
        print(f"all | {pct(tot['top1'], tot['in_scope'])} | {pct(tot['answered_right'], tot['in_scope'])} | "
              f"{pct(tot['answered_wrong'], tot['in_scope'])} | {pct(tot['handed_off_in'], tot['in_scope'])} | "
              f"{pct(tot['handed_off_oos'], tot['oos'])}")
        from tracking import flatten
        metrics = flatten(per, tot, lang_acc, n)
        if backends:
            from tracking import log_run
            log_run(backends, {"model": args.model or "lexical", "alpha": args.alpha, "threshold": args.threshold},
                    metrics, run_name=f"{args.model or 'lexical'}-a{args.alpha}-t{args.threshold}")
        if args.gate:
            from gate import check
            raise SystemExit(check(metrics, args.gate))
