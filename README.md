# Darija business assistant

A customer-service assistant for small Moroccan businesses that answers in the language the
guest writes in: English, French, Darija in Arabic script, or Darija in Latin letters with
numbers (Arabizi, like "wach kayn wifi?"). When it is not sure, it hands the question to a
person instead of guessing.

It runs on a CPU with no LLM and no API key. Every answer comes from the business's own
knowledge base, so it cannot invent a price or a policy.

## How it works

1. **Detect the language.** Arabic script, then stopwords, Arabizi digits (3, 7, 9) and
   French accents. 100% correct on the eval set.
2. **Normalize.** Arabic letter variants and diacritics are unified, accents removed and
   repeated letters collapsed. Arabizi is also transliterated to Arabic script, so
   "chhal" and "شحال" meet.
3. **Score every entry.** Character n-gram TF-IDF (2 to 4) at 0.7 plus word TF-IDF at 0.3,
   cosine similarity against each entry's sample questions and answers in all four
   languages. Optionally blended with a multilingual embedding model.
4. **Answer or hand off.** Above the threshold it replies in the guest's language. Below it,
   it sends a handoff message and flags the question for staff.

## Results

72 held-out questions the knowledge base never saw: 60 paraphrases of the 15 topics in four
languages, and 12 questions it should not answer. Full sweeps are in `results/`.

| Setting | Right | Wrong | In-scope handed off | Out-of-scope handed off |
|---|---|---|---|---|
| TF-IDF only, threshold 0.30 | 61.7% | 30.0% | 8.3% | 8.3% |
| TF-IDF only, threshold 0.45 | 43.3% | 8.3% | 48.3% | 83.3% |
| **+ e5-small, alpha 0.8, threshold 0.75 (default)** | **65.0%** | **16.7%** | **18.3%** | **33.3%** |
| + e5-base, alpha 0.8, threshold 0.75 | 55.0% | 11.7% | 33.3% | 75.0% |

Adding `intfloat/multilingual-e5-small` lifts top-1 accuracy from 65.0% to 75.0% and cuts
wrong answers from 30.0% to 16.7%, while still answering 82% of in-scope questions. The larger e5-base model did not help.

**What this means for a real business:** the threshold is a dial between answering more and
being wrong less. A guest house that never wants a wrong price quoted should run near the
e5-base row and let staff take a third of the questions. The weak spot is out-of-scope
questions: at the default, two thirds of them still get an answer from the nearest topic.
That is the next thing to fix, with a dedicated "not covered" classifier or a few hundred
real guest messages.

## Run it

```bash
pip install -r requirements.txt
python evaluate.py                                   # TF-IDF only
python evaluate.py --model intfloat/multilingual-e5-small --alpha 0.8 --threshold 0.75
python evaluate.py --model intfloat/multilingual-e5-small --alpha 0.8 --sweep
python app.py                                        # chat demo on localhost:7860
```

`app.py` is a Gradio app ready for a Hugging Face Space. Set `MODEL=lexical` to run it with
no model download.

## Experiment tracking and the eval gate

Every evaluation can be logged to MLflow and Weights & Biases, and every push re-runs the
72 questions in GitHub Actions. The build fails if a change makes the assistant worse.

```bash
pip install -r requirements.txt -r requirements-mlops.txt
python evaluate.py --threshold 0.30 --track mlflow,wandb --gate eval/gate_lexical.json
python evaluate.py --model intfloat/multilingual-e5-small --alpha 0.8 --threshold 0.75 \
  --track mlflow,wandb --gate eval/gate_e5_small.json
python evaluate.py --model intfloat/multilingual-e5-small --alpha 0.8 --sweep --track mlflow
mlflow ui                                            # compare runs on localhost:5000
```

- `tracking.py` logs the same parameters (model, alpha, threshold, git commit) and metrics
  (top-1, right, wrong and handed-off rates, overall and per language) to both tools.
  MLflow writes to a local database with no account. Weights & Biases runs offline unless
  `WANDB_API_KEY` is set; `wandb sync wandb/offline-run-*` uploads a run later.
- `gate.py` reads a gate file and exits with an error when a metric falls below its minimum
  or rises above its maximum. The two gates in `eval/` hold the 24 Dec 2026 results:
  TF-IDF only must keep 65% top-1 and at most 30% wrong answers; e5-small must keep 75%
  top-1 and at most 16.7% wrong answers.
- `.github/workflows/eval.yml` runs both settings on every push and pull request and keeps
  the tracking runs as build artifacts. Add a `WANDB_API_KEY` repository secret to send the
  runs to your Weights & Biases project.

## Honest estimate: cross-validated threshold

`evaluate.py --sweep` picks the threshold on the same 72 questions it reports, so those numbers are optimistic. `crossval.py` picks it on 4 of 5 topic folds and scores the fifth, with all four languages of a topic kept in the same fold. Its objective counts a right answer +1, a wrong answer -2 and a correct out-of-scope hand-off +1.

TF-IDF only, CPU (29 Dec 2026):

| Metric | Cross-validated | 95% bootstrap CI | Tuned on all 72 (t = 0.45) |
|---|---|---|---|
| Answered right (in scope) | 33.3% | 21.7 to 45.0 | 43.3% |
| Answered wrong (in scope) | 8.3% | 1.7 to 15.0 | 8.3% |
| In-scope handed off | 58.3% | 46.7 to 71.7 | 48.3% |
| Out-of-scope handed off | 91.7% | 75.0 to 100 | 83.3% |

Latency of one answer on a 2.1 GHz Xeon CPU: 1.9 ms median, 2.4 ms at p95. The e5 rows still need a run with `--model intfloat/multilingual-e5-small --alpha 0.8`.

## Use it for your own business

Copy `kb/dar_demo_dakhla.json`, replace the entries with your own questions and answers in
each language, and write 4 new paraphrases per topic in `eval/questions.jsonl` before you
trust the numbers.

## Limits

- The guest house, its prices and its policies are invented for this demo.
- The eval set is small (72 questions) and written by one person, so treat the numbers as a
  comparison between settings, not as a promise for real traffic.
- Arabizi spelling varies a lot between people. More real messages would help most there.

Built by Leila Cheikhe, founder of JDM Studio, Dakhla.

## Experiment: reranking the top 3 (exploratory, not adopted)

`rerank_cv.py` re-scores the top 3 topics with a logistic regression on six features that ignore function words, and uses its probability instead of the raw similarity to decide between answering and handing off. Reranker and threshold are both fit on 4 folds and applied to the held-out fold, with the same grouped folds as `crossval.py`. CPU only, no downloads: `python rerank_cv.py --out results/rerank_cv_lexical.json`.

| Held out, 72 questions | Threshold only (`crossval.py`) | Reranker |
| --- | --- | --- |
| Right | 33.3% (95% CI 21.7 to 45.0) | 46.7% (33.3 to 58.3) |
| Wrong | 8.3% (1.7 to 15.0) | 6.7% (1.7 to 13.3) |
| In-scope handed off | 58.3% | 46.7% |
| Out-of-scope handed off | 91.7% | 83.3% (58.3 to 100) |
| Top-1, ignoring the threshold | 65.0% | 66.7% |

The gain comes mostly from a better confidence signal, not from better ranking: top-1 barely moves. The intervals overlap, one more out-of-scope question gets answered, and all 72 questions were written by a Claude session rather than native speakers, so this is a lead to test on a clean native-checked set, not a result to ship.
