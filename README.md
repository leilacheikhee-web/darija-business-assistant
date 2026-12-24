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
