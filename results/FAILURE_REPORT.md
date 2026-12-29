# Darija business assistant: failure analysis (TF-IDF only, 29 Dec 2026)

Executed on CPU on the 72 questions in eval/questions.jsonl at commit 6dd604a (PR #2).
Scope: offline evaluation only. No demo, real-user or production testing has been done.
The 72 questions were written by a Claude session, not by native speakers, so every number
here is about this question set, not about real guests.

## Headline
- Top-1 retrieval is wrong for 21 of 60 in-scope questions (35%): 5 English, 6 French, 4 Darija in Arabic script, 6 Arabizi (15 questions each).
- In 17 of those 21 the right topic is ranked 2nd or 3rd, so most errors are near misses in ranking, not missing knowledge.
- Out-of-scope questions cannot be caught by a score threshold: their median top score (0.435) is above the median of wrong answers (0.387) and close to right answers (0.466). 11 of 12 score above 0.30.

## Failure types

| Type | Count | Examples (gold -> answered) | Likely cause |
| --- | --- | --- | --- |
| Function words dominate the match | 7 | kitesurf -> laundry (3 of 4 languages), wifi -> laundry (ar, dz), family -> wifi (ar, dz) | Words like "wach", "kayn", "f", "bghit", "t9dro" are shared by many sample questions; character n-grams pick them up |
| Neighbouring topic | 8 | checkin <-> checkout, price -> checkout (2), late_arrival -> checkin (2), checkin -> price, wifi -> parking | Topics share vocabulary (hour, night, room); the knowledge base has few distinguishing paraphrases |
| Paraphrase gap | 6 | "What do you charge per night" -> cancellation; "régler par Visa" -> cancellation; "lavez les vêtements" -> family; also airport -> wifi, pets -> kitesurf, late_arrival -> breakfast | The paraphrase uses words absent from the topic's samples |
| Out of scope answered | 11 of 12 at threshold 0.30 | surfboards -> kitesurf or payment; gym -> parking; dentist -> location or airport | A nearest-topic score has no notion of "not covered" |

## What was tried
- Removing Darija, French, English and Arabic function words from the word-level TF-IDF (weight 0.3) raised top-1 from 65.0% to 70.0% (3 more questions of 60). This is inside the 95% interval and was measured on the same 72 questions, so it is exploratory and has not been adopted.

## Recommended next steps, in order
1. A clean test set: at least 10 new questions per language written or checked by a native speaker, never used for tuning.
2. An out-of-scope detector separate from the similarity score (for example a small classifier on the score profile, or a "not covered" entry with its own samples).
3. A second-stage reranker over the top 3, since 17 of 21 errors have the right topic there.
4. More distinguishing paraphrases for check-in, check-out, late arrival and price.
5. Re-run crossval.py with e5-small (needs Hugging Face access) and report both settings.

## Latency and cost
- TF-IDF only: 1.9 ms median, 2.4 ms p95 per answer on a 2.1 GHz Xeon CPU (crossval.py).
- No LLM or API is called, so there is no per-request API cost. Compute cost per request on a CPU at this latency is negligible next to WhatsApp message fees; the e5 setting adds an embedding call that has not been timed yet.
