# Results (Colab CPU runtime, Dec 24 2026)

72 held-out questions: 60 in scope (15 topics x 4 languages) and 12 out of scope.
Language detection was 100% correct in every run.

"Right" and "wrong" count in-scope questions that got an answer. "Handed off" means the
assistant passed the question to a person instead of answering.

| Setting | Top-1 | Right | Wrong | In-scope handed off | Out-of-scope handed off |
|---|---|---|---|---|---|
| TF-IDF only, threshold 0.30 | 65.0% | 61.7% | 30.0% | 8.3% | 8.3% |
| TF-IDF only, threshold 0.45 | 65.0% | 43.3% | 8.3% | 48.3% | 83.3% |
| e5-small, alpha 0.5, threshold 0.60 | 70.0% | 63.3% | 15.0% | 21.7% | 16.7% |
| e5-base, alpha 0.8, threshold 0.75 | 73.3% | 55.0% | 11.7% | 33.3% | 75.0% |
| **e5-small, alpha 0.8, threshold 0.75 (default)** | **75.0%** | **65.0%** | **16.7%** | **18.3%** | **33.3%** |
| e5-small, alpha 0.8, threshold 0.80 | 75.0% | 25.0% | 5.0% | 70.0% | 75.0% |

Per language, TF-IDF only at 0.30:

| Language | Top-1 | Right | Wrong |
|---|---|---|---|
| English | 66.7% | 66.7% | 33.3% |
| French | 60.0% | 60.0% | 26.7% |
| Darija, Arabic script | 73.3% | 66.7% | 26.7% |
| Darija, Arabizi | 60.0% | 53.3% | 33.3% |

Full threshold sweeps for every setting are in run_colab.txt.
