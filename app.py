"""Gradio demo, ready for a Hugging Face Space.

By default it blends TF-IDF with intfloat/multilingual-e5-small (the best setting in
results/). Set MODEL to "lexical" to run without any model download.
"""
import os

import gradio as gr

from assistant import Assistant, load_kb

KB = load_kb(os.path.join(os.path.dirname(__file__), "kb", "dar_demo_dakhla.json"))
MODEL = os.environ.get("MODEL", "intfloat/multilingual-e5-small")
if MODEL == "lexical":
    MODEL = ""
THRESHOLD = float(os.environ.get("THRESHOLD", "0.75" if MODEL else "0.30"))
ALPHA = float(os.environ.get("ALPHA", "0.8"))

embedder = None
if MODEL:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer(MODEL)
bot = Assistant(KB, threshold=THRESHOLD, embedder=embedder, alpha=ALPHA)

LANG_NAMES = {"en": "English", "fr": "French", "ar": "Darija (Arabic script)", "dz": "Darija (Latin letters)"}


def respond(message, history):
    r = bot.answer(message)
    source = "handed to a person" if r.handed_off else f"answer: {r.entry}"
    return f"{r.text}\n\n_{LANG_NAMES[r.lang]} · {source} · score {r.score:.2f}_"


demo = gr.ChatInterface(
    respond,
    title=f"{KB['business']}: guest assistant (demo)",
    description=("Ask about check-in, prices, breakfast, parking, kitesurf lessons and more, in English, French, "
                 "or Darija in Arabic script or Latin letters. The business is fictional. The assistant only answers "
                 "from the business's own information, and hands you to a person when it is not sure."),
    examples=["fo9ach n9der ndkhol l bit?", "بشحال الليلة؟", "Est-ce que le petit-déjeuner est inclus ?",
              "Can you pick me up from the airport?", "Do you sell surfboards?"],
)

if __name__ == "__main__":
    demo.launch()
