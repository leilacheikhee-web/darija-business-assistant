"""A small multilingual question-answering assistant for one business.

It answers guest questions in English, French, Darija in Arabic script and Darija in
Latin letters (Arabizi) from the business's own knowledge base, cites the entry it used,
and hands the conversation to a person when it is not confident.

No language model is called: answers are written by the business, and the assistant only
decides which one applies. That keeps it free to run, fast, and unable to invent facts.
"""
import json
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

LANGS = ("en", "fr", "ar", "dz")

# ---------------------------------------------------------------- normalization

AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
AR_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
                        "ـ": "", "ک": "ك", "ی": "ي", "ڤ": "ف", "گ": "ك", "پ": "ب", "چ": "ش"})
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
REPEAT = re.compile(r"(.)\1{2,}")
ARABIC = re.compile(r"[\u0600-\u06FF]")


def strip_accents(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


def norm(text):
    t = unicodedata.normalize("NFKC", text).lower()
    if ARABIC.search(t):
        t = AR_DIACRITICS.sub("", t).translate(AR_MAP)
    else:
        t = strip_accents(t)
    t = PUNCT.sub(" ", t.replace("'", " ").replace("_", " "))
    t = REPEAT.sub(r"\1\1", t)
    return " ".join(t.split())


# ---------------------------------------------------------------- language detection

STOP = {
    "en": set("the a an is are do does can i you we my our your what when where how much is there of to in for with at by from it".split()),
    "fr": set("le la les un une des est sont je vous nous mon ma mes notre votre quel quelle quand ou comment combien il y a de du au aux pour avec sur est-ce que qu on peut".split()),
    "dz": set("wach fin kifach fo9ach ch7al bch7al chno 3ndkom kayn kayna n9der t9der dyal dyali dyalna m3a lina liya ghadi bghit mn 3la f l w ila 7ta bla had hna".split()),
}
ARABIZI_DIGIT = re.compile(r"[a-z][2-9]|[2-9][a-z]")


def detect_lang(text):
    if ARABIC.search(text):
        return "ar"
    words = norm(text).split()
    score = {k: sum(w in s for w in words) for k, s in STOP.items()}
    score["dz"] += 2 * len(ARABIZI_DIGIT.findall(text.lower()))
    if re.search(r"[éèêàçùâîôû]", text.lower()):
        score["fr"] += 2
    return max(score, key=score.get) if any(score.values()) else "en"


# ---------------------------------------------------------------- Arabizi -> Arabic script

DIGRAPHS = [("ch", "ش"), ("sh", "ش"), ("kh", "خ"), ("gh", "غ"), ("ou", "و"), ("th", "ث"), ("dh", "ذ")]
SINGLE = {"2": "ء", "3": "ع", "5": "خ", "7": "ح", "8": "غ", "9": "ق", "b": "ب", "t": "ت", "j": "ج", "d": "د",
          "r": "ر", "z": "ز", "s": "س", "f": "ف", "q": "ق", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
          "w": "و", "y": "ي", "g": "ك", "p": "ب", "v": "ف", "x": "كس", "c": "ك",
          "a": "ا", "e": "", "i": "ي", "o": "و", "u": "و"}


def translit_word(word):
    out, i = [], 0
    while i < len(word):
        hit = next((ar for lat, ar in DIGRAPHS if word[i:i + 2] == lat), None)
        if hit:
            out.append(hit)
            i += 2
            continue
        ch = word[i]
        if ch in "ae" and 0 < i < len(word) - 1:
            i += 1  # short vowels inside a word are usually not written
            continue
        out.append(SINGLE.get(ch, ch))
        i += 1
    return "".join(out)


def translit(text):
    return " ".join(translit_word(w) for w in norm(text).split())


# ---------------------------------------------------------------- assistant

@dataclass
class Reply:
    text: str
    lang: str
    entry: str | None
    score: float
    handed_off: bool


class Assistant:
    def __init__(self, kb, threshold=0.30, margin=0.0, embedder=None, alpha=0.5):
        """embedder: optional sentence-transformers model. alpha weights embeddings vs lexical."""
        self.kb = kb
        self.embedder = embedder
        self.alpha = alpha
        self.threshold = threshold
        self.margin = margin
        self.entries = kb["entries"]
        docs, owners = [], []
        for e_i, e in enumerate(self.entries):
            for lang in LANGS:
                for q in e["questions"].get(lang, []):
                    docs.append(norm(q))
                    owners.append(e_i)
                docs.append(norm(e["answer"][lang]))
                owners.append(e_i)
        self.owners = np.array(owners)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True).fit(docs)
        self.word = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", sublinear_tf=True).fit(docs)
        self.Dc = self.char.transform(docs)
        self.Dw = self.word.transform(docs)
        self.De = None
        if embedder is not None:
            self.De = embedder.encode(["passage: " + d for d in docs], normalize_embeddings=True, batch_size=64)

    def _scores(self, text):
        q = norm(text)
        s = 0.7 * (self.char.transform([q]) @ self.Dc.T).toarray()[0] + 0.3 * (self.word.transform([q]) @ self.Dw.T).toarray()[0]
        if not ARABIC.search(text):  # Arabizi may match the Arabic-script version better
            t = translit(text)
            s2 = 0.7 * (self.char.transform([t]) @ self.Dc.T).toarray()[0] + 0.3 * (self.word.transform([t]) @ self.Dw.T).toarray()[0]
            s = np.maximum(s, s2)
        if self.De is not None:
            qe = self.embedder.encode(["query: " + q], normalize_embeddings=True)[0]
            s = (1 - self.alpha) * s + self.alpha * (self.De @ qe)
        per_entry = np.zeros(len(self.entries))
        np.maximum.at(per_entry, self.owners, s)
        return per_entry

    def rank(self, text):
        sc = self._scores(text)
        order = np.argsort(-sc)
        return [(self.entries[i]["id"], float(sc[i])) for i in order]

    def answer(self, text, lang=None):
        lang = lang or detect_lang(text)
        ranked = self.rank(text)
        (best, top), (_, second) = ranked[0], ranked[1]
        if top < self.threshold or top - second < self.margin:
            return Reply(self.kb["handoff"][lang], lang, None, top, True)
        entry = next(e for e in self.entries if e["id"] == best)
        return Reply(entry["answer"][lang], lang, best, top, False)


def load_kb(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
