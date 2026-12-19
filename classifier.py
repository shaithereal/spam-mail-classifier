"""Load the trained model and explain each prediction."""
from functools import lru_cache
from pathlib import Path

import joblib

from text import clean

MODEL = Path(__file__).parent / "model" / "spam_model.joblib"
NAMES = {"linktoken": "a link", "emailtoken": "an email address", "moneytoken": "a money amount", "numtoken": "a number"}


@lru_cache(maxsize=1)
def model():
    return joblib.load(MODEL)


def classify(message: str, top: int = 5) -> dict:
    pipe = model()
    row = pipe["tfidf"].transform([clean(message)])
    if row.nnz == 0:
        return {"label": "unknown", "spam_probability": None, "reasons": []}
    nb = pipe["nb"]
    spam = float(nb.predict_proba(row)[0, 1])
    label = "spam" if spam >= 0.5 else "not spam"
    # How far each word pushes the result: its TF-IDF weight times the log-odds the model learned.
    odds = nb.feature_log_prob_[1] - nb.feature_log_prob_[0]
    words = pipe["tfidf"].get_feature_names_out()
    push = sorted(((row[0, i] * odds[i], words[i]) for i in row.indices), reverse=label == "spam")
    same_side = [w for p, w in push if (p > 0) == (label == "spam")]
    reasons = [" ".join(NAMES.get(part, part) for part in w.split()) for w in same_side[:top]]
    return {"label": label, "spam_probability": round(spam, 4), "reasons": reasons}
