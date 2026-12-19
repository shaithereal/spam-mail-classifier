"""Train the spam model and write the results to model/metrics.json.

    python train.py            downloads the dataset on the first run
"""
import hashlib
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from text import clean

HERE = Path(__file__).parent
DATA = HERE / "data" / "enron_spam_data.zip"
URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"
SHA256 = "e994ad3c09fd7528b397e1f921742da5dd59f19695bc25cdb3617eb3ded17634"
SEED = 42


def load() -> pd.DataFrame:
    if not DATA.exists():
        print("Downloading the dataset (16 MB)...")
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    raw = DATA.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit("The dataset file is not the one this project was tested with. Delete it and retry.")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        df = pd.read_csv(z.open("enron_spam_data.csv"))
    df["text"] = (df["Subject"].fillna("") + " " + df["Message"].fillna("")).map(clean)
    df["spam"] = (df["Spam/Ham"] == "spam").astype(int)
    df = df[df["text"].str.len() > 0]
    # The same email sent twice must not land in both the training and the test set.
    return df.drop_duplicates("text")[["text", "spam"]].reset_index(drop=True)


def scores(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel().tolist()
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "normal_kept": tn, "normal_flagged": fp, "spam_missed": fn, "spam_caught": tp,
    }


def main():
    df = load()
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["spam"], test_size=0.2, stratify=df["spam"], random_state=SEED
    )
    print(f"{len(df)} unique emails: {len(x_train)} to train, {len(x_test)} to test")

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=3, max_features=50_000,
                                  token_pattern=r"(?u)\b[^\W\d_]{2,}\b")),
        ("nb", MultinomialNB()),
    ])
    # Settings are chosen by cross-validation on the training set only.
    search = GridSearchCV(
        pipe,
        {"tfidf__ngram_range": [(1, 1), (1, 2)], "nb__alpha": [0.01, 0.1, 0.5, 1.0]},
        scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=2,
    ).fit(x_train, y_train)

    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    result = {
        "emails": len(df), "train": len(x_train), "test": len(x_test),
        "settings": {k: list(v) if isinstance(v, tuple) else v for k, v in search.best_params_.items()},
        "cross_validation_f1": round(search.best_score_, 4),
        "test_scores": scores(y_test, search.predict(x_test)),
        "baseline_accuracy": round(accuracy_score(y_test, baseline.predict(x_test)), 4),
    }
    (HERE / "model").mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, HERE / "model" / "spam_model.joblib", compress=3)
    (HERE / "model" / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
