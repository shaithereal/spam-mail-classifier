# Spam Mail Classifier

Paste an email and see whether it looks like spam, with the words that led to the result.
Built with Python, scikit-learn and Flask.

## Results

Trained on 23,199 emails and tested on 5,800 the model had not seen.

| Measure | Score |
|---|---|
| Accuracy | 98.6% |
| Precision | 99.3% (21 of 2,909 normal emails wrongly flagged) |
| Recall | 98.0% (59 of 2,891 spam emails missed) |
| Always guessing one answer | 50.2% accuracy |

The full numbers are in `model/metrics.json`, which `train.py` writes.

## Run it

On Windows, double-click `run.bat`. The first run installs the packages, downloads the dataset (16 MB)
and trains the model, which takes a few minutes. After that it starts in seconds.

On Mac or Linux:

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py
.venv/bin/python app.py
```

Open http://127.0.0.1:5000. Tests, once the model is trained: `python -m pytest` inside the virtual environment.

## How it works

1. `text.py` cleans the email. Links, addresses, amounts and numbers become placeholder words.
2. TF-IDF turns the words and word pairs into numbers.
3. A Naive Bayes model gives the spam score. Its settings are chosen by 5-fold cross-validation on the training set only.
4. `classifier.py` finds the words that pushed the result most. `app.py` serves the page and `POST /api/classify`.

Two choices keep the score honest:

- **Duplicates are removed before splitting**, so the same email is never in both training and test data.
- **Company words are removed.** All the normal mail comes from Enron, so a model could cheat by learning "Enron = not spam".

## Limits

- The emails are in English and about 20 years old. Newer scams and other languages will score lower.
- It reads only the text, not the sender or attachments.
- Naive Bayes scores tend to sit near 0% or 100%, so treat the score as a ranking, not an exact probability.

## Data

[Enron-Spam](https://www2.aueb.gr/users/ion/data/enron-spam/) by Metsis, Androutsopoulos and Paliouras (2006),
using the [CSV version](https://github.com/MWiechmann/enron_spam_data) by Marcel Wiechmann.
