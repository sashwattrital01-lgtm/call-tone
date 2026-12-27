"""Train on labeled financial news, then score call sentences without prices."""

import csv
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from .sources import RAW

TOKEN = re.compile(r"[a-z]{2,}")
NOISE = re.compile(r"https?://\S+|[$@][a-z][\w.]*")


def normalize(text):
    return " ".join(TOKEN.findall(NOISE.sub(" ", text.lower())))


def split_labels(rows, excluded=()):
    """Deduplicate on the same token sequence used by the vectorizer."""
    labels = {}
    counts = Counter()
    for row in rows:
        text = normalize(row["text"])
        label = int(row["label"])
        if label not in (0, 1, 2):
            raise ValueError("Unknown sentiment label")
        counts["raw"] += 1
        if not text:
            counts["empty"] += 1
        elif text in excluded:
            counts["overlap"] += 1
        elif text in labels:
            counts["repeated"] += 1
            if label != labels[text]:
                labels[text] = None
        else:
            labels[text] = label
    unique = {text: val for text, val in labels.items() if val is not None}
    counts["conflicts"] = len(labels) - len(unique)
    counts["used"] = len(unique)
    return unique, dict(counts)


def evaluate(actual, predictions):
    return {
        "accuracy": round(float(accuracy_score(actual, predictions)), 6),
        "macro_f1": round(
            float(
                f1_score(
                    actual,
                    predictions,
                    average="macro",
                    labels=[0, 1, 2],
                    zero_division=0,
                )
            ),
            6,
        ),
        "confusion": confusion_matrix(actual, predictions, labels=[0, 1, 2]).tolist(),
    }


def train():
    with (RAW / "sent_train.csv").open(encoding="utf8", newline="") as f:
        training, train_counts = split_labels(csv.DictReader(f))
    with (RAW / "sent_valid.csv").open(encoding="utf8", newline="") as f:
        valid, valid_counts = split_labels(csv.DictReader(f), training)
    if set(training.values()) != {0, 1, 2} or not valid:
        raise ValueError("Incomplete labeled data")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True),
        LogisticRegression(C=4, class_weight="balanced", max_iter=500, random_state=42),
    )
    with threadpool_limits(limits=1):
        model.fit(list(training), list(training.values()))
    actual = list(valid.values())
    majority = Counter(training.values()).most_common(1)[0][0]
    report = {
        "train": train_counts,
        "validation": valid_counts,
        "train_per_class": np.bincount(list(training.values())).tolist(),
        "classifier": evaluate(actual, model.predict(list(valid))),
        "majority": evaluate(actual, [majority] * len(actual)),
        "features": len(model[0].vocabulary_),
    }
    return model, report


def sentences(transcript):
    # Speaker labels are removed only at turn starts. Include analyst questions.
    for line in transcript.splitlines():
        line = re.sub(r"^[^:]{1,60}:\s*", "", line)
        for sentence in re.split(r"(?<=[.!?])\s+", line):
            words = normalize(sentence)
            if len(words.split()) >= 5:
                yield words


def score(model, transcript):
    texts = list(sentences(transcript))
    if not texts:
        return None
    matrix = model[0].transform(texts)
    known = matrix.getnnz(axis=1) > 0
    if known.sum() < 30:
        return None
    probs = model[1].predict_proba(matrix[known])
    return {
        "sentences": int(known.sum()),
        "uncovered": int((~known).sum()),
        "tone": round(float(np.mean(probs[:, 1] - probs[:, 0])) * 100, 6),
    }
