"""Load LIAR and build the features shared by every model."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

SPLITS = ("train", "valid", "test")
COLUMNS = [
    "ID", "Label", "Statement", "Subject", "Speaker", "Job Title", "State", "Party",
    "Barely True Count", "False Count", "Half True Count", "Mostly True Count",
    "Pants on Fire Count", "Context",
]
# Alphabetical, matching the LabelEncoder used in the original notebooks.
LABELS = ["FALSE", "TRUE", "barely-true", "half-true", "mostly-true", "pants-fire"]
# Binary task: the three verdicts on the false side against the three on the true side.
FALSE_SIDE = {"pants-fire", "FALSE", "barely-true"}
TASKS = {"six": LABELS, "binary": ["false", "true"]}
CATEGORICAL = ["Job Title", "State", "Context", "Party", "Speaker", "Subject"]
HISTORY = [
    "Pants on Fire Count", "False Count", "Barely True Count",
    "Half True Count", "Mostly True Count",
]
# LIAR has no count column for TRUE statements.
LABEL_TO_COUNT = {
    "pants-fire": "Pants on Fire Count", "FALSE": "False Count",
    "barely-true": "Barely True Count", "half-true": "Half True Count",
    "mostly-true": "Mostly True Count",
}
PARTY_THRESHOLD = 200
SEED = 42


def targets(df, task="six"):
    """Integer class ids for a task; the ids index into TASKS[task]."""
    if task == "six":
        return df["Label"].map(LABELS.index).to_numpy()
    if task == "binary":
        return (~df["Label"].isin(FALSE_SIDE)).astype(int).to_numpy()
    raise ValueError(f"unknown task: {task}")


def load_raw(data_dir="data/liar"):
    """Read the three splits and drop rows without a speaker history."""
    frames = {}
    for split in SPLITS:
        df = pd.read_csv(Path(data_dir) / f"{split}.csv")
        if len(df.columns) != len(COLUMNS):
            raise ValueError(f"{split}.csv has {len(df.columns)} columns, expected {len(COLUMNS)}")
        df.columns = COLUMNS
        df = df.dropna(subset=HISTORY).drop(columns="ID")
        df[CATEGORICAL] = df[CATEGORICAL].fillna("Unknown")
        unknown = set(df["Label"]) - set(LABELS)
        if unknown:
            raise ValueError(f"{split}.csv has unknown labels: {unknown}")
        frames[split] = df
    return frames


@lru_cache(maxsize=1)
def _nltk_tools():
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    for name in ("stopwords", "wordnet"):
        try:
            nltk.data.find(f"corpora/{name}.zip")
        except LookupError:
            nltk.download(name, quiet=True)
    return frozenset(stopwords.words("english")), WordNetLemmatizer()


def clean_statement(text):
    """Lowercase, strip URLs and symbols, remove stop words, lemmatize."""
    stop_words, lemmatizer = _nltk_tools()
    text = re.sub(r"http\S+|www\S+", "", text.lower())
    text = re.sub(r"\W", " ", text)
    return " ".join(lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words)


def raw_false_ratio(df):
    """Share of false and pants-on-fire verdicts in the speaker's counts.

    LEAKY: the counts include the statement being classified.
    """
    total = df[HISTORY].sum(axis=1)
    false = df["False Count"] + df["Pants on Fire Count"]
    return (false / total.where(total > 0)).fillna(0.0)


def adjusted_history(df):
    """Speaker counts with the current statement's own verdict subtracted."""
    counts = df[HISTORY].copy()
    for label, column in LABEL_TO_COUNT.items():
        counts.loc[df["Label"] == label, column] -= 1
    return counts.clip(lower=0)


def adjusted_false_ratio(df):
    """LEAKY: what gets subtracted depends on the label, so it can reveal it."""
    return raw_false_ratio(adjusted_history(df))


def _speaker_rate(fit_df, speakers, smoothing=5.0):
    is_false = fit_df["Label"].isin(["FALSE", "pants-fire"]).astype(float)
    prior = is_false.mean()
    stats = is_false.groupby(fit_df["Speaker"]).agg(["sum", "count"])
    rate = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)
    return speakers.map(rate).fillna(prior).to_numpy()


def train_only_false_ratio(frames, n_splits=5):
    """Leak-free speaker history, built from training labels only.

    Training rows are scored out of fold, so no row sees its own label.
    Speakers who are not in the training data get the overall rate.
    """
    train = frames["train"]
    out = np.zeros(len(train))
    for fit, held in KFold(n_splits, shuffle=True, random_state=SEED).split(train):
        out[held] = _speaker_rate(train.iloc[fit], train["Speaker"].iloc[held])
    result = {"train": out}
    for split in ("valid", "test"):
        result[split] = _speaker_rate(train, frames[split]["Speaker"])
    return result


def preprocess(frames):
    """Return new frames with cleaned text, encoded labels and all features."""
    from textblob import TextBlob

    party_counts = frames["train"]["Party"].value_counts()
    frequent = set(party_counts[party_counts > PARTY_THRESHOLD].index)
    train_only = train_only_false_ratio(frames)

    result = {}
    for split, df in frames.items():
        df = df.copy()
        df["Party_Categorized"] = df["Party"].where(df["Party"].isin(frequent), "Others")
        df["Statement_raw"] = df["Statement"]
        df["Statement"] = df["Statement"].map(clean_statement)
        df["Adjusted Credit History"] = adjusted_history(df).astype(int).values.tolist()
        df["Label_encoded"] = targets(df)
        df["False Ratio"] = raw_false_ratio(df)
        df["False Ratio Adjusted"] = adjusted_false_ratio(df)
        df["False Ratio Train Only"] = train_only[split]
        df["Sentiment"] = df["Statement"].map(lambda t: TextBlob(t).sentiment.polarity)
        result[split] = df
    return result
