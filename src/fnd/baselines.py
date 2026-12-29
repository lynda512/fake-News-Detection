"""Majority, logistic regression and random forest baselines."""

from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from fnd.data import SEED, TASKS, targets
from fnd.evaluate import evaluate

# How the speaker's track record is represented. See the docstrings in fnd.data.
HISTORY_FEATURES = {
    "none": [],
    "train_only": ["False Ratio Train Only"],
    "adjusted": ["False Ratio Adjusted"],
    "raw": ["False Ratio"],
}


def make_model(name, n_jobs=-1):
    """Hyperparameters are the grid search winners recorded in notebook 01."""
    if name == "majority":
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200, criterion="entropy", min_samples_split=10,
            random_state=SEED, n_jobs=n_jobs,
        )
    raise ValueError(f"unknown model: {name}")


MODELS = ("majority", "logreg", "random_forest")


def build_features(frames, history="train_only"):
    """TF-IDF of the cleaned statement plus sentiment and speaker history."""
    tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
    tfidf.fit(frames["train"]["Statement"])
    columns = ["Sentiment", *HISTORY_FEATURES[history]]
    return {
        split: hstack([tfidf.transform(df["Statement"]), csr_matrix(df[columns].to_numpy(float))]).tocsr()
        for split, df in frames.items()
    }


def run(frames, model_name, history="train_only", n_jobs=-1, task="six"):
    features = build_features(frames, history)
    model = make_model(model_name, n_jobs)
    model.fit(features["train"], targets(frames["train"], task))
    return {
        split: evaluate(targets(frames[split], task), model.predict(features[split]), TASKS[task])
        for split in ("valid", "test")
    }
