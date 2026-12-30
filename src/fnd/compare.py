"""Compare LLaMA with the baselines on the test set: python -m fnd.compare

Reads the predictions saved by fnd.train_llama, retrains the baselines, and
gives a paired bootstrap 95% interval for each difference. The intervals cover
the choice of test statements, not the randomness of training.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fnd.baselines import build_features, make_model
from fnd.data import SEED, TASKS, load_raw, preprocess, targets


def scores(y_true, y_pred, n_classes, weights):
    """Accuracy and macro-F1 for each row of `weights` (how often each statement is drawn)."""
    total = weights.sum(axis=1)
    accuracy = weights @ (y_true == y_pred) / total
    f1 = []
    for c in range(n_classes):
        hits = weights @ ((y_true == c) & (y_pred == c))
        size = weights @ (y_true == c) + weights @ (y_pred == c)
        f1.append(2 * hits / np.maximum(size, 1))
    return accuracy, np.mean(f1, axis=0)


def paired_bootstrap(y_true, a, b, n_classes, n_boot=10_000, seed=SEED):
    """Difference a - b with its 95% interval, for accuracy and macro-F1."""
    y_true, a, b = map(np.asarray, (y_true, a, b))
    n = len(y_true)
    rng = np.random.default_rng(seed)

    def difference(weights):
        return np.subtract(scores(y_true, a, n_classes, weights), scores(y_true, b, n_classes, weights))

    observed = difference(np.ones((1, n)))[:, 0]
    draws = []
    for start in range(0, n_boot, 500):  # small batches keep memory use low
        size = min(500, n_boot - start)
        draws.append(difference(rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)))
    low, high = np.percentile(np.hstack(draws), [2.5, 97.5], axis=1)
    return {m: (observed[i], low[i], high[i]) for i, m in enumerate(("accuracy", "macro_f1"))}


def llama_predictions(path, frame, task):
    saved = pd.read_csv(path)
    # A few statements contain line breaks, which differ between Windows and Linux.
    if saved["Statement"].str.split().tolist() != frame["Statement_raw"].str.split().tolist():
        raise ValueError(f"{path} does not match the test set")
    index = {label.lower(): i for i, label in enumerate(TASKS[task])}
    # pandas reads the binary labels back as booleans.
    return saved["predicted"].astype(str).str.lower().map(index).to_numpy()


def baseline_predictions(frames, features, task, n_jobs=-1):
    """Test predictions; `features` maps each history variant to build_features()."""
    preds = {}
    for name in ("random_forest", "logreg"):
        for history, x in features.items():
            model = make_model(name, n_jobs).fit(x["train"], targets(frames["train"], task))
            preds[f"{name} {history}"] = model.predict(x["test"])
    return preds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/liar")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    frames = preprocess(load_raw(args.data_dir))
    features = {h: build_features(frames, h) for h in ("none", "train_only")}
    for task, labels in TASKS.items():
        y = np.asarray(targets(frames["test"], task))
        preds = {}
        for text in ("raw", "clean"):
            path = Path(args.outputs) / f"llama_{task}_{text}" / "test_predictions.csv"
            preds[f"llama {text}"] = llama_predictions(path, frames["test"], task)
        preds |= baseline_predictions(frames, features, task, args.n_jobs)
        print(f"\n{task}: {'llama raw minus':<26} {'accuracy':>8}  {'95% interval':<18} {'macro-F1':>8}  95% interval")
        for other in list(preds)[1:]:
            r = paired_bootstrap(y, preds["llama raw"], preds[other], len(labels))
            cells = [f"{d:>+8.3f}  [{lo:+.3f}, {hi:+.3f}]  " for d, lo, hi in r.values()]
            print(f"{'':<{len(task) + 2}}{other:<26} " + " ".join(cells), flush=True)


if __name__ == "__main__":
    main()
