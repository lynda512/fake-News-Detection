"""Hybrid model, LLaMA plus speaker history: python -m fnd.hybrid

A small second model learns from LLaMA's class probabilities and the leak-free
speaker history. It is fitted on out-of-fold LLaMA predictions for the training
data (fnd.train_llama --fold), chosen on validation and scored on test once.
The "stacked llama" control gets no history, so it shows how much of any gain
comes from the second model alone.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fnd.baselines import HISTORY_FEATURES, build_features
from fnd.compare import baseline_predictions, paired_bootstrap
from fnd.data import SEED, TASKS, load_raw, preprocess, targets
from fnd.evaluate import evaluate

N_FOLDS = 5


def read_probabilities(paths, frame, labels):
    """LLaMA class probabilities in the row order of `frame`, checked against it."""
    saved = pd.concat([pd.read_csv(p) for p in paths]).sort_values("row")
    if saved["row"].tolist() != list(range(len(frame))):
        raise ValueError(f"{paths[0]}: expected one prediction for each of the {len(frame)} rows")
    if saved["Statement"].str.split().tolist() != frame["Statement_raw"].str.split().tolist():
        raise ValueError(f"{paths[0]}: the statements do not match the dataset")
    return saved[[f"p_{label}" for label in labels]].to_numpy(float)


def llama_probabilities(outputs, frames, task):
    outputs, labels = Path(outputs), TASKS[task]
    full = outputs / f"llama_{task}_raw"
    folds = [outputs / f"llama_{task}_raw_fold{k}" / "held_out_predictions.csv" for k in range(N_FOLDS)]
    return {
        "train": read_probabilities(folds, frames["train"], labels),
        "valid": read_probabilities([full / "valid_predictions.csv"], frames["valid"], labels),
        "test": read_probabilities([full / "test_predictions.csv"], frames["test"], labels),
    }


def candidates():
    for c in (0.01, 0.1, 1.0):
        for weight in (None, "balanced"):
            yield f"logreg C={c} weight={weight}", make_pipeline(
                StandardScaler(), LogisticRegression(C=c, class_weight=weight, max_iter=1000))
    for weight in (None, "balanced"):
        yield f"boosting weight={weight}", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=100, max_leaf_nodes=8, min_samples_leaf=50,
            class_weight=weight, random_state=SEED)


def fit_stack(x, y, labels):
    """Fit every candidate on train and keep the best on validation macro-F1."""
    best = None
    for name, model in candidates():
        model.fit(x["train"], y["train"])
        valid = evaluate(y["valid"], model.predict(x["valid"]), labels)
        if best is None or valid["macro_f1"] > best[2]["macro_f1"]:
            best = name, model, valid
    return best


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data/liar")
    parser.add_argument("--outputs", default="outputs")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    frames = preprocess(load_raw(args.data_dir))
    # Read everything first, so that a missing file fails before any training.
    llama = {task: llama_probabilities(args.outputs, frames, task) for task in TASKS}
    history = {s: df[HISTORY_FEATURES["train_only"]].to_numpy(float) for s, df in frames.items()}
    features = {h: build_features(frames, h) for h in ("none", "train_only")}

    results = {}
    for task, labels in TASKS.items():
        y = {s: targets(df, task) for s, df in frames.items()}
        logp = {s: np.log(np.clip(p, 1e-6, 1)) for s, p in llama[task].items()}
        inputs = {
            "hybrid": {s: np.hstack([logp[s], history[s]]) for s in logp},
            "stacked llama": logp,
        }
        preds, chosen, valid = {}, {}, {}
        for name, x in inputs.items():
            chosen[name], model, valid[name] = fit_stack(x, y, labels)
            preds[name] = model.predict(x["test"])
        preds["llama raw"] = llama[task]["test"].argmax(axis=1)
        preds |= baseline_predictions(frames, features, task, args.n_jobs)

        results[task] = {}
        print(f"\n{task}: {len(y['test'])} test statements. Intervals: hybrid minus the model, paired bootstrap 95%")
        print(f"{'model':<25} {'acc':>6} {'macroF1':>8}   {'accuracy gap':<26} macro-F1 gap")
        for name, pred in preds.items():
            test = evaluate(y["test"], pred, labels)
            row = {"test": test, "valid": valid.get(name), "chosen": chosen.get(name)}
            cells = []
            if name != "hybrid":
                gaps = paired_bootstrap(y["test"], preds["hybrid"], pred, len(labels))
                row["hybrid_minus_this"] = {m: [float(v) for v in g] for m, g in gaps.items()}
                cells = [f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" for d, lo, hi in gaps.values()]
            print(f"{name:<25} {test['accuracy']:>6.3f} {test['macro_f1']:>8.3f}   " + "    ".join(cells), flush=True)
            results[task][name] = row
        print("chosen on validation:", chosen)

    out = Path(args.outputs) / "hybrid.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
