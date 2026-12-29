"""Train and compare the baselines: python -m fnd.train_baselines"""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from fnd.baselines import HISTORY_FEATURES, MODELS, run
from fnd.data import TASKS, load_raw, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data/liar")
    parser.add_argument("--out", default="outputs/baselines.json")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--history", nargs="+", choices=list(HISTORY_FEATURES), default=["train_only"])
    parser.add_argument("--task", choices=list(TASKS), default="six")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    frames = preprocess(load_raw(args.data_dir))
    results = []
    print(f"{'model':<14} {'history':<11} {'split':<6} {'acc':>6} {'macroF1':>8} {'wF1':>6}")
    for model in args.models:
        # The majority baseline ignores the features.
        for history in args.history[:1] if model == "majority" else args.history:
            scores = run(frames, model, history, args.n_jobs, args.task)
            results.append({"model": model, "task": args.task, "history": history, **scores})
            for split, s in scores.items():
                print(f"{model:<14} {history:<11} {split:<6} {s['accuracy']:>6.3f} "
                      f"{s['macro_f1']:>8.3f} {s['weighted_f1']:>6.3f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    versions = {p: version(p) for p in ("scikit-learn", "pandas", "numpy", "nltk", "textblob")}
    out.write_text(json.dumps(
        {"python": platform.python_version(), "versions": versions, "results": results}, indent=2
    ))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
