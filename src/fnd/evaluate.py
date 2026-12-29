"""One set of metrics for every model."""

from sklearn.metrics import accuracy_score, classification_report, f1_score

from fnd.data import LABELS


def evaluate(y_true, y_pred, labels=LABELS):
    ids = list(range(len(labels)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=ids, average="macro", zero_division=0)),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=ids, average="weighted", zero_division=0)
        ),
        "per_class": classification_report(
            y_true, y_pred, labels=ids, target_names=labels, output_dict=True, zero_division=0
        ),
    }
