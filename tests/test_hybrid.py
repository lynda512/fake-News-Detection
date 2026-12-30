import numpy as np
import pandas as pd
import pytest

from fnd.evaluate import evaluate
from fnd.hybrid import fit_stack, read_probabilities


@pytest.fixture
def saved(tmp_path):
    frame = pd.DataFrame({"Statement_raw": ["a b", "c\r\nd", "e", "f"]})
    table = pd.DataFrame({"row": range(4), "Statement": ["a b", "c\nd", "e", "f"],
                          "p_false": [0.1, 0.2, 0.3, 0.4], "p_true": [0.9, 0.8, 0.7, 0.6]})
    paths = [tmp_path / "0.csv", tmp_path / "1.csv"]
    table.iloc[[3, 0]].to_csv(paths[0], index=False)
    table.iloc[[2, 1]].to_csv(paths[1], index=False)
    return paths, frame


def test_folds_are_put_back_in_order(saved):
    paths, frame = saved
    assert read_probabilities(paths, frame, ["false", "true"])[:, 0].tolist() == [0.1, 0.2, 0.3, 0.4]


def test_missing_fold_or_wrong_data_is_rejected(saved):
    paths, frame = saved
    with pytest.raises(ValueError, match="one prediction"):
        read_probabilities(paths[:1], frame, ["false", "true"])
    with pytest.raises(ValueError, match="do not match"):
        read_probabilities(paths, frame[::-1], ["false", "true"])


def test_stack_uses_both_inputs():
    rng = np.random.default_rng(0)
    x = {s: rng.normal(size=(600, 2)) for s in ("train", "valid", "test")}
    y = {s: (v.sum(axis=1) > 0).astype(int) for s, v in x.items()}
    labels = ["false", "true"]
    both = fit_stack(x, y, labels)[1].predict(x["test"])
    one = fit_stack({s: v[:, :1] for s, v in x.items()}, y, labels)[1].predict(x["test"][:, :1])
    assert evaluate(y["test"], both, labels)["accuracy"] > evaluate(y["test"], one, labels)["accuracy"] + 0.1
