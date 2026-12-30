import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from fnd.compare import paired_bootstrap


@pytest.fixture
def example():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 400)
    good = np.where(rng.random(400) < 0.8, y, rng.integers(0, 3, 400))
    return y, good, rng.integers(0, 3, 400)


def test_differences_match_sklearn(example):
    y, a, b = example
    r = paired_bootstrap(y, a, b, 3, n_boot=200)
    assert r["accuracy"][0] == pytest.approx(accuracy_score(y, a) - accuracy_score(y, b))
    assert r["macro_f1"][0] == pytest.approx(f1_score(y, a, average="macro") - f1_score(y, b, average="macro"))


def test_interval_detects_a_real_gap_but_not_identical_models(example):
    y, a, b = example
    assert paired_bootstrap(y, a, b, 3, n_boot=500)["accuracy"][1] > 0
    assert paired_bootstrap(y, a, a, 3, n_boot=500)["accuracy"] == (0, 0, 0)
