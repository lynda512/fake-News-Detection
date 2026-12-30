import numpy as np
import pandas as pd
import pytest

from fnd.baselines import build_features
from fnd.data import (
    HISTORY, LABELS, adjusted_history, clean_statement, load_raw, preprocess,
    raw_false_ratio, train_only_false_ratio,
)
from fnd.evaluate import evaluate


@pytest.fixture(scope="session")
def raw():
    return load_raw()


@pytest.fixture(scope="session")
def frames(raw):
    return preprocess(raw)


def make(labels, speakers, count=1):
    df = pd.DataFrame({"Label": labels, "Speaker": speakers})
    for column in HISTORY:
        df[column] = count
    return df


def test_split_sizes_match_original_notebooks(raw):
    assert {k: len(v) for k, v in raw.items()} == {"train": 10263, "valid": 1284, "test": 1283}


def test_clean_statement():
    assert clean_statement("The taxes ARE rising! http://x.co") == "tax rising"


def test_label_encoding_matches_original_notebooks(frames):
    assert frames["test"]["Label"].head().tolist() == [
        "TRUE", "FALSE", "FALSE", "half-true", "pants-fire"]
    assert frames["test"]["Label_encoded"].head().tolist() == [1, 0, 0, 3, 5]


def test_features_match_original_notebooks(frames):
    np.testing.assert_allclose(
        frames["train"]["False Ratio"].head(), [1, 0, 0.169133, 0.807692, 0.169231], atol=1e-6)
    np.testing.assert_allclose(
        frames["valid"]["Sentiment"].head(), [-0.083333, 0, 0.011111, -0.283333, 0.008333], atol=1e-6)


def test_raw_statement_is_kept(raw, frames):
    assert frames["train"]["Statement_raw"].tolist() == raw["train"]["Statement"].tolist()


def test_no_missing_features(frames):
    columns = ["Sentiment", "False Ratio", "False Ratio Adjusted", "False Ratio Train Only"]
    for df in frames.values():
        assert df[columns].notna().all().all()


def test_adjusted_history_subtracts_own_verdict_and_never_goes_negative():
    out = adjusted_history(make(["FALSE", "TRUE"], ["a", "a"]))
    assert out["False Count"].tolist() == [0, 1]
    assert (adjusted_history(make(["FALSE"], ["a"], count=0)) >= 0).all().all()


def test_false_ratio_handles_empty_history():
    assert raw_false_ratio(make(["TRUE"], ["a"], count=0)).tolist() == [0.0]


def test_train_only_history_ignores_evaluation_labels(raw):
    changed = {k: v.copy() for k, v in raw.items()}
    for split in ("valid", "test"):
        changed[split]["Label"] = "FALSE"
        changed[split][HISTORY] = 0
    before, after = train_only_false_ratio(raw), train_only_false_ratio(changed)
    for split in raw:
        np.testing.assert_array_equal(before[split], after[split])


def test_train_only_history_never_uses_a_rows_own_label(raw):
    changed = {k: v.copy() for k, v in raw.items()}
    before = train_only_false_ratio(raw)["train"][0]
    labels = changed["train"]["Label"].to_numpy(copy=True)
    labels[0] = "mostly-true" if labels[0] in ("FALSE", "pants-fire") else "FALSE"
    changed["train"]["Label"] = labels
    assert train_only_false_ratio(changed)["train"][0] == before


def test_vocabulary_is_fitted_on_train_only(frames):
    changed = {k: v.copy() for k, v in frames.items()}
    changed["test"]["Statement"] = "zzzunseen"
    a, b = build_features(frames), build_features(changed)
    assert (a["train"] != b["train"]).nnz == 0


def test_evaluate_perfect_and_majority():
    y = list(range(len(LABELS)))
    assert evaluate(y, y)["macro_f1"] == 1.0
    assert evaluate(y, [0] * len(y))["accuracy"] == pytest.approx(1 / 6)
