import pandas as pd
import pytest

from fnd.data import LABELS, TASKS, targets
from fnd.evaluate import evaluate


def test_six_way_targets_index_into_labels():
    df = pd.DataFrame({"Label": LABELS})
    assert [TASKS["six"][i] for i in targets(df)] == LABELS


def test_binary_targets_split_the_scale_in_half():
    df = pd.DataFrame({"Label": ["pants-fire", "FALSE", "barely-true", "half-true", "mostly-true", "TRUE"]})
    assert targets(df, "binary").tolist() == [0, 0, 0, 1, 1, 1]


def test_unknown_task_is_rejected():
    with pytest.raises(ValueError):
        targets(pd.DataFrame({"Label": LABELS}), "three")


def test_evaluate_binary_reports_task_labels():
    scores = evaluate([0, 1, 1], [0, 1, 0], TASKS["binary"])
    assert scores["accuracy"] == pytest.approx(2 / 3)
    assert {"false", "true"} <= set(scores["per_class"])
